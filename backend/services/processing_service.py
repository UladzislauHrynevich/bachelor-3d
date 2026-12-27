from uuid import UUID
from sqlalchemy import select, update
from sqlalchemy.orm import Session
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import shutil
from zipfile import is_zipfile
from fastapi import UploadFile

from backend.project_manager import get_project_directory
from backend.database.models import ProcessingJob

def create_processing_job(
        db: Session,
        project_id: UUID,
        provider: str = "Google_colab",
        densify: str = "default"
):
    job = ProcessingJob(
        project_id=project_id,
        status="pending",
        provider= provider,
        densify=densify
    )
    try:
        db.add(job)
        db.commit()
        db.refresh(job)
    except Exception:
        db.rollback()
        raise

    return job

def get_next_pending_job(db: Session) -> ProcessingJob | None:
    return(
        db.query(ProcessingJob)
        .filter(ProcessingJob.status == "pending")
        .order_by(ProcessingJob.created_at.asc())
        .first()
    )

def queue_state(db: Session, job: ProcessingJob) -> dict | None:
    """SK: Front pred čakajúcou úlohou. Spracúvané úlohy sú zvlášť: zastavený notebook v nich ostáva, ale neblokuje front.

    EN: The queue before a waiting job. Jobs being processed are separate: a stopped notebook leaves its job there,
    but it does not block the queue.
    """
    if job.status != "pending":
        return None
    jobs = db.query(ProcessingJob)
    # SK: čas porovnáva databáza, aby výsledok nezávisel od presnosti času v Pythone
    # EN: the database compares the times, so that the result does not depend on the precision of the time in Python
    created_at = select(ProcessingJob.created_at).where(ProcessingJob.id == job.id).scalar_subquery()
    return {
        "older_pending": jobs.filter(
            ProcessingJob.status == "pending", ProcessingJob.created_at < created_at
        ).count(),
        "processing": jobs.filter(ProcessingJob.status == "processing").count(),
    }


def stale_after() -> timedelta:
    """SK: Po akom čase sa úloha v stave processing považuje za opustenú (relácia Kaggle/Colab skončila).

    EN: After what time a job in the state processing counts as abandoned (the Kaggle/Colab session ended).
    """
    return timedelta(hours=float(os.getenv("JOB_STALE_HOURS", "12")))


def _as_utc(value: datetime) -> datetime:
    # SK: SQLite vracia naivné časy, PostgreSQL s časovou zónou; ukladáme vždy v UTC
    # EN: SQLite returns naive times, PostgreSQL times with a zone; we always store UTC
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def requeue_stale_jobs(db: Session, now: datetime | None = None) -> list[UUID]:
    """SK: Úlohy, ktoré sú v stave processing dlhšie než stale_after(), vráti do frontu (pending).

    Bezplatné GPU relácie sa končia po 9–12 h bez varovania; bez toho by úloha zostala
    v processing navždy. Zmena je podmienená tým istým started_at, aby sa neprepísala
    úloha, ktorú medzitým niekto dokončil alebo znovu prevzal.

    EN: Returns jobs that are processing for longer than stale_after() to the queue (pending).

    Free GPU sessions end after 9–12 h without a warning; without this the job would stay
    in processing forever. The change requires the same started_at, so that it does not overwrite
    a job that somebody has meanwhile finished or claimed again.
    """
    now = now or datetime.now(timezone.utc)
    limit = stale_after()
    requeued = []
    for job in db.query(ProcessingJob).filter(ProcessingJob.status == "processing").all():
        if job.started_at is None or now - _as_utc(job.started_at) < limit:
            continue
        changed = db.execute(
            update(ProcessingJob)
            .where(ProcessingJob.id == job.id, ProcessingJob.status == "processing",
                   ProcessingJob.started_at == job.started_at)
            .values(status="pending", started_at=None, finished_at=None)
        ).rowcount
        db.commit()
        if changed == 1:
            shutil.rmtree(_result_directory(job), ignore_errors=True)
            requeued.append(job.id)
    return requeued


def claim_next_pending_job(db: Session) -> ProcessingJob | None:
    """SK: Atomicky prevezme najstaršiu čakajúcu úlohu (predtým vráti do frontu opustené úlohy).

    Stav sa mení podmieneným UPDATE ... WHERE status = 'pending'. Ak dvaja workeri
    (napr. Kaggle a Colab) siahnu po tej istej úlohe naraz, uspeje len jeden;
    druhý skúsi ďalšiu čakajúcu úlohu.

    EN: Atomically claims the oldest waiting job (after returning abandoned jobs to the queue).

    The state is changed by a conditional UPDATE ... WHERE status = 'pending'. If two workers
    (e.g. Kaggle and Colab) reach for the same job at once, only one succeeds;
    the other one tries the next waiting job.
    """
    requeue_stale_jobs(db)
    while True:
        job = (
            db.query(ProcessingJob)
            .filter(ProcessingJob.status == "pending")
            .order_by(ProcessingJob.created_at.asc())
            .first()
        )

        if job is None:
            return None

        try:
            claimed = db.execute(
                update(ProcessingJob)
                .where(ProcessingJob.id == job.id, ProcessingJob.status == "pending")
                .values(status="processing", started_at=datetime.now(timezone.utc))
            ).rowcount
            db.commit()
        except Exception:
            db.rollback()
            raise

        if claimed == 1:
            db.refresh(job)
            return job
        db.expire(job)  # niekto iný bol rýchlejší, skús ďalšiu / somebody else was faster, try the next one


def complete_processing_job(
    db: Session,
    job_id: UUID
) -> ProcessingJob | None:
    job = db.get(ProcessingJob, job_id)

    if job is None:
        return None
    if job.status != "processing":
        raise ValueError(
            "Only processing job can be marked as completed"
        )

    job.status = "completed"
    job.finished_at = datetime.now(timezone.utc)

    try:
        db.commit()
        db.refresh(job)
    except Exception:
        db.rollback()
        raise

    return job

MAX_ERROR_LENGTH = 4000


def _error_path(job: ProcessingJob) -> Path:
    return get_project_directory(job.project_id) / "logs" / f"{job.id}.error.txt"


def read_job_error(job: ProcessingJob) -> str | None:
    """Dôvod zlyhania od workera, ak ho poslal. / Reason of the failure from the worker, if it sent one."""
    path = _error_path(job)
    if job.status != "failed" or not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def fail_processing_job(
        db: Session,
        job_id: UUID,
        error: str | None = None,
) -> ProcessingJob | None:
    job = db.get(ProcessingJob, job_id)

    if job is None:
        return None
    if job.status != "processing":
        raise ValueError(
            "Only processing job can be marked as failed"
        )
    if error:
        # SK: príčina býva na konci výstupu, preto sa skracuje začiatok
        # EN: the cause is usually at the end of the output, so the beginning is cut
        path = _error_path(job)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(error if len(error) <= MAX_ERROR_LENGTH else "…" + error[-MAX_ERROR_LENGTH:], encoding="utf-8")

    job.status = "failed"
    job.finished_at = datetime.now(timezone.utc)

    try:
        db.commit()
        db.refresh(job)
    except Exception:
        db.rollback()
        raise

    return job

    
def retry_processing_job(
    db: Session,
    job_id: UUID,
    abandoned: bool = False,
) -> ProcessingJob | None:
    """SK: abandoned: používateľ vie, že notebook skončil, a nechce čakať na stale_after().

    EN: abandoned: the user knows that the notebook has ended and does not want to wait for stale_after()."""
    job = db.get(ProcessingJob, job_id)

    if job is None:
        return None

    if job.status != "failed" and not (abandoned and job.status == "processing"):
        raise ValueError(
            "Only failed jobs can be retried"
        )

    # SK: výsledok neúspešného pokusu by zablokoval upload nového ("Result already uploaded")
    # EN: the result of a failed attempt would block the upload of a new one ("Result already uploaded")
    shutil.rmtree(_result_directory(job), ignore_errors=True)
    _error_path(job).unlink(missing_ok=True)

    job.status = "pending"
    job.started_at = None
    job.finished_at = None

    try:
        db.commit()
        db.refresh(job)
    except Exception:
        db.rollback()
        raise

    return job


def save_processing_result(
    db: Session,
    job_id: UUID,
    archive: UploadFile,
) -> Path:
    job = db.get(ProcessingJob, job_id)

    if job is None:
        raise ValueError(
            f"Processing job {job_id} not found"
        )

    if job.status != "processing":
        raise ValueError(
            "Only processing jobs can upload results"
        )

    result_directory = _result_directory(job)

    result_directory.mkdir(parents=True, exist_ok=True)

    archive_path = result_directory / "result.zip"

    if archive_path.exists():
        raise ValueError("Result already uploaded")

    try:
        with archive_path.open("xb") as f:
            shutil.copyfileobj(archive.file, f)
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise

    return archive_path


def save_processing_result_part(
    db: Session,
    job_id: UUID,
    part: UploadFile,
    index: int,
    total: int,
) -> Path | None:
    """SK: Uloží jednu časť result.zip; po poslednej časti ich spojí a vráti cestu k archívu.

    Časti sa posielajú v poradí. Opakovaná časť prepíše predošlú, preto je bezpečné ju poslať znova.

    EN: Stores one part of result.zip; after the last part joins them and returns the path to the archive.

    The parts are sent in order. A repeated part overwrites the previous one, so it is safe to send it again.
    """
    job = db.get(ProcessingJob, job_id)

    if job is None:
        raise ValueError(f"Processing job {job_id} not found")
    if job.status != "processing":
        raise ValueError("Only processing jobs can upload results")
    if index >= total:
        raise ValueError("Part index out of range")

    result_directory = _result_directory(job)
    archive_path = result_directory / "result.zip"
    if archive_path.exists():
        # SK: odpoveď na poslednú časť sa stratila v sieti, worker ju posiela znova
        # EN: the response to the last part was lost on the network, the worker sends it again
        if index == total - 1:
            return archive_path
        raise ValueError("Result already uploaded")

    parts_directory = result_directory / "parts"
    parts_directory.mkdir(parents=True, exist_ok=True)
    with (parts_directory / f"{index:05d}").open("wb") as f:
        shutil.copyfileobj(part.file, f)

    if index < total - 1:
        return None

    parts = [parts_directory / f"{i:05d}" for i in range(total)]
    if not all(p.is_file() for p in parts):
        raise ValueError("Some result parts are missing")

    tmp_path = result_directory / ".result.zip.tmp"
    with tmp_path.open("wb") as out:
        for path in parts:
            with path.open("rb") as f:
                shutil.copyfileobj(f, out)
    if not is_zipfile(tmp_path):
        tmp_path.unlink()
        raise ValueError("Assembled result is not a valid ZIP")
    tmp_path.replace(archive_path)
    shutil.rmtree(parts_directory, ignore_errors=True)
    return archive_path


def _result_directory(job: ProcessingJob) -> Path:
    return get_project_directory(job.project_id) / "result" / str(job.id)
