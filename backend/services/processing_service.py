from uuid import UUID
from sqlalchemy import update
from sqlalchemy.orm import Session
from datetime import datetime, timezone
from pathlib import Path
import shutil
from fastapi import UploadFile

from backend.project_manager import get_project_directory
from backend.database.models import ProcessingJob

def create_processing_job(
        db: Session,
        project_id: UUID,
        provider: str = "Google_colab"
):
    job = ProcessingJob(
        project_id=project_id,
        status="pending",
        provider= provider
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

def claim_next_pending_job(db: Session) -> ProcessingJob | None:
    """Atomicky prevezme najstaršiu čakajúcu úlohu.

    Stav sa mení podmieneným UPDATE ... WHERE status = 'pending'. Ak dvaja workeri
    (napr. Kaggle a Colab) siahnu po tej istej úlohe naraz, uspeje len jeden;
    druhý skúsi ďalšiu čakajúcu úlohu.
    """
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
        db.expire(job)  # niekto iný bol rýchlejší, skús ďalšiu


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

def fail_processing_job(
        db: Session,
        job_id: UUID,
) -> ProcessingJob | None:
    job = db.get(ProcessingJob, job_id)

    if job is None:
        return None
    if job.status != "processing":
        raise ValueError(
            "Only processing job can be marked as failed"
        )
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
    job_id: UUID
) -> ProcessingJob | None:
    job = db.get(ProcessingJob, job_id)

    if job is None:
        return None

    if job.status != "failed":
        raise ValueError(
            "Only failed jobs can be retried"
        )

    # výsledok neúspešného pokusu by zablokoval upload nového ("Result already uploaded")
    shutil.rmtree(_result_directory(job), ignore_errors=True)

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


def _result_directory(job: ProcessingJob) -> Path:
    return get_project_directory(job.project_id) / "result" / str(job.id)
