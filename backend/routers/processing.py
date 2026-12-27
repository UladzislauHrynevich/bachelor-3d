import shutil
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4
from zipfile import BadZipFile, ZipFile

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.database.database import get_db
from backend.security import require_worker_token
from backend.database.models import ProcessingJob
from backend.project_manager import get_project_directory
from backend.services.project_service import get_project
from backend.services import video_service
from backend.services.report_service import build_report, source_names
from backend.services.processing_service import (
    create_processing_job,
    claim_next_pending_job,
    complete_processing_job,
    fail_processing_job,
    queue_state,
    read_job_error,
    retry_processing_job,
    save_processing_result,
    save_processing_result_part,
)

router = APIRouter()

@router.post("/projects/{project_id}/process")
def process_project(
    project_id: UUID,
    densify: Literal["default", "mcmc"] = "default",
    db: Session = Depends(get_db)
):
    """SK: densify je spôsob zahusťovania: default (pôvodný) alebo mcmc (najviac 1,5 milióna gaussiánov).

    EN: densify is the densification method: default (the original one) or mcmc (at most 1.5 million gaussians)."""
    project = get_project(db, project_id)

    if project is None:
        raise HTTPException(
            status_code=404,
            detail=f"Project {project_id} not found"
        )

    # SK: snímky z videa pribúdajú v pozadí; úloha spustená počas extrakcie by dostala neúplný vstup
    # EN: video frames are added in the background; a job started during the extraction would get an incomplete input
    busy = video_service.videos_in_progress(project_id)
    if busy:
        raise HTTPException(
            status_code=409,
            detail=f"Frame extraction still running for video(s): {', '.join(busy)}"
        )

    if len(project.images) == 0:
        raise HTTPException(
            status_code=400,
            detail="Project has no images"
        )

    job = create_processing_job(
        db=db,
        project_id=project_id,
        densify=densify
    )

    return {
        "job_id": str(job.id),
        "project_id": str(job.project_id),
        "status": job.status,
        "provider": job.provider,
        "densify": job.densify,
        "created_at": job.created_at
    }


@router.post("/processing-jobs/claim", dependencies=[Depends(require_worker_token)])
def claim_processing_job(
    db: Session = Depends(get_db)
):
    job = claim_next_pending_job(db)

    if job is None:
        return {"job": None}

    return {
        "job": {
            "id": str(job.id),
            "project_id": str(job.project_id),
            "status": job.status,
            "provider": job.provider,
            "densify": job.densify,
            "created_at": job.created_at,
            "started_at": job.started_at
        }
    }


@router.post("/processing-jobs/{job_id}/complete", dependencies=[Depends(require_worker_token)])
def complete_job(
    job_id: UUID,
    db: Session = Depends(get_db)
):
    try:
        job = complete_processing_job(db, job_id)
    except ValueError as e:
        raise HTTPException(
            status_code=409,
            detail=str(e)
        )

    if job is None:
        raise HTTPException(
            status_code=404,
            detail=f"Processing job {job_id} not found"
        )

    return {
        "job_id": str(job.id),
        "status": job.status,
        "started_at": job.started_at,
        "finished_at": job.finished_at
    }


class JobFailure(BaseModel):
    error: str | None = None


@router.post("/processing-jobs/{job_id}/fail", dependencies=[Depends(require_worker_token)])
def fail_job(
    job_id: UUID,
    # nepovinné: starší worker telo neposiela / optional: an older worker sends no body
    failure: JobFailure | None = None,
    db: Session = Depends(get_db)
):
    try:
        job = fail_processing_job(db, job_id, failure.error if failure else None)
    except ValueError as e:
        raise HTTPException(
            status_code=409,
            detail=str(e)
        )

    if job is None:
        raise HTTPException(
            status_code=404,
            detail=f"Processing job {job_id} not found"
        )

    return {
        "job_id": str(job.id),
        "status": job.status,
        "started_at": job.started_at,
        "finished_at": job.finished_at
    }


@router.post("/processing-jobs/{job_id}/retry")
def retry_job(
    job_id: UUID,
    abandoned: bool = False,
    db: Session = Depends(get_db)
):
    try:
        job = retry_processing_job(db, job_id, abandoned)
    except ValueError as e:
        raise HTTPException(
            status_code=409,
            detail=str(e)
        )

    if job is None:
        raise HTTPException(
            status_code=404,
            detail=f"Processing job {job_id} not found"
        )

    return {
        "job_id": str(job.id),
        "status": job.status,
        "started_at": job.started_at,
        "finished_at": job.finished_at
    }


@router.post("/processing-jobs/{job_id}/result", dependencies=[Depends(require_worker_token)])
def upload_processing_result(
    job_id: UUID,
    archive: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    if not archive.filename or not archive.filename.lower().endswith(".zip"):
        raise HTTPException(
            status_code=400,
            detail="Only ZIP archives are supported"
        )

    try:
        archive_path = save_processing_result(
            db=db,
            job_id=job_id,
            archive=archive
        )
    except ValueError as e:
        raise HTTPException(
            status_code=409,
            detail=str(e)
        )

    return {
        "job_id": str(job_id),
        "status": "uploaded",
        "filename": archive_path.name
    }


@router.post("/processing-jobs/{job_id}/result/parts", dependencies=[Depends(require_worker_token)])
def upload_processing_result_part(
    job_id: UUID,
    index: int = Query(ge=0),
    total: int = Query(ge=1, le=1000),
    part: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """SK: Časť veľkého result.zip (tunel Cloudflare neprepustí požiadavku nad 100 MB).

    EN: Part of a large result.zip (the Cloudflare tunnel does not let requests over 100 MB through).
    """
    try:
        archive_path = save_processing_result_part(db, job_id, part, index, total)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))

    return {
        "job_id": str(job_id),
        "status": "uploaded" if archive_path else "partial",
        "part": index,
    }


@router.get("/processing-jobs/{job_id}")
def get_processing_job(
    job_id: UUID,
    db: Session = Depends(get_db),
):
    job = db.get(ProcessingJob, job_id)

    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Processing job not found",
        )

    return {
        "id": str(job.id),
        "project_id": str(job.project_id),
        "status": job.status,
        "provider": job.provider,
        "densify": job.densify,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "error": read_job_error(job),
        "queue": queue_state(db, job),
    }


@router.get("/processing-jobs/{job_id}/result")
def download_processing_result(
    job_id: UUID,
    db: Session = Depends(get_db),
):
    job = db.get(ProcessingJob, job_id)

    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Processing job not found",
        )

    if job.status != "completed":
        raise HTTPException(
            status_code=409,
            detail="Processing job is not completed",
        )

    result_path = (
        get_project_directory(job.project_id)
        / "result"
        / str(job.id)
        / "result.zip"
    )

    if not result_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Result archive not found",
        )

    return FileResponse(
        path=result_path,
        filename="result.zip",
        media_type="application/zip",
    )


@router.get("/processing-jobs/{job_id}/report")
def get_processing_report(
    job_id: UUID,
    db: Session = Depends(get_db),
):
    """SK: Kvalita a náklady rekonštrukcie a miesta natáčania, ktoré COLMAP nezaradil.

    EN: Quality and cost of the reconstruction and the filmed places COLMAP could not register."""
    job = db.get(ProcessingJob, job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Processing job not found")

    if job.status != "completed":
        raise HTTPException(status_code=409, detail="Processing job is not completed")

    return _job_report(job)


def _job_report(job: ProcessingJob) -> dict:
    project_directory = get_project_directory(job.project_id)
    archive_path = project_directory / "result" / str(job.id) / "result.zip"

    if not archive_path.is_file():
        raise HTTPException(status_code=404, detail="Result archive not found")

    added_later = {
        Path(image.storage_path).name for image in job.project.images
        if job.started_at and image.created_at > job.started_at
    }

    try:
        return build_report(project_directory, archive_path, added_later)
    except BadZipFile:
        raise HTTPException(status_code=422, detail="Result archive is not a valid ZIP")


@router.get("/reports")
def list_reports(db: Session = Depends(get_db)):
    """SK: Správy všetkých dokončených rekonštrukcií na porovnanie, najnovšie prvé. Úlohy testovacieho workera chýbajú,
    lebo nemajú čo merať. Pri poškodenom alebo chýbajúcom archíve je v riadku len dôvod (error).

    EN: Reports of all finished reconstructions for comparison, newest first. Jobs of the test worker are left out,
    because they have nothing to measure. With a damaged or missing archive the row only has the reason (error).
    """
    jobs = (
        db.query(ProcessingJob)
        .filter(ProcessingJob.status == "completed")
        .order_by(ProcessingJob.finished_at.desc())
        .all()
    )
    rows = []
    for job in jobs:
        row = {
            "job_id": str(job.id),
            "project_id": str(job.project_id),
            "finished_at": job.finished_at,
            "videos": source_names(get_project_directory(job.project_id)),
        }
        try:
            report = _job_report(job)
        except HTTPException as error:
            rows.append({**row, "error": error.detail})
            continue
        if report["registered_images"] is None:
            continue
        del report["gaps"], report["few_images"]
        rows.append({**row, **report})
    return rows


SCENE_NAME = "point_cloud.ply"


@router.get("/processing-jobs/{job_id}/scene.ply")
def download_processing_scene(
    job_id: UUID,
    db: Session = Depends(get_db),
):
    """SK: Natrénovaná scéna 3DGS (point_cloud.ply) z result.zip — pre viewer a render server.

    Pri prvej požiadavke sa súbor vybalí vedľa archívu (scene.ply), ďalej sa posiela z disku.

    EN: Trained 3DGS scene (point_cloud.ply) from result.zip, for the viewer and the rendering server.

    On the first request the file is unpacked next to the archive (scene.ply), later it is sent from the disk.
    """
    job = db.get(ProcessingJob, job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Processing job not found")

    if job.status != "completed":
        raise HTTPException(status_code=409, detail="Processing job is not completed")

    result_directory = get_project_directory(job.project_id) / "result" / str(job.id)
    scene_path = result_directory / "scene.ply"

    if not scene_path.is_file():
        archive_path = result_directory / "result.zip"

        if not archive_path.is_file():
            raise HTTPException(status_code=404, detail="Result archive not found")

        try:
            with ZipFile(archive_path) as archive:
                members = [
                    name for name in archive.namelist()
                    if name.rsplit("/", 1)[-1] == SCENE_NAME
                ]
                if not members:
                    raise HTTPException(
                        status_code=404,
                        detail=f"{SCENE_NAME} not found in result archive",
                    )
                # najplytší výskyt, ak je v archíve viac kópií / the least nested one if the archive has several copies
                member = min(members, key=lambda name: name.count("/"))
                # SK: dve súbežné požiadavky si neprepíšu súbor
                # EN: two simultaneous requests do not overwrite each other's file
                tmp_path = scene_path.with_name(f".scene.{uuid4().hex}.ply.tmp")
                with archive.open(member) as src, tmp_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                tmp_path.replace(scene_path)
        except BadZipFile:
            raise HTTPException(status_code=422, detail="Result archive is not a valid ZIP")

    return FileResponse(
        path=scene_path,
        filename="scene.ply",
        media_type="application/octet-stream",
    )
