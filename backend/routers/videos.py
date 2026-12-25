from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import (
    APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile,
)
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.database.database import get_db
from backend.services.project_service import get_project
from backend.services import video_service
from backend.services.video_service import (
    MAX_FRAME_COUNT,
    MIN_FRAME_COUNT,
    InvalidVideoError,
    VideoTooLargeError,
)

router = APIRouter()


def _require_project(db: Session, project_id: UUID):
    if get_project(db, project_id) is None:
        raise HTTPException(
            status_code=404,
            detail=f"Project {project_id} not found"
        )


@router.post("/projects/{project_id}/video")
def upload_video(
    project_id: UUID,
    background_tasks: BackgroundTasks,
    video: Annotated[UploadFile, File()],
    frame_count: Annotated[
        int | None, Form(ge=MIN_FRAME_COUNT, le=MAX_FRAME_COUNT)
    ] = None,
    frame_interval_s: Annotated[
        float | None, Form(gt=0, allow_inf_nan=False)
    ] = None,
    frame_selection: Annotated[Literal["uniform", "sharp"], Form()] = "uniform",
    db: Session = Depends(get_db),
):
    _require_project(db, project_id)
    if frame_count is not None and frame_interval_s is not None:
        raise HTTPException(
            status_code=422,
            detail="Send either frame_count or frame_interval_s, not both"
        )

    video_id = uuid4()

    try:
        metadata = video_service.register_video(
            project_id, video_id, video, frame_count, frame_selection,
            frame_interval_s
        )
    except VideoTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error))
    except InvalidVideoError as error:
        raise HTTPException(status_code=400, detail=str(error))

    # vyhodnotí sa až pri volaní, aby ho testy mohli nahradiť / resolved at call time so tests can monkeypatch it
    background_tasks.add_task(video_service.extract_frames, project_id, video_id)

    return {
        "video_id": str(video_id),
        "status": metadata["status"],
        "requested_frame_count": metadata["requested_frame_count"],
        "frame_count_source": metadata["frame_count_source"],
        "requested_interval_s": metadata["requested_interval_s"],
    }


@router.get("/videos/recommended-frame-count")
def get_recommended_frame_count(
    duration_s: Annotated[float, Query(gt=0, allow_inf_nan=False)],
):
    """SK: Odporúčanie pre video tejto dĺžky ešte pred nahraním.

    EN: Recommendation for a video of this length, before it is uploaded."""
    return video_service.recommend_frame_count(duration_s)


@router.get("/projects/{project_id}/videos/{video_id}")
def get_video(
    project_id: UUID,
    video_id: UUID,
    db: Session = Depends(get_db),
):
    _require_project(db, project_id)

    return _require_video(project_id, video_id)


def _require_video(project_id: UUID, video_id: UUID) -> dict:
    metadata = video_service.read_video_metadata(project_id, video_id)
    if metadata is None:
        raise HTTPException(
            status_code=404,
            detail=f"Video {video_id} not found"
        )
    return metadata


@router.get("/projects/{project_id}/videos/{video_id}/frames")
def list_video_frames(
    project_id: UUID,
    video_id: UUID,
    db: Session = Depends(get_db),
):
    """SK: Obsah frames.json; prázdny zoznam, kým sa extrakcia neskončí.

    EN: Contents of frames.json; empty list while extraction is not done.
    """
    _require_project(db, project_id)
    _require_video(project_id, video_id)
    return video_service.read_frames(project_id, video_id)


@router.get("/projects/{project_id}/videos/{video_id}/frames/{filename}")
def get_video_frame(
    project_id: UUID,
    video_id: UUID,
    filename: str,
    db: Session = Depends(get_db),
):
    _require_project(db, project_id)
    _require_video(project_id, video_id)

    # SK: Posielajú sa iba názvy uvedené vo frames.json, takže "../", absolútne cesty a súbory iných videí neprejdú.
    # EN: Only names listed in frames.json are served, which rules out
    # "../", absolute paths and files of other videos.
    allowed = {f["filename"] for f in video_service.read_frames(project_id, video_id)}
    if filename not in allowed:
        raise HTTPException(status_code=404, detail="Frame not found")

    input_directory = (
        video_service.get_project_directory(project_id) / "input"
    ).resolve()
    path = (input_directory / filename).resolve()
    if path.parent != input_directory or not path.is_file():
        raise HTTPException(status_code=404, detail="Frame not found")

    return FileResponse(path, media_type="image/jpeg")
