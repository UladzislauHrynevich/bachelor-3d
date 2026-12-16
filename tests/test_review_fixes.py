"""Regression tests for the issues found in the code review (16.12.2026)."""
import glob
import json
import tempfile
from io import BytesIO
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Update, create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

import backend.main as main
import backend.routers.processing as processing_router
import backend.routers.projects as projects_router
import backend.services.processing_service as processing_service
from backend.database.database import Base, get_db
from backend.database.models import ProcessingJob, Project, ProjectImage
from backend.services import video_service
from backend.services.processing_service import (
    claim_next_pending_job,
    complete_processing_job,
    create_processing_job,
    fail_processing_job,
    retry_processing_job,
)


@pytest.fixture
def engine():
    engine = create_engine("sqlite+pysqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def api(engine, tmp_path, monkeypatch):
    def override_get_db():
        with Session(engine) as session:
            yield session

    project_dir = lambda project_id: tmp_path / str(project_id)
    for module in (processing_router, projects_router, processing_service, video_service):
        monkeypatch.setattr(module, "get_project_directory", project_dir)
    main.app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(main.app) as client:
            yield client
    finally:
        main.app.dependency_overrides.pop(get_db, None)


def new_project(engine, with_image=False):
    with Session(engine) as db:
        project = Project()
        db.add(project)
        db.flush()
        if with_image:
            db.add(ProjectImage(project_id=project.id, original_name="a.jpg", storage_path="a.jpg", size_bytes=1))
        db.commit()
        return project.id


def test_complete_requires_processing_job(engine, api):
    project_id = new_project(engine)
    with Session(engine) as db:
        job = create_processing_job(db, project_id)
        with pytest.raises(ValueError, match="processing"):
            complete_processing_job(db, job.id)  # still pending
        job_id = str(job.id)
    response = api.post(f"/processing-jobs/{job_id}/complete")
    assert response.status_code == 409


def test_claim_is_atomic_when_another_worker_wins(engine):
    """Worker A reads the oldest pending job, worker B claims it first; A must take the next one, not the same."""
    project_id = new_project(engine)
    with Session(engine) as db:
        first = create_processing_job(db, project_id).id
        second = create_processing_job(db, project_id).id

    with Session(engine) as worker_a, Session(engine) as worker_b:
        raced = {"done": False}

        def rival_claims_first():
            if not raced["done"]:
                raced["done"] = True
                assert claim_next_pending_job(worker_b).id == first  # B is faster

        # B gets in after A has read the pending job but before A writes its claim
        # (the write is an UPDATE statement in the fixed code, a plain commit in the old one)
        original_execute, original_commit = worker_a.execute, worker_a.commit

        def execute(statement, *args, **kwargs):
            if isinstance(statement, Update):
                rival_claims_first()
            return original_execute(statement, *args, **kwargs)

        def commit():
            rival_claims_first()
            return original_commit()

        worker_a.execute, worker_a.commit = execute, commit
        claimed = claim_next_pending_job(worker_a)

    assert claimed is not None and claimed.id == second
    with Session(engine) as db:
        assert {j.status for j in db.query(ProcessingJob)} == {"processing"}


def test_retry_clears_previous_result_so_new_attempt_can_upload(engine, api, tmp_path):
    project_id = new_project(engine)
    with Session(engine) as db:
        job = create_processing_job(db, project_id)
        claim_next_pending_job(db)
        job_id = str(job.id)

    archive = BytesIO()
    with ZipFile(archive, "w") as z:
        z.writestr("metadata.json", "{}")
    upload = lambda: api.post(f"/processing-jobs/{job_id}/result",
                              files={"archive": ("result.zip", archive.getvalue(), "application/zip")})

    assert upload().status_code == 200
    with Session(engine) as db:
        fail_processing_job(db, job.id)  # e.g. reporting "complete" failed after the upload
        retry_processing_job(db, job.id)
        claim_next_pending_job(db)
    assert not (tmp_path / str(project_id) / "result" / job_id / "result.zip").exists()
    assert upload().status_code == 200


def test_process_refused_while_video_frames_are_extracting(engine, api, tmp_path):
    project_id = new_project(engine, with_image=True)
    video_dir = tmp_path / str(project_id) / "videos" / "abc"
    video_dir.mkdir(parents=True)
    (video_dir / "video.json").write_text(json.dumps({"status": "extracting"}))

    response = api.post(f"/projects/{project_id}/process")
    assert response.status_code == 409 and "abc" in response.json()["detail"]

    (video_dir / "video.json").write_text(json.dumps({"status": "done"}))
    assert api.post(f"/projects/{project_id}/process").status_code == 200


def test_input_zip_is_temporary(engine, api, tmp_path):
    project_id = new_project(engine)
    (tmp_path / str(project_id) / "input").mkdir(parents=True)
    (tmp_path / str(project_id) / "input" / "a.jpg").write_bytes(b"x")

    response = api.get(f"/projects/{project_id}/input")
    assert response.status_code == 200
    assert ZipFile(BytesIO(response.content)).namelist() == ["a.jpg"]
    assert glob.glob(f"{tempfile.gettempdir()}/{project_id}_input_*") == []  # removed after sending
