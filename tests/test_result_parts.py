"""SK: Nahrávanie veľkého result.zip po častiach: skutočný upload_result() proti skutočnému API.

EN: Upload of a large result.zip in parts: the real upload_result() against the real API.
"""
import io
import os
import zipfile
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database.database import get_db
from backend.database.models import Base, Project, ProcessingJob
from backend.main import app
from backend.services import processing_service
from backend.worker import worker


@pytest.fixture
def setup(tmp_path, monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    project = Project()
    db.add(project)
    db.commit()
    job = ProcessingJob(project_id=project.id, status="processing", provider="t")
    db.add(job)
    db.commit()
    app.dependency_overrides[get_db] = lambda: db
    monkeypatch.setattr(processing_service, "get_project_directory", lambda _id: tmp_path / "project")
    monkeypatch.setattr(worker, "PART_SIZE", 1000)
    monkeypatch.setattr(worker, "BACKEND_URL", "")
    monkeypatch.setattr(worker.time, "sleep", lambda _s: None)
    client = TestClient(app)
    archive = tmp_path / "result.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("point_cloud.ply", os.urandom(3500))
    yield client, job, archive, tmp_path / "project" / "result" / str(job.id)
    app.dependency_overrides.clear()
    db.close()


def test_parts_are_assembled_even_when_one_request_fails(setup, monkeypatch):
    client, job, archive, result = setup
    calls = []

    def post(url, params, files, headers, timeout):
        calls.append(params["index"])
        if len(calls) == 2:
            raise httpx.ConnectError("tunnel down")
        return client.post(url, params=params, files=files)

    monkeypatch.setattr(worker.httpx, "post", post)
    assert worker.upload_result(str(job.id), archive)["status"] == "uploaded"
    assert calls == [0, 1, 1, 2, 3]
    assert (result / "result.zip").read_bytes() == archive.read_bytes()
    assert not (result / "parts").exists()


def test_missing_part_and_unknown_job_are_rejected(setup):
    client, job, _, result = setup
    files = {"part": ("x", io.BytesIO(b"x"))}
    r = client.post(f"/processing-jobs/{job.id}/result/parts?index=1&total=2", files=files)
    assert r.status_code == 409
    assert not (result / "result.zip").exists()
    r = client.post(f"/processing-jobs/{uuid4()}/result/parts?index=0&total=1", files=files)
    assert r.status_code == 409
