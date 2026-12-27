"""SK: Regresné testy chýb nájdených pri kontrole kódu (16.12.2026).

EN: Regression tests for the issues found in the code review (16.12.2026).
"""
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

    import backend.project_manager as project_manager
    # POST /projects vytvára priečinky tu, nie v storage/ / POST /projects creates folders here, not in storage/
    monkeypatch.setattr(project_manager, "PROJECTS_DIR", tmp_path)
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
            complete_processing_job(db, job.id)  # stále čaká / still pending
        job_id = str(job.id)
    response = api.post(f"/processing-jobs/{job_id}/complete")
    assert response.status_code == 409


def test_claim_is_atomic_when_another_worker_wins(engine):
    """SK: Worker A načíta najstaršiu čakajúcu úlohu, worker B ju prevezme skôr; A musí dostať ďalšiu, nie tú istú.

    EN: Worker A reads the oldest pending job, worker B claims it first; A must take the next one, not the same.
    """
    project_id = new_project(engine)
    with Session(engine) as db:
        first = create_processing_job(db, project_id).id
        second = create_processing_job(db, project_id).id

    with Session(engine) as worker_a, Session(engine) as worker_b:
        raced = {"done": False}

        def rival_claims_first():
            if not raced["done"]:
                raced["done"] = True
                assert claim_next_pending_job(worker_b).id == first  # B je rýchlejší / B is faster

        # SK: B sa dostane na rad, keď A už načítal čakajúcu úlohu, ale ešte nezapísal jej prevzatie (v opravenom kóde
        # je zápis príkaz UPDATE, v starom obyčajný commit)
        # EN: B gets in after A has read the pending job but before A writes its claim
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
        # napr. po nahratí zlyhalo ohlásenie "complete" / e.g. reporting "complete" failed after the upload
        fail_processing_job(db, job.id)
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


def test_densification_method_travels_from_the_request_to_the_worker(engine, api, monkeypatch):
    from backend.worker import pipeline, worker

    project_id = new_project(engine, with_image=True)
    url = f"/projects/{project_id}/process"
    assert api.post(url, params={"densify": "other"}).status_code == 422
    chosen = [api.post(url).json(), api.post(url, params={"densify": "mcmc"}).json()]
    assert [job["densify"] for job in chosen] == ["default", "mcmc"]
    assert api.get(f"/processing-jobs/{chosen[1]['job_id']}").json()["densify"] == "mcmc"

    used = []
    monkeypatch.setattr(worker, "PIPELINE", "3dgs")
    monkeypatch.setattr(worker, "claim_job", lambda: api.post("/processing-jobs/claim").json()["job"])
    for name in ("download_input", "extract_input", "upload_result", "update_job_status"):
        monkeypatch.setattr(worker, name, lambda *args: None)
    monkeypatch.setattr(pipeline, "run_pipeline", lambda *args, **options: used.append(options))
    worker.process_next_job()
    worker.process_next_job()
    assert used == [{}, {"densify": "mcmc"}]


def test_input_zip_is_temporary(engine, api, tmp_path):
    project_id = new_project(engine)
    (tmp_path / str(project_id) / "input").mkdir(parents=True)
    (tmp_path / str(project_id) / "input" / "a.jpg").write_bytes(b"x")

    response = api.get(f"/projects/{project_id}/input")
    assert response.status_code == 200
    assert ZipFile(BytesIO(response.content)).namelist() == ["a.jpg"]
    # po odoslaní zmazané / removed after sending
    assert glob.glob(f"{tempfile.gettempdir()}/{project_id}_input_*") == []


# ---- SK: po kontrole, časť 2: token workera, opustené úlohy, žiadne absolútne cesty ----
# ---- EN: after review, part 2: worker token, abandoned jobs, no absolute paths ----

def test_worker_endpoints_require_token_when_configured(engine, api, monkeypatch):
    monkeypatch.setenv("WORKER_TOKEN", "s3cret")
    assert api.post("/processing-jobs/claim").status_code == 401
    assert api.post("/processing-jobs/claim", headers={"Authorization": "Bearer wrong"}).status_code == 401
    ok = api.post("/processing-jobs/claim", headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200 and ok.json() == {"job": None}
    project_id = new_project(engine)
    assert api.get(f"/projects/{project_id}/input").status_code == 401
    # SK: endpointy pre používateľa zostávajú otvorené (lokálne rozhranie nemá token)
    # EN: user-facing endpoints stay open (local UI has no token)
    assert api.post("/projects").status_code == 200


def test_worker_endpoints_open_without_token(api, monkeypatch):
    monkeypatch.delenv("WORKER_TOKEN", raising=False)
    assert api.post("/processing-jobs/claim").status_code == 200


def test_abandoned_job_is_requeued_and_claimed_again(engine, monkeypatch, tmp_path):
    from datetime import datetime, timedelta, timezone
    from backend.services.processing_service import requeue_stale_jobs

    monkeypatch.setattr(processing_service, "get_project_directory", lambda pid: tmp_path / str(pid))
    monkeypatch.setenv("JOB_STALE_HOURS", "12")
    project_id = new_project(engine)
    with Session(engine) as db:
        job = create_processing_job(db, project_id)
        claim_next_pending_job(db)
        (tmp_path / str(project_id) / "result" / str(job.id)).mkdir(parents=True)
        now = datetime.now(timezone.utc)
        # ešte v limite relácie / still within the session limit
        assert requeue_stale_jobs(db, now + timedelta(hours=11)) == []
        assert requeue_stale_jobs(db, now + timedelta(hours=13)) == [job.id]
        db.refresh(job)
        assert job.status == "pending" and job.started_at is None
        assert not (tmp_path / str(project_id) / "result" / str(job.id)).exists()
        assert claim_next_pending_job(db).id == job.id


def test_image_upload_does_not_expose_server_paths(engine, api):
    from PIL import Image
    project_id = api.post("/projects").json()["project_id"]
    buf = BytesIO()
    Image.new("RGB", (4, 4)).save(buf, "PNG")
    response = api.post(f"/projects/{project_id}/images", files=[("images", ("a.png", buf.getvalue(), "image/png"))])
    assert response.status_code == 200
    item = response.json()["images"][0]
    assert "storage_path" not in item and "/" not in item["storage_name"]


def test_process_refused_during_the_first_video_of_an_empty_project(engine, api, tmp_path):
    # SK: predtým „Project has no images“, hoci stačilo počkať / EN: used to be "Project has no images", waiting was enough
    project_id = new_project(engine)
    video_dir = tmp_path / str(project_id) / "videos" / "abc"
    video_dir.mkdir(parents=True)
    (video_dir / "video.json").write_text(json.dumps({"status": "extracting"}))
    assert api.post(f"/projects/{project_id}/process").status_code == 409


def test_failed_job_shows_the_reason_until_the_retry(engine, api):
    project_id = new_project(engine)
    with Session(engine) as db:
        job_id = str(create_processing_job(db, project_id).id)
        claim_next_pending_job(db)
    url = f"/processing-jobs/{job_id}"

    assert api.post(f"{url}/fail", json={"error": "x" * 5000 + "out of memory"}).status_code == 200
    error = api.get(url).json()["error"]
    assert len(error) == 4001 and error.endswith("out of memory")
    assert api.post(f"{url}/fail", json={"error": "late"}).status_code == 409  # dôvod sa neprepíše / the reason stays
    assert api.get(url).json()["error"] == error

    assert api.post(f"{url}/retry").status_code == 200
    assert api.get(url).json()["error"] is None
    with Session(engine) as db:
        claim_next_pending_job(db)
    assert api.post(f"{url}/fail").status_code == 200  # starší worker bez dôvodu / an older worker without a reason
    assert api.get(url).json()["error"] is None
