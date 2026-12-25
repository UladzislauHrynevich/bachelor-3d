import json
from datetime import timedelta
from uuid import UUID
from zipfile import ZipFile

from sqlalchemy.orm import Session

from backend.database.models import ProcessingJob, ProjectImage

from tests.test_processing_api import api, create_job  # noqa: F401


def finished_job(engine, root, files):
    job_id, project_id = create_job(engine, completed=True)
    project = root / str(project_id)
    (project / "input").mkdir(parents=True)
    (project / "videos" / "v").mkdir(parents=True)
    names = [f"f{i:02d}.jpg" for i in range(10)]
    for name in names:
        (project / "input" / name).touch()
    (project / "videos" / "v" / "frames.json").write_text(json.dumps(
        [{"filename": n, "frame_index": i * 30, "timestamp_s": float(i)} for i, n in enumerate(names)]))
    result = project / "result" / str(job_id)
    result.mkdir(parents=True)
    with ZipFile(result / "result.zip", "w") as archive:
        for name, content in files.items():
            archive.writestr(name, json.dumps(content))
    return job_id


COLMAP = {"input_images": 10, "models": [{"registered_images": 7, "mean_reprojection_error_px": 0.9},
                                         {"registered_images": 1, "mean_reprojection_error_px": 0.5}],
          "unregistered_images": ["f03.jpg", "f04.jpg"], "time_s": {"total": 60}}


def test_report_lists_places_missing_in_the_scene(api):  # noqa: F811
    client, engine, root = api
    # SK: f09 je registrovaná len v druhom, menšom modeli, preto v scéne tiež chýba
    # EN: f09 is registered only in the second, smaller model, so it is missing in the scene too
    job_id = finished_job(engine, root, {"colmap_run.json": COLMAP, "metrics.json": {
        "psnr_test": 25.5, "ssim_test": 0.9, "fog_share": 0.02,
        "test_images": ["f00.jpg", "f08.jpg"], "train_images": [f"f{i:02d}.jpg" for i in (1, 2, 5, 6, 7)]}, "scene_transform.json": {"levelled": True, "start_pose": [1, 2, 3, 90, 0]}})
    report = client.get(f"/processing-jobs/{job_id}/report").json()
    assert (report["registered_images"], report["input_images"], report["psnr"]) == (7, 10, 25.5)
    assert report["start_pose"] == [1, 2, 3, 90, 0]
    assert report["gaps"] == [
        {"first": "f03.jpg", "last": "f04.jpg", "images": 2, "start_s": 3.0, "end_s": 4.0},
        {"first": "f09.jpg", "last": "f09.jpg", "images": 1, "start_s": 9.0, "end_s": 9.0},
    ]


def test_report_of_the_test_pipeline_is_empty_but_valid(api):  # noqa: F811
    client, engine, root = api
    job_id = finished_job(engine, root, {"metadata.json": {}})
    response = client.get(f"/processing-jobs/{job_id}/report")
    assert response.status_code == 200
    assert response.json()["registered_images"] is None and response.json()["gaps"] == []


def test_report_needs_a_completed_job(api):  # noqa: F811
    client, engine, _ = api
    assert client.get(f"/processing-jobs/{create_job(engine)[0]}/report").status_code == 409


def test_report_ignores_images_added_after_the_job_started(api):  # noqa: F811
    client, engine, root = api
    used = [f"f{i:02d}.jpg" for i in range(10)]
    job_id = finished_job(engine, root, {"colmap_run.json": COLMAP, "metrics.json": {"train_images": used}})
    with Session(engine) as db:
        job = db.get(ProcessingJob, UUID(str(job_id)))
        job.started_at = job.created_at
        for name, minutes in (("f00.jpg", -5), ("g00.jpg", 5)):
            (root / str(job.project_id) / "input" / name).touch()
            db.add(ProjectImage(project_id=job.project_id, original_name=name, storage_path=f"/x/{name}",
                                size_bytes=0, created_at=job.created_at + timedelta(minutes=minutes)))
        db.commit()
    assert client.get(f"/processing-jobs/{job_id}/report").json()["gaps"] == []
