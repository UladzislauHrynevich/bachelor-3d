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


def test_report_lists_places_seen_by_few_images(api):  # noqa: F811
    client, engine, root = api
    used = [f"f{i:02d}.jpg" for i in (0, 1, 2, 5, 6, 7, 8)]
    # SK: f03 a f04 v scéne chýbajú, preto f02 a f05 tvoria jeden úsek; 5 susedov už stačí (f07)
    # EN: f03 and f04 are missing in the scene, so f02 and f05 form one run; 5 neighbours are enough (f07)
    counts = dict(zip(used, (9, 9, 4, 0, 9, 5, 1)))
    model = {**COLMAP["models"][0], "neighbours": counts}
    job_id = finished_job(engine, root, {"colmap_run.json": {**COLMAP, "models": [model]}, "metrics.json": {"train_images": used}})
    assert client.get(f"/processing-jobs/{job_id}/report").json()["few_images"] == [
        {"first": "f02.jpg", "last": "f05.jpg", "images": 2, "start_s": 2.0, "end_s": 5.0},
        {"first": "f08.jpg", "last": "f08.jpg", "images": 1, "start_s": 8.0, "end_s": 8.0},
    ]
    older = finished_job(engine, root, {"colmap_run.json": COLMAP, "metrics.json": {"train_images": used}})
    assert client.get(f"/processing-jobs/{older}/report").json()["few_images"] is None
    assert "few_images" not in client.get("/reports").json()[0]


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


def test_reports_of_all_reconstructions(api):  # noqa: F811
    client, engine, root = api
    metrics = {"psnr_test": 25.5, "test_images": ["f00.jpg", "f08.jpg"], "resolution": [960, 540], "num_test": 2}
    results = {
        "same": metrics, "views": {**metrics, "psnr_test": 27}, "size": {**metrics, "resolution": [480, 270]},
    }
    jobs = {name: finished_job(engine, root, {"colmap_run.json": COLMAP, "metrics.json": m, "point_cloud.ply": "x" * 98})
            for name, m in results.items()}
    finished_job(engine, root, {"metadata.json": {}})  # testovací worker / the test worker
    damaged = finished_job(engine, root, {})
    next(root.glob(f"*/result/{damaged}/result.zip")).write_text("not a zip")
    video = next(root.glob(f"*/result/{jobs['same']}")).parents[1] / "videos" / "v" / "video.json"
    video.write_text(json.dumps({"original_filename": "izba.mp4"}))

    rows = client.get("/reports").json()

    assert [r["job_id"] for r in rows] == [damaged, jobs["size"], jobs["views"], jobs["same"]]  # najnovšie prvé / newest first
    assert rows[0]["error"] == "Result archive is not a valid ZIP"
    size, views, same = rows[1:]
    assert (same["psnr"], same["scene_bytes"], same["videos"], views["videos"]) == (25.5, 100, ["izba.mp4"], [])
    # PSNR sa dá porovnať len pri rovnakých snímkach a rozlíšení / PSNR is comparable only for the same images and resolution
    assert same["evaluation_id"] == views["evaluation_id"] != size["evaluation_id"]


def test_reports_without_a_finished_job(api):  # noqa: F811
    client, engine, _ = api
    create_job(engine)
    assert client.get("/reports").json() == []
