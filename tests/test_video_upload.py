import json
import shutil
import subprocess
from io import BytesIO
from uuid import uuid4
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

import backend.main as main
import backend.routers.projects as projects_router
import backend.services.video_service as video_service
from backend.database.database import Base, get_db
from backend.database.models import Project, ProjectImage


pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)

TOTAL_FRAMES = 120  # 4 s * 30 fps


@pytest.fixture(scope="module")
def test_video(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "test.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=duration=4:size=320x240:rate=30",
            "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


@pytest.fixture
def api(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)

    def override_get_db():
        with Session(engine) as session:
            yield session

    main.app.dependency_overrides[get_db] = override_get_db

    def project_directory(project_id):
        return tmp_path / str(project_id)

    monkeypatch.setattr(video_service, "get_project_directory", project_directory)
    monkeypatch.setattr(projects_router, "get_project_directory", project_directory)
    monkeypatch.setattr(video_service, "SessionLocal", sessionmaker(bind=engine))

    try:
        with TestClient(main.app) as client:
            yield client, engine, tmp_path
    finally:
        main.app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def create_project(engine, tmp_path):
    with Session(engine) as db:
        project = Project()
        db.add(project)
        db.commit()
        project_id = str(project.id)
    (tmp_path / project_id / "input").mkdir(parents=True)
    return project_id


def upload(client, project_id, video_path, frame_count=None,
           filename="clip.mp4", interval=None):
    data = {} if frame_count is None else {"frame_count": str(frame_count)}
    if interval is not None:
        data["frame_interval_s"] = str(interval)
    with open(video_path, "rb") as file:
        return client.post(
            f"/projects/{project_id}/video",
            files={"video": (filename, file, "video/mp4")},
            data=data,
        )


def read_frames_json(tmp_path, project_id, video_id):
    path = tmp_path / project_id / "videos" / video_id / "frames.json"
    return json.loads(path.read_text())


# ------------------------------------------------------------------ jednotkové testy / unit

@pytest.mark.parametrize("total,count", [(120, 10), (120, 120), (1000, 300),
                                         (2001, 2000), (37, 10)])
def test_select_frame_indices_unique_and_even(total, count):
    indices = video_service.select_frame_indices(total, count)

    assert len(indices) == count
    assert len(set(indices)) == count
    assert indices == sorted(indices)
    assert 0 <= indices[0] and indices[-1] < total
    gaps = [b - a for a, b in zip(indices, indices[1:])]
    step = total / count
    assert all(abs(gap - step) <= 1 for gap in gaps)


def test_select_frame_indices_caps_at_total():
    assert video_service.select_frame_indices(50, 300) == list(range(50))


# ------------------------------------------------------------------ API

def test_extracts_exact_frame_count(api, test_video):
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)

    response = upload(client, project_id, test_video, frame_count=10)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "uploaded"
    video_id = body["video_id"]

    # TestClient spustí BackgroundTasks ešte pred návratom / TestClient runs BackgroundTasks before returning
    metadata = client.get(f"/projects/{project_id}/videos/{video_id}").json()
    assert metadata["status"] == "done", metadata["error"]
    assert metadata["error"] is None
    assert metadata["total_frames"] == TOTAL_FRAMES
    assert metadata["width"] == 320 and metadata["height"] == 240
    assert metadata["fps"] == pytest.approx(30)
    assert metadata["duration_s"] == pytest.approx(4, abs=0.1)
    assert metadata["requested_frame_count"] == 10
    assert metadata["frame_count_source"] == "user"
    assert metadata["extracted_frame_count"] == 10
    assert metadata["original_filename"] == "clip.mp4"
    assert metadata["size_bytes"] == test_video.stat().st_size

    video_directory = tmp_path / project_id / "videos" / video_id
    assert (video_directory / "source.mp4").exists()

    frames = read_frames_json(tmp_path, project_id, video_id)
    indices = [f["frame_index"] for f in frames]
    assert indices == video_service.select_frame_indices(TOTAL_FRAMES, 10)
    assert len(set(indices)) == 10
    assert all(b - a == 12 for a, b in zip(indices, indices[1:]))
    for frame in frames:
        assert frame["timestamp_s"] == pytest.approx(frame["frame_index"] / 30)

    input_directory = tmp_path / project_id / "input"
    files = sorted(p.name for p in input_directory.iterdir())
    assert files == sorted(f["filename"] for f in frames)
    assert files[0] == f"vid_{video_id[:8]}_f{indices[0]:06d}.jpg"
    with Image.open(input_directory / files[0]) as image:
        assert image.size == (320, 240)  # bez zmeny veľkosti / no resize

    with Session(engine) as db:
        rows = db.scalars(select(ProjectImage)).all()
    assert len(rows) == 10
    assert sorted(r.original_name for r in rows) == files
    assert all(r.size_bytes > 0 for r in rows)


def test_frame_count_above_total_extracts_all(api, test_video):
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)

    video_id = upload(client, project_id, test_video, frame_count=500).json()["video_id"]

    metadata = client.get(f"/projects/{project_id}/videos/{video_id}").json()
    assert metadata["status"] == "done", metadata["error"]
    assert metadata["extracted_frame_count"] == TOTAL_FRAMES

    frames = read_frames_json(tmp_path, project_id, video_id)
    assert [f["frame_index"] for f in frames] == list(range(TOTAL_FRAMES))


@pytest.mark.parametrize("duration,count,basis", [
    (268, 268, "standard"),     # prvé video izby, 4:28 / first room video, 4:28
    (300, 300, "standard"),
    (200, 200, "standard"),
    (199, 200, "raised"),
    (67, 200, "raised"),
    (60, 180, "too_short"),
    (30, 90, "too_short"),
    (1, 10, "too_short"),       # nikdy menej než najmenší povolený počet / never below the smallest allowed number
    (3600, 300, "capped"),
    (None, 300, "unknown_duration"),
])
def test_recommended_frame_count(duration, count, basis):
    r = video_service.recommend_frame_count(duration)
    assert (r["frame_count"], r["basis"]) == (count, basis)


def test_recommendation_is_available_before_upload(api):
    client, _, _ = api
    r = client.get("/videos/recommended-frame-count", params={"duration_s": 600})
    assert r.json() == {"frame_count": 300, "basis": "capped", "seconds_per_frame": 2.0}
    for bad in ("0", "-5", "nan", "inf", "abc"):
        assert client.get("/videos/recommended-frame-count", params={"duration_s": bad}).status_code == 422


def test_recommended_count_is_used_without_frame_count(api, test_video):
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)

    video_id = upload(client, project_id, test_video).json()["video_id"]

    metadata = client.get(f"/projects/{project_id}/videos/{video_id}").json()
    assert metadata["requested_frame_count"] == 12  # 4 s, 3 snímky za sekundu / 4 s, 3 frames per second
    assert metadata["extracted_frame_count"] == 12
    assert metadata["frame_count_source"] == "recommended"
    assert metadata["recommendation"]["basis"] == "too_short"


@pytest.mark.parametrize("duration,interval,count", [
    (268, 1, 268), (268, 2, 134), (268, 0.5, 536),
    (268, 5, 54),               # 53,6 sa zaokrúhli / 53.6 is rounded
    (100, 10, 10), (1000, 0.5, 2000),
])
def test_frame_count_for_interval(duration, interval, count):
    assert video_service.frame_count_for_interval(duration, interval) == count


@pytest.mark.parametrize("duration,interval", [
    (90, 10), (1001, 0.5), (4, 5e-324), (None, 1), (0, 1),
])
def test_interval_outside_the_limits_is_refused(duration, interval):
    with pytest.raises(video_service.InvalidVideoError):
        video_service.frame_count_for_interval(duration, interval)


def test_interval_sets_how_often_frames_are_taken(api, test_video):
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)

    body = upload(client, project_id, test_video, interval=0.2).json()

    assert (body["frame_count_source"], body["requested_interval_s"]) == ("interval", 0.2)
    metadata = client.get(f"/projects/{project_id}/videos/{body['video_id']}").json()
    assert metadata["status"] == "done", metadata["error"]
    assert metadata["requested_frame_count"] == metadata["extracted_frame_count"] == 20
    times = [f["timestamp_s"] for f in read_frames_json(tmp_path, project_id, body["video_id"])]
    assert [b - a for a, b in zip(times, times[1:])] == pytest.approx([0.2] * 19, abs=1e-5)


def test_interval_giving_too_few_frames_stores_nothing(api, test_video):
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)

    response = upload(client, project_id, test_video, interval=1)  # 4 snímky / 4 frames

    assert response.status_code == 400
    assert "too few frames" in response.json()["detail"]
    assert list((tmp_path / project_id / "videos").iterdir()) == []


def test_bad_interval_or_both_fields_return_422(api, test_video):
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)

    for bad in ("0", "-1", "nan", "inf", "abc"):
        assert upload(client, project_id, test_video, interval=bad).status_code == 422
    assert upload(client, project_id, test_video, frame_count=10, interval=0.2).status_code == 422


def test_not_a_video_returns_400(api, tmp_path):
    client, engine, _ = api
    project_id = create_project(engine, tmp_path)

    fake = tmp_path / "fake.mp4"
    fake.write_text("this is not a video")

    response = upload(client, project_id, fake, frame_count=10)

    assert response.status_code == 400
    videos_directory = tmp_path / project_id / "videos"
    assert not videos_directory.exists() or not any(videos_directory.iterdir())


def test_image_without_video_stream_returns_400(api, tmp_path):
    client, engine, _ = api
    project_id = create_project(engine, tmp_path)

    audio = tmp_path / "audio.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
         "-i", "sine=duration=1", str(audio)],
        check=True,
    )

    response = upload(client, project_id, audio, frame_count=10,
                      filename="audio.wav")

    assert response.status_code == 400
    assert "no video stream" in response.json()["detail"]


@pytest.mark.parametrize("frame_count", [0, 9, 2001, 5000])
def test_frame_count_out_of_range_returns_422(api, test_video, frame_count):
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)

    response = upload(client, project_id, test_video, frame_count=frame_count)

    assert response.status_code == 422
    assert not (tmp_path / project_id / "videos").exists()


def test_too_large_returns_413_and_removes_file(api, test_video, monkeypatch):
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)
    monkeypatch.setattr(video_service, "MAX_VIDEO_SIZE", 1000)

    response = upload(client, project_id, test_video, frame_count=10)

    assert response.status_code == 413
    videos_directory = tmp_path / project_id / "videos"
    assert not any(videos_directory.rglob("source.*"))


def test_unknown_project_returns_404(api, test_video):
    client, _, _ = api

    response = upload(client, uuid4(), test_video, frame_count=10)

    assert response.status_code == 404


def test_unknown_video_returns_404(api, tmp_path):
    client, engine, _ = api
    project_id = create_project(engine, tmp_path)

    response = client.get(f"/projects/{project_id}/videos/{uuid4()}")

    assert response.status_code == 404


def test_frames_included_in_input_zip(api, test_video):
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)

    video_id = upload(client, project_id, test_video, frame_count=10).json()["video_id"]
    frames = read_frames_json(tmp_path, project_id, video_id)

    response = client.get(f"/projects/{project_id}/input")

    assert response.status_code == 200
    with ZipFile(BytesIO(response.content)) as archive:
        names = set(archive.namelist())
    assert {f["filename"] for f in frames} <= names


def test_ffmpeg_failure_rolls_back(api, test_video, monkeypatch):
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)

    def broken_session_factory():
        raise RuntimeError("db unavailable")

    monkeypatch.setattr(video_service, "SessionLocal", broken_session_factory)

    video_id = upload(client, project_id, test_video, frame_count=10).json()["video_id"]

    metadata = client.get(f"/projects/{project_id}/videos/{video_id}").json()
    assert metadata["status"] == "failed"
    assert "db unavailable" in metadata["error"]
    assert metadata["extracted_frame_count"] == 0
    assert list((tmp_path / project_id / "input").iterdir()) == []
    with Session(engine) as db:
        assert db.scalars(select(ProjectImage)).all() == []


def test_frames_json_failure_leaves_no_images(api, test_video, monkeypatch):
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)
    write_json = video_service.write_json_atomic

    def failing_write(path, data):
        if path.name == "frames.json":
            raise OSError("disk full")
        write_json(path, data)

    monkeypatch.setattr(video_service, "write_json_atomic", failing_write)
    video_id = upload(client, project_id, test_video, 10).json()["video_id"]

    assert client.get(f"/projects/{project_id}/videos/{video_id}").json()["status"] == "failed"
    with Session(engine) as session:
        assert session.scalars(select(ProjectImage)).all() == []


def test_extracted_frames_are_the_selected_frames(api, test_video, tmp_path):
    """SK: Porovná vybrané JPEG so snímkami dekódovanými priamo podľa indexu.

    EN: Compare extracted JPEGs with frames decoded directly by index.
    """
    client, engine, _ = api
    project_id = create_project(engine, tmp_path)

    video_id = upload(client, project_id, test_video, frame_count=10).json()["video_id"]
    frames = read_frames_json(tmp_path, project_id, video_id)
    input_directory = tmp_path / project_id / "input"

    for frame in (frames[0], frames[5], frames[-1]):
        reference = tmp_path / f"ref_{frame['frame_index']}.jpg"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(test_video),
             "-vf", f"select=eq(n\\,{frame['frame_index']})",
             "-fps_mode", "passthrough", "-frames:v", "1", "-q:v", "2",
             str(reference)],
            check=True,
        )
        with Image.open(reference) as ref, \
                Image.open(input_directory / frame["filename"]) as got:
            assert ref.tobytes() == got.tobytes()


def test_max_frame_count_2000(api, tmp_path):
    client, engine, _ = api
    project_id = create_project(engine, tmp_path)

    long_video = tmp_path / "long.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
         "-i", "testsrc=duration=70:size=64x48:rate=30",
         "-pix_fmt", "yuv420p", str(long_video)],
        check=True,
    )

    video_id = upload(client, project_id, long_video, frame_count=2000).json()["video_id"]

    metadata = client.get(f"/projects/{project_id}/videos/{video_id}").json()
    assert metadata["status"] == "done", metadata["error"]
    assert metadata["total_frames"] == 2100
    assert metadata["extracted_frame_count"] == 2000

    frames = read_frames_json(tmp_path, project_id, video_id)
    indices = [f["frame_index"] for f in frames]
    assert indices == video_service.select_frame_indices(2100, 2000)
    assert len(set(indices)) == 2000
    assert len(list((tmp_path / project_id / "input").iterdir())) == 2000


# ------------------------------------------------------------------ API snímok / frames API

def upload_done(client, project_id, video_path, frame_count=10):
    video_id = upload(client, project_id, video_path, frame_count).json()["video_id"]
    status = client.get(f"/projects/{project_id}/videos/{video_id}").json()["status"]
    assert status == "done"
    return video_id


def test_list_frames(api, test_video):
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)
    video_id = upload_done(client, project_id, test_video)

    response = client.get(f"/projects/{project_id}/videos/{video_id}/frames")

    assert response.status_code == 200
    assert response.json() == read_frames_json(tmp_path, project_id, video_id)
    assert len(response.json()) == 10


def test_list_frames_unknown_video_404(api, tmp_path):
    client, engine, _ = api
    project_id = create_project(engine, tmp_path)

    response = client.get(f"/projects/{project_id}/videos/{uuid4()}/frames")

    assert response.status_code == 404


def test_list_frames_unknown_project_404(api):
    client, _, _ = api

    response = client.get(f"/projects/{uuid4()}/videos/{uuid4()}/frames")

    assert response.status_code == 404


def test_get_frame_file(api, test_video):
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)
    video_id = upload_done(client, project_id, test_video)
    filename = read_frames_json(tmp_path, project_id, video_id)[3]["filename"]

    response = client.get(
        f"/projects/{project_id}/videos/{video_id}/frames/{filename}"
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content == (tmp_path / project_id / "input" / filename).read_bytes()


@pytest.mark.parametrize("filename", [
    "..%2Fvideos",
    "..%2F..%2Fvideo.json",
    "%2E%2E%2F%2E%2E%2Fvideo.json",
    # ".." (doslovné ".." klient sám zjednoduší) / ".." (literal ".." is normalised away by the client)
    "%2E%2E",
    "%2Fetc%2Fpasswd",
    "..%5C..%5Cvideo.json",
    # v input/ existuje, ale nie je snímkou tohto videa / exists in input/, but not a frame of this video
    "other.jpg",
    "vid_00000000_f000000.jpg",
])
def test_get_frame_rejects_unlisted_and_traversal(api, test_video, filename):
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)
    video_id = upload_done(client, project_id, test_video)
    (tmp_path / project_id / "input" / "other.jpg").write_bytes(b"not a frame")

    response = client.get(
        f"/projects/{project_id}/videos/{video_id}/frames/{filename}"
    )

    assert response.status_code == 404
    assert b"not a frame" not in response.content
    assert b'"video_id"' not in response.content


def test_get_frame_rejects_traversal_even_if_listed(api, test_video):
    """SK: Druhá poistka: upravený frames.json nesmie dovoliť únik z input/.

    EN: Defence in depth: a tampered frames.json must not allow escaping input/.
    """
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)
    video_id = upload_done(client, project_id, test_video)

    frames_path = tmp_path / project_id / "videos" / video_id / "frames.json"
    frames = json.loads(frames_path.read_text())
    frames.append({"filename": "../videos", "frame_index": 0, "timestamp_s": 0})
    frames_path.write_text(json.dumps(frames))

    response = client.get(
        f"/projects/{project_id}/videos/{video_id}/frames/..%2Fvideos"
    )

    assert response.status_code == 404


def test_ui_is_served(api):
    client, _, _ = api

    response = client.get("/ui/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Start processing" in response.text
    # SK: priečinok zostavenia existuje vždy, nezostavený viewer vráti 404, nie 500
    # EN: the build folder always exists, a viewer that is not built returns 404, not 500
    assert client.head("/viewer/").status_code in (200, 404)


# ------------------------------------------------------------------ videá z telefónu / phone videos

def test_trimmed_video(api, test_video, tmp_path):
    # SK: strih bez prekódovania nechá v súbore 45 snímok pred začiatkom, prehrávač ani ffmpeg ich neukážu
    # EN: a cut without re-encoding keeps 45 frames before the start in the file, players and ffmpeg do not show them
    trimmed = tmp_path / "trimmed.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "1.5", "-i", str(test_video), "-c", "copy", str(trimmed)],
                   check=True)
    client, engine, root = api
    project_id = create_project(engine, root)
    video_id = upload(client, project_id, trimmed, frame_count=30).json()["video_id"]
    video = client.get(f"/projects/{project_id}/videos/{video_id}").json()
    assert (video["status"], video["total_frames"], video["extracted_frame_count"]) == ("done", 75, 30)


def test_portrait_video_reports_the_size_of_its_frames(api, test_video, tmp_path):
    portrait = tmp_path / "portrait.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", str(test_video), "-c", "copy",
                    str(portrait)], check=True)
    client, engine, root = api
    project_id = create_project(engine, root)
    video_id = upload(client, project_id, portrait, frame_count=10).json()["video_id"]
    video = client.get(f"/projects/{project_id}/videos/{video_id}").json()
    frame = next((root / project_id / "input").glob("*.jpg"))
    assert (video["width"], video["height"]) == Image.open(frame).size == (240, 320)


# ------------------------------------------------------------------ prerušená extrakcia / interrupted extraction

@pytest.mark.parametrize("rows_stored", [False, True])
def test_restart_closes_an_interrupted_extraction(api, test_video, monkeypatch, rows_stored):
    client, engine, root = api
    monkeypatch.setattr(video_service.project_manager, "PROJECTS_DIR", root)
    project_id = create_project(engine, root)
    photo = root / project_id / "input" / "photo.jpg"
    photo.touch()
    video_id = upload(client, project_id, test_video, frame_count=10).json()["video_id"]
    video_service.update_video_metadata(project_id, video_id, status="extracting", extracted_frame_count=0)
    if not rows_stored:
        with Session(engine) as db:
            db.query(ProjectImage).delete()
            db.commit()

    with TestClient(main.app):  # štart aplikácie / start of the application
        pass

    video = client.get(f"/projects/{project_id}/videos/{video_id}").json()
    left = list((root / project_id / "input").glob("vid_*"))
    assert photo.exists() and video_service.videos_in_progress(project_id) == []
    if rows_stored:
        assert (video["status"], video["extracted_frame_count"], len(left)) == ("done", 10, 10)
    else:
        assert (video["status"], left) == ("failed", []) and "Upload the video again" in video["error"]
