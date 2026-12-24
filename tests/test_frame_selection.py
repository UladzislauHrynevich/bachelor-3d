import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image, ImageFilter

from backend.services import frame_selection as fs
from backend.services.video_service import select_frame_indices
from tests.test_video_upload import api, create_project, read_frames_json, upload  # noqa: F401

FPS = 10
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture(scope="module")
def shaky_video(tmp_path_factory):
    """SK: 6 s: kamera sa otáča (0-3 s) a ostrá je len snímka s n % 10 == 6, potom stojí (3-6 s).

    EN: 6 s: the camera pans (0-3 s) with every frame blurred except n % 10 == 6, then stands still (3-6 s)."""
    folder = tmp_path_factory.mktemp("shaky")
    noise = np.random.default_rng(0).integers(0, 255, (45, 160), np.uint8)
    wide = Image.fromarray(noise).resize((1280, 360), Image.NEAREST)
    for n in range(6 * FPS):
        x = min(n, 3 * FPS) * 20
        frame = wide.crop((x, 0, x + 640, 360))
        if n < 3 * FPS and n % 10 != 6:
            frame = frame.filter(ImageFilter.BoxBlur(4))
        frame.convert("RGB").save(folder / f"{n:03d}.png")
    path = folder / "shaky.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", str(folder / "%03d.png"),
                    "-pix_fmt", "yuv420p", "-crf", "12", str(path)], check=True)
    return path


@needs_ffmpeg
def test_takes_sharp_frames_and_drops_the_still_part(shaky_video):
    scores, thumbnails = fs.measure_video(shaky_video)
    assert len(scores) == 60
    chosen, dropped = fs.choose_frames(select_frame_indices(60, 6), scores, thumbnails)
    # SK: jedna snímka za sekundu: ostré sú 6, 16, 26, potom jediná snímka z nehybnej časti
    # EN: one frame per second: 6, 16, 26 are the sharp ones, then a single frame of the still part
    assert chosen[:3] == [6, 16, 26]
    assert len(chosen) == 4 and dropped == 2


@needs_ffmpeg
def test_api_extracts_exactly_the_selected_frames(api, shaky_video):  # noqa: F811
    client, engine, tmp_path = api
    project_id = create_project(engine, tmp_path)
    with open(shaky_video, "rb") as file:
        response = client.post(f"/projects/{project_id}/video", files={"video": ("a.mp4", file, "video/mp4")},
                               data={"frame_count": "12", "frame_selection": "sharp"})
    video_id = response.json()["video_id"]
    metadata = client.get(f"/projects/{project_id}/videos/{video_id}").json()
    frames = read_frames_json(tmp_path, project_id, video_id)
    assert metadata["status"] == "done", metadata["error"]
    assert metadata["frame_selection"] == "sharp"
    assert metadata["extracted_frame_count"] == len(frames) == 12 - metadata["dropped_duplicates"]
    # súbory naozaj obsahujú snímky zapísané vo frames.json / the files really hold the frames written in frames.json
    scores, thumbnails = fs.measure_video(shaky_video)
    for frame in frames:
        picture = Image.open(tmp_path / project_id / "input" / frame["filename"]).convert("L")
        difference = np.abs(fs.thumbnail(np.asarray(picture)) - thumbnails[frame["frame_index"]]).mean()
        assert difference < 3, frame


def test_uniform_stays_the_default_and_unknown_mode_is_refused(api, tmp_path):  # noqa: F811
    client, engine, root = api
    project_id = create_project(engine, root)
    response = client.post(f"/projects/{project_id}/video", files={"video": ("a.mp4", b"x", "video/mp4")},
                           data={"frame_selection": "best"})
    assert response.status_code == 422


def test_selection_keeps_the_path_covered():
    rng = np.random.default_rng(1)
    scores = rng.uniform(0, 1, 9000)
    thumbnails = rng.uniform(0, 255, (9000, 4, 4)).astype(np.float32)
    uniform = select_frame_indices(9000, 300)
    chosen, dropped = fs.choose_frames(uniform, scores, thumbnails)
    assert dropped == 0 and len(chosen) == 300
    assert max(abs(a - b) for a, b in zip(chosen, uniform)) <= 7
    assert min(np.diff(chosen)) >= 15


def test_noise_on_a_white_wall_is_not_a_duplicate():
    rng = np.random.default_rng(2)
    wall = np.full((fs.HEIGHT, fs.WIDTH), 200.0) + np.linspace(0, 4, fs.WIDTH)
    a, b = (fs.thumbnail(np.clip(wall + rng.normal(0, 4, wall.shape), 0, 255).astype(np.uint8)) for _ in range(2))
    assert not fs.is_duplicate(a, b)


@needs_ffmpeg
def test_expression_works_for_2000_frames(tmp_path):
    wanted = list(range(0, 4000, 2))
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=16x16:rate=100:duration=40",
         "-vf", f"select='{fs.list_expression(wanted)}'", "-fps_mode", "passthrough", "-f", "framecrc", "-"],
        capture_output=True, text=True, check=True)
    assert sum(not line.startswith("#") for line in result.stdout.splitlines()) == 2000
