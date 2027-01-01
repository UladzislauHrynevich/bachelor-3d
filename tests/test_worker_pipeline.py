"""SK: Reťazec workera bez GPU: oba GPU kroky nahrádzajú náhrady, ktoré zapíšu to isté čo skutočné skripty.

EN: Worker pipeline without a GPU: the two GPU steps are replaced by fakes that write what the real scripts write.
"""
import json
import os
import sys
import zipfile
from pathlib import Path

import pytest
from PIL import Image

import backend.worker.pipeline as pipeline


def fake_run_command(calls):
    def run(command, log_path, env=None):
        calls.append((command, env))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("log\n")
        script = Path(command[1]).name
        if script == "colmap_reference.py":
            out = Path(command[3])
            for i in (0, 1):
                (out / "sparse" / str(i)).mkdir(parents=True)
            (out / "colmap_run.json").write_text(json.dumps({"models": [
                {"model": 0, "registered_images": 20, "points3D": 900},
                {"model": 1, "registered_images": 108, "points3D": 50000},
            ]}))
        elif script == "train_3dgs.py":
            out = Path(command[4])
            (out / "renders").mkdir(parents=True)
            (out / "renders" / "P1.png").write_bytes(b"png")
            (out / "point_cloud.ply").write_bytes(b"ply")
            (out / "metrics.json").write_text("{}")
        elif script == "room_level.py":
            Path(command[4]).write_bytes(b"levelled")
            Path(command[5]).write_text(json.dumps({"levelled": True}))
        else:
            raise AssertionError(command)
    return run


def test_pipeline_runs_colmap_then_training_and_packages_result(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "run_command", fake_run_command(calls))
    monkeypatch.setenv("TRAIN_STEPS", "7000")
    inp = tmp_path / "input"
    inp.mkdir()
    Image.new("RGB", (4000, 3000)).save(inp / "a.jpg")

    archive = pipeline.run_pipeline(inp, tmp_path / "job")

    (colmap_cmd, _), (train_cmd, train_env), (level_cmd, _) = calls
    assert colmap_cmd[2:] == [str(inp), str(tmp_path / "job" / "colmap")]
    # SK: trénuje sa väčší model COLMAP (1, 108 registrovaných snímok), s narovnaním, 7000 krokov, zmenšenie 4
    # EN: the larger COLMAP model (1, 108 registered images) is trained, with undistortion, 7000 steps, downscale 4
    assert train_cmd[2:] == [str(tmp_path / "job" / "colmap" / "sparse" / "1"), str(inp),
                             str(tmp_path / "job" / "gaussian"), "7000", "4", "1"]
    # pre každú úlohu vlastný, nikdy spoločný / per job, never shared
    assert train_env["UNDISTORT_DIR"] == str(tmp_path / "job" / "undistorted")
    names = set(zipfile.ZipFile(archive).namelist())
    # najlepšie overené nastavenie / best verified setting
    assert json.loads(train_env["STRATEGY"]) == {"grow_grad2d": 0.0004}
    assert level_cmd[2] == train_cmd[2]
    assert zipfile.ZipFile(archive).read("point_cloud.ply") == b"levelled"
    assert names == {"scene_transform.json", "point_cloud.ply", "metrics.json", "renders/P1.png", "colmap_run.json",
                     "logs/colmap.log", "logs/train.log", "logs/level.log"}


@pytest.mark.parametrize("size,expected", [((1920, 1080), 2), ((1080, 1920), 2), ((3840, 2160), 4), ((800, 600), 1)])
def test_downscale_keeps_the_long_side_near_1000_px(tmp_path, size, expected):
    Image.new("RGB", size).save(tmp_path / "a.jpg")
    assert pipeline.downscale_for(tmp_path) == expected


def test_failed_levelling_keeps_the_trained_scene(tmp_path, monkeypatch):
    import subprocess

    real = fake_run_command([])

    def run(command, log_path, env=None):
        if Path(command[1]).name == "room_level.py":
            raise subprocess.CalledProcessError(1, command)
        real(command, log_path, env)

    monkeypatch.setattr(pipeline, "run_command", run)
    monkeypatch.setenv("TRAIN_DOWNSCALE", "4")
    (tmp_path / "input").mkdir()
    archive = zipfile.ZipFile(pipeline.run_pipeline(tmp_path / "input", tmp_path / "job"))
    assert archive.read("point_cloud.ply") == b"ply"
    assert json.loads(archive.read("scene_transform.json"))["levelled"] is False


def test_mcmc_does_not_get_the_default_strategy_options(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "run_command", fake_run_command(calls))
    monkeypatch.setenv("DENSIFY", "mcmc")
    monkeypatch.setenv("TRAIN_DOWNSCALE", "4")
    pipeline.run_training(tmp_path / "sparse", tmp_path, tmp_path / "job")
    assert "STRATEGY" not in calls[0][1]


def test_empty_densify_on_the_worker_means_the_standard_method(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "run_command", fake_run_command(calls))
    monkeypatch.setenv("DENSIFY", "")
    monkeypatch.setenv("TRAIN_DOWNSCALE", "4")
    pipeline.run_training(tmp_path / "sparse", tmp_path, tmp_path / "job")
    assert json.loads(calls[0][1]["STRATEGY"]) == {"grow_grad2d": 0.0004}


@pytest.mark.parametrize("worker,expected", [
    ({}, {"cap_max": 1500000}),
    ({"STRATEGY": '{"grow_grad2d": 0.0002}'}, {"cap_max": 1500000}),
    ({"DENSIFY": "mcmc", "STRATEGY": '{"cap_max": 500000}'}, {"cap_max": 500000}),
])
def test_job_can_choose_mcmc(tmp_path, monkeypatch, worker, expected):
    calls = []
    monkeypatch.setattr(pipeline, "run_command", fake_run_command(calls))
    for name, value in worker.items():
        monkeypatch.setenv(name, value)
    (tmp_path / "input").mkdir()
    Image.new("RGB", (1000, 800)).save(tmp_path / "input" / "a.jpg")
    pipeline.run_pipeline(tmp_path / "input", tmp_path / "job", densify="mcmc")
    env = calls[1][1]
    assert (env["DENSIFY"], json.loads(env["STRATEGY"])) == ("mcmc", expected)


def test_pipeline_fails_when_training_produced_no_scene(tmp_path, monkeypatch):
    calls = []
    real = fake_run_command(calls)

    def run(command, log_path, env=None):
        real(command, log_path, env)
        if Path(command[1]).name == "train_3dgs.py":
            (Path(command[4]) / "point_cloud.ply").unlink()

    monkeypatch.setattr(pipeline, "run_command", run)
    monkeypatch.setenv("TRAIN_DOWNSCALE", "4")
    with pytest.raises(RuntimeError, match="point_cloud.ply"):
        pipeline.run_pipeline(tmp_path / "input", tmp_path / "job")


def test_run_command_raises_on_failure(tmp_path):
    import subprocess
    import sys
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.run_command([sys.executable, "-c", "print('boom'); raise SystemExit(3)"], tmp_path / "x.log")
    assert (tmp_path / "x.log").read_text() == "boom\n"


@pytest.mark.parametrize("env", [None, dict(os.environ)])
def test_log_is_readable_while_the_command_runs(tmp_path, env):
    # SK: príkaz sa skončí úspešne, len ak v logu nájde vlastný prvý riadok ešte počas behu
    # EN: the command succeeds only if it finds its own first line in the log while it is still running
    script = tmp_path / "step.py"
    script.write_text(
        "import pathlib, sys, time\n"
        "print('matching started')\n"
        "end = time.time() + 5\n"
        "while 'matching started' not in pathlib.Path(sys.argv[1]).read_text():\n"
        "    if time.time() > end: raise SystemExit('the log is empty')\n"
        "    time.sleep(0.05)\n"
    )
    log = tmp_path / "x.log"
    pipeline.run_command([sys.executable, str(script), str(log)], log, env=env)


def test_worker_reports_the_end_of_the_output_of_a_failed_step(tmp_path):
    import subprocess
    import sys

    from backend.worker.worker import describe_error

    script = tmp_path / "train_3dgs.py"
    script.write_text("for i in range(100): print('step', i)\nraise SystemExit('CUDA out of memory')")
    with pytest.raises(subprocess.CalledProcessError) as caught:
        pipeline.run_command([sys.executable, str(script)], tmp_path / "x.log")
    text = describe_error(caught.value)
    assert text.startswith("train_3dgs.py ended with code 1") and "CUDA out of memory" in text and "step 5\n" not in text
    assert describe_error(ValueError("No images")) == "ValueError: No images"


def test_repeated_job_starts_in_a_clean_folder(tmp_path, monkeypatch):
    import backend.worker.worker as worker

    left_over = tmp_path / "job" / "colmap" / "database.db"
    left_over.parent.mkdir(parents=True)
    left_over.touch()
    monkeypatch.setattr(worker, "WORKSPACE", tmp_path)
    monkeypatch.setattr(worker, "claim_job", lambda: {"id": "job", "project_id": "p"})
    reported = []
    monkeypatch.setattr(worker, "update_job_status", lambda *args: reported.append(args))

    def download(project_id, destination):
        assert destination.parent.is_dir() and not left_over.exists()
        raise ValueError("stop here")

    monkeypatch.setattr(worker, "download_input", download)
    with pytest.raises(ValueError):
        worker.process_next_job()
    assert reported == [("job", "fail", "ValueError: stop here")]
