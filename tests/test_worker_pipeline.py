"""Worker pipeline without a GPU: the two GPU steps are replaced by fakes that write what the real scripts write."""
import json
import zipfile
from pathlib import Path

import pytest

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
        else:
            raise AssertionError(command)
    return run


def test_pipeline_runs_colmap_then_training_and_packages_result(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "run_command", fake_run_command(calls))
    monkeypatch.setenv("TRAIN_STEPS", "7000")
    inp = tmp_path / "input"
    inp.mkdir()

    archive = pipeline.run_pipeline(inp, tmp_path / "job")

    (colmap_cmd, _), (train_cmd, train_env) = calls
    assert colmap_cmd[2:] == [str(inp), str(tmp_path / "job" / "colmap")]
    # the larger COLMAP model (1, 108 registered images) is trained, with undistortion, 7000 steps, downscale 4
    assert train_cmd[2:] == [str(tmp_path / "job" / "colmap" / "sparse" / "1"), str(inp),
                             str(tmp_path / "job" / "gaussian"), "7000", "4", "1"]
    assert train_env["UNDISTORT_DIR"] == str(tmp_path / "job" / "undistorted")  # per job, never shared
    names = set(zipfile.ZipFile(archive).namelist())
    assert names == {"point_cloud.ply", "metrics.json", "renders/P1.png", "colmap_run.json",
                     "logs/colmap.log", "logs/train.log"}


def test_pipeline_fails_when_training_produced_no_scene(tmp_path, monkeypatch):
    calls = []
    real = fake_run_command(calls)

    def run(command, log_path, env=None):
        real(command, log_path, env)
        if Path(command[1]).name == "train_3dgs.py":
            (Path(command[4]) / "point_cloud.ply").unlink()

    monkeypatch.setattr(pipeline, "run_command", run)
    with pytest.raises(RuntimeError, match="point_cloud.ply"):
        pipeline.run_pipeline(tmp_path / "input", tmp_path / "job")


def test_run_command_raises_on_failure(tmp_path):
    import subprocess
    import sys
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.run_command([sys.executable, "-c", "print('boom'); raise SystemExit(3)"], tmp_path / "x.log")
    assert (tmp_path / "x.log").read_text() == "boom\n"
