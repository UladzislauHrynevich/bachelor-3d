"""SK: Doplnené opakovania (gpu/run_repeats.py) s náhradou tréningu. EN: Added repeats with a stand-in for training."""
import json

import pytest

from gpu import run_repeats
from gpu.run_room import SERIES

FAKE = '''import json, os, sys
a, e = sys.argv, os.environ
key = e.get("SPLIT_KEY")
n = len(json.load(open(e["SPLITS_FILE"]))["train"][key]) if key else int(a[7]) or 228
views = 33 if "mask" in a[1] else 16
os.makedirs(a[3])
json.dump(dict(undistorted=True, num_train=n, num_test=views, strategy=e.get("STRATEGY", ""), seed=int(e["SEED"]), split_key=key,
    psnr_test=20, ssim_test=.8, psnr_train=28, final_gaussians=1, peak_vram_mb=1, time_train_s=1, downscale=a[5],
    opacity_reset_steps=[3000, 6000, 9000, 12000] if e["OPACITY_RESET"] == "1" and a[4] == "30000" else [],
    per_view=[dict(psnr=20, ssim=.8)] * views), open(a[3] + "/metrics.json", "w"))'''


@pytest.mark.parametrize("kind, runs", [("B", 12), ("room", 8)])
def test_every_run_has_the_planned_setting(kind, runs, tmp_path, monkeypatch, capsys):
    model, photo, *_ = run_repeats.SCENES[kind]
    (tmp_path / "in" / model).mkdir(parents=True)
    (tmp_path / "in" / photo.replace("*", "000001")).touch()
    fake = tmp_path / "train.py"
    fake.write_text(FAKE)
    monkeypatch.setenv("IN", str(tmp_path / "in"))
    monkeypatch.setenv("W", str(tmp_path / "out"))
    monkeypatch.setenv("STRATEGY", "left over from another run")
    assert run_repeats.main(kind, fake) == 0
    log = capsys.readouterr().out
    assert log.count("ROW|") == runs and "failed: []" in log


def test_room_adds_the_third_seed_of_series_x_and_y():
    done = {(n or 228, st) for _, _, n, st in SERIES["X"] + SERIES["Y"]}
    assert {(n, st) for _, _, n, _, st in run_repeats.JOBS["room"]} == done
    assert {seed for _, seed, *_ in run_repeats.JOBS["room"]} == {2}


def test_failed_run_is_reported(tmp_path, monkeypatch):
    (tmp_path / run_repeats.SCENES["B"][0]).mkdir(parents=True)
    (tmp_path / "P1180141.JPG").touch()
    broken = tmp_path / "train.py"
    broken.write_text("raise SystemExit('no GPU')")
    monkeypatch.setenv("IN", str(tmp_path))
    monkeypatch.setenv("W", str(tmp_path / "out"))
    with pytest.raises(SystemExit, match="no GPU"):
        run_repeats.main("B", broken)
