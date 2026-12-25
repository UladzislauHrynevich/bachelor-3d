"""SK: Skripty vlastnej izby (série V–Y) bez GPU: zoznam behov, zvislica, otočenie modelu, masky obrazoviek.

EN: Scripts of the own room (series V–Y) without a GPU: list of runs, vertical, model rotation, screen masks.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpu import run_room

np = pytest.importorskip("numpy")
# skripty v gpu/ sa importujú navzájom ako pri spustení / scripts in gpu/ import each other as when started
sys.path.insert(0, str(Path(run_room.__file__).parent))

from room_level import between, find_up, rotate, sh_basis, start_pose, unit, viewer_pose  # noqa: E402

FAKE_TRAIN = """
import json, os, sys
from pathlib import Path
out = Path(sys.argv[3]); out.mkdir(parents=True)
e = os.environ
(out / "metrics.json").write_text(json.dumps(dict(num_train=int(sys.argv[7]), psnr_test=20, ssim_test=.8, psnr_train=30,
    final_gaussians=1, peak_vram_mb=1, time_train_s=1, undistorted=True, opacity_reset_steps=[3000], per_view=[{"psnr": 20}],
    args=sys.argv[4:], env=[e["SEED"], e.get("STRATEGY", ""), e["OPACITY_RESET"], "SPLITS_FILE" in e])))
"""


def test_series_match_the_plan():
    s = run_room.SERIES
    assert {k: len(v) for k, v in s.items()} == {"V": 9, "W": 6, "X": 2, "Y": 14, "T": 8}
    # X a Y spolu: každé N a nastavenie so seedom 0 aj 1 / X and Y together: every N and setting with seeds 0 and 1
    done = {(n, st, seed) for name, seed, n, st in s["X"] + s["Y"]}
    assert done == {(n, st, seed) for n in (0, 150, 100, 50) for st in ("", run_room.GROW) for seed in (0, 1)}
    # poradie z logu Kaggle / order from the Kaggle log
    assert [j[0] for j in s["Y"]][:8] == ["expY_base_n150_s0", "expY_grow4_n150_s0", "expY_base_n100_s0", "expY_grow4_n100_s0",
                                          "expY_base_n50_s0", "expY_grow4_n50_s0", "expY_base_nall_s1", "expY_grow4_nall_s1"]


def test_runner_passes_settings_and_prints_rows(tmp_path, monkeypatch, capsys):
    fake = tmp_path / "train.py"
    fake.write_text(FAKE_TRAIN)
    monkeypatch.setattr(run_room, "TRAIN", fake)
    monkeypatch.setenv("SPLITS_FILE", "x.json")
    run_room.main("W", "sparse", "images", tmp_path / "out")
    m = json.loads((tmp_path / "out/expW_grow4_n50_s1/metrics.json").read_text())
    assert m["args"] == ["30000", "2", "1", "50"] and m["env"] == ["1", run_room.GROW, "1", False]
    rows = [r for r in capsys.readouterr().out.splitlines() if r.startswith("ROW|")]
    assert len(rows) == 6 and all(len(r.split("|")) == 14 for r in rows)


def test_tuning_measures_only_validation_views():
    assert all(job[4]["EVAL_SET"] == "val" for job in run_room.SERIES["T"])
    assert {job[2] for job in run_room.SERIES["T"]} == {0, 50}
    final = run_room.jobs_of("U:mcmc")
    assert len(final) == 8 and all("EVAL_SET" not in job[4] and job[4]["DENSIFY"] == "mcmc" for job in final)
    assert len(run_room.jobs_of("S:grow4")) == 6
    with pytest.raises(KeyError):
        run_room.jobs_of("U:unknown")


def test_candidate_settings_reach_training_and_do_not_leak(tmp_path, monkeypatch):
    fake = tmp_path / "train.py"
    fake.write_text(FAKE_TRAIN.replace('"SPLITS_FILE" in e]', 'e.get("DENSIFY"), e.get("OPACITY_REG")]')
                    .replace("psnr_test=20, ssim_test=.8", "eval_set='val', psnr_val=20, ssim_val=.8"))
    monkeypatch.setattr(run_room, "TRAIN", fake)
    monkeypatch.setenv("DENSIFY", "mcmc")
    monkeypatch.setenv("DOWNSCALE", "4")
    run_room.main("T", "sparse", "images", tmp_path / "out")

    def env(name):
        m = json.loads((tmp_path / "out" / name / "metrics.json").read_text())
        assert m["args"][1] == "4"
        return m["env"][3:]

    assert env("expT_mcmc_n50_s0") == ["mcmc", None]
    assert env("expT_grow4_nall_s0") == [None, None]
    assert env("expT_grow4reg_nall_s0") == [None, "0.01"]


def test_time_limit_stops_new_runs(tmp_path, monkeypatch, capsys):
    fake = tmp_path / "train.py"
    fake.write_text(FAKE_TRAIN)
    monkeypatch.setattr(run_room, "TRAIN", fake)
    monkeypatch.setenv("LIMIT_H", "1")
    run_room.main("W", "sparse", "images", tmp_path / "out")
    assert "ROW|" not in capsys.readouterr().out


def test_find_up_recovers_tilted_room():
    rng = np.random.default_rng(1)
    up = unit(np.array([.2, -1, .15]))
    R = between(np.array([0, 0, 1.]), up)
    normals = np.repeat([[0, 0, 1.], [1, 0, 0], [0, 1, 0]], 500, 0) @ R.T
    normals = unit(normals + rng.normal(scale=.03, size=normals.shape))
    found, _ = find_up(normals, np.ones(len(normals)), np.array([0, -1., 0]))
    assert np.degrees(np.arccos(min(1, found @ up))) < 1


def test_rotate_keeps_appearance():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(5, 62)).astype(np.float32)
    before = A.copy()
    R = between(unit(np.array([.3, -1, .2])), np.array([0, -1., 0]))
    rotate(A, R)
    d = unit(rng.normal(size=(20, 3)))
    # farba videná z otočeného smeru je rovnaká / the colour seen from the rotated direction is the same
    old = before[:, 9:54].reshape(5, 3, 15) @ sh_basis(d).T
    new = A[:, 9:54].reshape(5, 3, 15) @ sh_basis(d @ R.T).T
    assert np.allclose(old, new, atol=1e-4)
    assert np.allclose(A[:, :3], before[:, :3] @ R.T, atol=1e-5)

    def mat(q):
        w, x, y, z = unit(q).T
        return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                         2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                         2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)

    assert np.allclose(mat(A[:, 58:62]), R @ mat(before[:, 58:62]), atol=1e-5)


def test_screen_mask():
    cv2 = pytest.importorskip("cv2")
    from room_masks import screen

    im = np.full((480, 270, 3), 120, np.uint8)
    im[100:200, 60:200] = cv2.cvtColor(np.uint8([[[100, 150, 220]]]), cv2.COLOR_HSV2BGR)[0, 0]
    m = screen(im)
    assert m[100:200, 60:200].all() and not m[300:].any() and .1 < m.mean() < .2


def test_viewer_pose_is_the_inverse_of_the_render_server():
    from render_server import pose_to_viewmat

    pose = [1.5, -0.7, 3.0, 40.0, -20.0]
    # SK: scéna otočená o R: kamera COLMAP vidí pôvodné body, viewer otočené
    # EN: the scene rotated by R: the COLMAP camera sees the original points, the viewer the rotated ones
    R = between(np.array([0.2, -1, 0.1]), np.array([0, -1.0, 0]))
    view = np.array(pose_to_viewmat(*pose))
    view[:3, :3] = view[:3, :3] @ R
    assert np.allclose(viewer_pose(view[:3], R), pose)


def test_start_pose_prefers_a_level_view_with_many_points(monkeypatch):
    def image(pitch, points, has_pose=True):
        from render_server import pose_to_viewmat
        matrix = np.array(pose_to_viewmat(points, 0, 0, 0, pitch))[:3]
        return SimpleNamespace(has_pose=has_pose, num_points3D=points, cam_from_world=SimpleNamespace(matrix=lambda: matrix))

    images = {1: image(-10, 50), 2: image(-80, 900), 3: image(5, 200), 4: image(0, 999, has_pose=False)}
    monkeypatch.setitem(sys.modules, "pycolmap",
                        SimpleNamespace(Reconstruction=lambda path: SimpleNamespace(images=images)))
    assert start_pose("sparse", np.eye(3)) == pytest.approx([200, 0, 0, 0, 5])
