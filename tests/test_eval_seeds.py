import json

import pytest

from gpu.eval_seeds import find_runs, summarize, write


def make_run(root, prefix, n, seed, psnrs, train=None):
    d = root / "input" / f"nb_{prefix}" / f"{prefix}_n{n}_30k"
    d.mkdir(parents=True)
    views = [{"image": f"P{i}.JPG", "psnr": p, "ssim": 0.8} for i, p in enumerate(psnrs)]
    m = {"seed": seed, "train_images": train or [f"T{i}.JPG" for i in range(n)], "test_images": [v["image"] for v in views],
         "per_view": views, "psnr_test": sum(psnrs) / len(psnrs), "psnr_test_median": sorted(psnrs)[len(psnrs) // 2],
         "ssim_test": 0.8}
    (d / "metrics.json").write_text(json.dumps(m))


def test_summary_mean_sd_and_unstable_views(tmp_path):
    make_run(tmp_path, "expC", 75, 0, [20, 9.4, 22])
    make_run(tmp_path, "expS1", 75, 1, [20, 19.0, 22])
    make_run(tmp_path, "expS2", 75, 2, [20, 18.6, 22])
    # zatiaľ iba jeden seed: smerodajná odchýlka = 0, aj tak sa uvedie / only one seed so far: sd = 0, still reported
    make_run(tmp_path, "expC", 50, 0, [19, 19, 19])
    runs = find_runs(str(tmp_path / "input"), {0: "expC", 1: "expS1", 2: "expS2"})
    rows, per_view = summarize(runs)
    assert [r["n_train"] for r in rows] == [75, 50]
    r75 = rows[0]
    assert r75["seeds"] == "0 1 2"
    assert r75["views_below_15db_mean"] == pytest.approx(1 / 3, abs=1e-3)
    assert r75["views_below_15db_max"] == 1
    assert r75["psnr_mean_sd"] > 1  # pokles pri seede 0 rozhýbe priemer / the seed-0 dip makes the mean vary
    assert rows[1]["psnr_mean_sd"] == 0
    v = next(v for v in per_view if v["n_train"] == 75 and v["image"] == "P1.JPG")
    assert v["psnr_range"] == pytest.approx(9.6) and v["below_15db_in"] == 1
    md = write(rows, per_view, str(tmp_path / "out"))
    assert "N = 75, P1.JPG: 9.4–19.0 dB" in md
    assert (tmp_path / "out" / "seeds_summary.csv").read_text().startswith("n_train,seeds,")


def test_rejects_runs_with_different_training_images(tmp_path):
    make_run(tmp_path, "expC", 75, 0, [20, 20])
    make_run(tmp_path, "expS1", 75, 1, [20, 20], train=["other.JPG"] * 75)
    with pytest.raises(AssertionError, match="trénovacie"):
        summarize(find_runs(str(tmp_path / "input"), {0: "expC", 1: "expS1"}))


def test_rejects_wrong_seed_label(tmp_path):
    make_run(tmp_path, "expC", 75, 0, [20])
    make_run(tmp_path, "expS1", 75, 0, [20])  # premenná so seedom sa neprejavila / seed env var did not take effect
    with pytest.raises(AssertionError, match="seed"):
        summarize(find_runs(str(tmp_path / "input"), {0: "expC", 1: "expS1"}))
