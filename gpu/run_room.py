"""SK: Série V, W, X, Y: vlastná izba (video b0c8b72a, 300 snímok), Kaggle "GPU T4 x2", dva behy naraz.

Prepis notebookov expv-own-room-frames-and-grow, expw-room-grow-fewer-frames, expx-room-fixed-poses. Zoznam a poradie
behov série Y sú z logu notebooku expy-room-fixed-poses-fewer-frames (kód bežiaceho notebooku sa nedal prečítať).

    pip install gsplat==1.5.3 pycolmap==4.2.1
    python gpu/run_room.py Y <sparse/0> <snimky> <vystup>

V, W: pôvodné pózy s nakloneným stolom (colmap/sparse/0), výsledky sa nepoužívajú ako konečné.
X, Y: opravené pózy (gpu/room_poses.py, mask/sparse_default/0).
T: ladenie nastavení na validačných pohľadoch (EVAL_SET=val), testovacie pohľady sa nevyhodnocujú.
U:<kandidát>, napr. U:mcmc: víťaz série T na testovacích pohľadoch pri všetkých N, porovnáva sa so sériami X a Y.
S:<kandidát>: ten istý víťaz na South Building pri N = všetky a 50, porovnáva sa so sériou E (DOWNSCALE=4).
Všetko: 30 000 krokov, zmenšenie 2 (premenná DOWNSCALE), reset nepriehľadnosti zapnutý, test každá 8. registrovaná snímka. Podmnožiny
N vyberá train_3dgs.py rovnomerne (np.linspace), 0 = všetky trénovacie snímky. LIMIT_H (hodiny, nepovinné):
nový beh sa nezačne, ak by po ~1,4 h prekročil limit.

EN: Series V, W, X, Y: own room (video b0c8b72a, 300 images), Kaggle "GPU T4 x2", two runs at a time.

Rewritten from the notebooks expv-own-room-frames-and-grow, expw-room-grow-fewer-frames and expx-room-fixed-poses.
The list and order of the series Y runs come from the log of the notebook expy-room-fixed-poses-fewer-frames (the
code of the running notebook could not be read).

V, W: original poses with a tilted table (colmap/sparse/0), the results are not used as final.

X, Y: corrected poses (gpu/room_poses.py, mask/sparse_default/0).

T: tuning of the settings on validation views (EVAL_SET=val), test views are not evaluated.

U:<candidate>, e.g. U:mcmc: the winner of series T on the test views for every N, compared with series X and Y.

S:<candidate>: the same winner on South Building for N = all and 50, compared with series E (DOWNSCALE=4).

All of them: 30,000 steps, downscale 2 (variable DOWNSCALE), opacity reset on, every 8th registered image is a test
view. train_3dgs.py picks the subsets of N evenly (np.linspace), 0 = all training images. LIMIT_H (hours, optional):
a new run does not start if it would exceed the limit after ~1.4 h.
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

GROW = '{"grow_grad2d": 0.0004}'
TRAIN = Path(__file__).with_name("train_3dgs.py")
RUN_H = 1.4  # najdlhší beh trval 77 min / the longest run took 77 min

# názov, seed, N, STRATEGY / name, seed, N, STRATEGY
SERIES = {
    "V": [("expV_n150_s0", 0, 150, ""), ("expV_n50_s0", 0, 50, ""), ("expV_n100_s0", 0, 100, ""),
          ("expV_grow4_all_s0", 0, 0, GROW), ("expV_n150_s1", 1, 150, ""), ("expV_all_s1", 1, 0, ""),
          ("expV_n50_s1", 1, 50, ""), ("expV_n100_s1", 1, 100, ""), ("expV_grow4_all_s1", 1, 0, GROW)],
    "W": [(f"expW_grow4_n{n}_s{s}", s, n, GROW) for s in (0, 1) for n in (150, 100, 50)],
    "X": [("expX_grow4_all_s0", 0, 0, GROW), ("expX_all_s0", 0, 0, "")],
    "Y": [(f"expY_{k}_n{n}_s0", 0, n, st) for n in (150, 100, 50) for k, st in (("base", ""), ("grow4", GROW))]
         + [("expY_base_nall_s1", 1, 0, ""), ("expY_grow4_nall_s1", 1, 0, GROW)]
         + [(f"expY_{k}_n{n}_s1", 1, n, st) for k, st in (("base", ""), ("grow4", GROW)) for n in (150, 100, 50)],
}


# SK: Kandidáti série T. Limit MCMC je veľkosť modelu grow4 na všetkých snímkach (1,54 mil.), aby sa porovnávala metóda,
# nie počet gaussiánov. Prah 0.0008 odporúča gsplat pre absgrad.
# EN: Candidates of series T. The MCMC limit is the size of the grow4 model on all images (1.54 million), so that the
# method is compared, not the number of gaussians. The threshold 0.0008 is recommended by gsplat for absgrad.
CANDIDATES = {
    "grow4": (GROW, {}),
    "grow4reg": (GROW, {"OPACITY_REG": "0.01", "SCALE_REG": "0.01"}),
    "absgrad": ('{"absgrad": true, "grow_grad2d": 0.0008}', {}),
    "mcmc": ('{"cap_max": 1500000}', {"DENSIFY": "mcmc"}),
}
SERIES["T"] = [(f"expT_{c}_n{n or 'all'}_s0", 0, n, st, {**env, "EVAL_SET": "val"})
               for n in (0, 50) for c, (st, env) in CANDIDATES.items()]


def jobs_of(series):
    kind, _, candidate = series.partition(":")
    if kind not in ("U", "S"):
        return list(SERIES[series])
    strategy, env = CANDIDATES[candidate]
    counts, seeds = ((0, 50, 150, 100), (0, 1)) if kind == "U" else ((0, 50), (0, 1, 2))
    return [(f"exp{kind}_{candidate}_n{n or 'all'}_s{s}", s, n, strategy, env) for s in seeds for n in counts]


def row(name, seed, strategy, m):
    """SK: Riadok ROW| v logu, z ktorého sa robí vyhodnotenie.

    EN: The ROW| line of the log that the evaluation is made from.
    """
    measured = m.get("eval_set", "test")
    extra = [m["fog_share"], m["hole_share"], m["depth_error"], measured] if "fog_share" in m else []
    return "ROW|" + "|".join(map(str, [
        name, seed, m["num_train"], strategy, m[f"psnr_{measured}"], m[f"ssim_{measured}"], m["psnr_train"], m["final_gaussians"],
        m["peak_vram_mb"], m["time_train_s"], m["undistorted"], m["opacity_reset_steps"],
        ",".join(str(v["psnr"]) for v in m["per_view"]), *extra]))


def train(sparse, images, out, gpu, name, seed, n, strategy="", extra=None, steps=30000):
    env = {**os.environ, "OPACITY_RESET": "1", "MAX_JOBS": "4", "CUDA_VISIBLE_DEVICES": str(gpu), "SEED": str(seed)}
    for k in ("SPLITS_FILE", "SPLIT_KEY", "STRATEGY", "DENSIFY", "EVAL_SET", "OPACITY_REG", "SCALE_REG"):
        env.pop(k, None)
    env.update(extra or {})
    env.setdefault("UNDISTORT_DIR", str(out / "undistorted"))
    if strategy:
        env["STRATEGY"] = strategy
    with open(out / "logs" / f"{name}.log", "w") as log:
        code = subprocess.run([sys.executable, str(TRAIN), str(sparse), str(images), str(out / name), str(steps),
                               env.get("DOWNSCALE") or "2", "1", str(n)],
                              env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    print(name, "exit", code, flush=True)
    if code == 0 and name != "warmup":
        print(row(name, seed, strategy, json.loads((out / name / "metrics.json").read_text())), flush=True)
    return code


def main(series, sparse, images, out):
    start, out = time.time(), Path(out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    limit = float(os.environ.get("LIMIT_H") or "inf")
    # SK: krátky beh skompiluje CUDA jadrá a narovná snímky raz pre obe karty
    # EN: a short run compiles the CUDA kernels and undistorts the images once for both cards
    if train(sparse, images, out, 0, "warmup", 0, 50, steps=100):
        sys.exit((out / "logs" / "warmup.log").read_text()[-3000:])
    jobs, lock, failed = jobs_of(series), threading.Lock(), []
    print("JOBS", len(jobs), [j[0] for j in jobs], flush=True)

    def worker(gpu):
        while True:
            with lock:
                if not jobs:
                    return
                if (time.time() - start) / 3600 + RUN_H > limit:
                    print("LIMIT, not started:", [j[0] for j in jobs], flush=True)
                    jobs.clear()
                    return
                job = jobs.pop(0)
            if train(sparse, images, out, gpu, *job):
                failed.append(job[0])

    threads = [threading.Thread(target=worker, args=(g,)) for g in (0, 1)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    # SK: modely na prezeranie: os „hore“ podľa zvislice scény
    # EN: models for viewing: the "up" axis follows the vertical of the scene
    if series[0] in "XYU":
        import numpy as np

        from room_level import between, level_ply, scene_up

        up, score = scene_up(sparse)
        print("UP", up.round(4), "score", round(score, 3), flush=True)
        for name, *_ in jobs_of(series):
            if (ply := out / name / "point_cloud.ply").exists():
                level_ply(ply, out / f"level_{name}.ply", between(up, np.array([0, -1., 0])))
    if failed:
        sys.exit(f"FAILED: {failed}")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5])
