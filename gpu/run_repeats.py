"""SK: Doplnené opakovania, Kaggle "GPU T4 x2", dva behy naraz.

    python run_repeats.py B|room|FG [train_3dgs.py] [splits.json]

B:    South Building, vnorené podmnožiny série B (101, 79, 57, 35 snímok) s resetom nepriehľadnosti, seed 0, 1, 2.
      Nastavenia ako v sérii E, líšia sa iba podmnožiny.
room: tretí seed (2) sérií X a Y: 228, 150, 100, 50 snímok, prah grow_grad2d 0,0002 (predvolený) a 0,0004.
FG:   South Building, 50 snímok. G: rovnomerný výber, 30 000 krokov, zahusťovanie iba do kroku 7 500, seed 0, 1, 2 (oddelí
      zahusťovanie od počtu krokov). F: každý z troch náhodných výberov s dvoma ďalšími seedmi (oddelí výber od seedu).
Vstupy sa hľadajú v /kaggle/input. LIMIT_H (hodiny): nový beh sa nezačne, ak by relácia mohla trvať dlhšie.

EN: Added repeats, Kaggle "GPU T4 x2", two runs at a time.

B:    South Building, nested subsets of series B (101, 79, 57, 35 images) with the opacity reset, seeds 0, 1, 2.
      Settings as in series E, only the subsets differ.
room: third seed (2) of series X and Y: 228, 150, 100, 50 images, threshold grow_grad2d 0.0002 (default) and 0.0004.
FG:   South Building, 50 images. G: uniform choice, 30,000 steps, densification only up to step 7,500, seeds 0, 1, 2
      (separates densification from the number of steps). F: each of the three random subsets with two more seeds
      (separates the subset from the seed).
The inputs are looked up in /kaggle/input. LIMIT_H (hours): a new run does not start if the session could exceed it.
"""
import glob
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

GROW = '{"grow_grad2d": 0.0004}'
STOP = '{"refine_stop_iter": 7500}'
HERE = Path(__file__).parent


# SK: meno, seed, počet snímok, kľúč v splits.json, STRATEGY; izba po dvojiciach prahov, aby pri skoršom konci
#     zostali úplné porovnania
# EN: name, seed, number of images, key in splits.json, STRATEGY; the room in pairs of thresholds, so that an early end
#     leaves complete comparisons
JOBS = {
    "B": [(f"expBR_n{n}_s{s}", s, n, key, "") for s in (0, 1, 2) for key, n in (("0.9", 101), ("0.7", 79), ("0.5", 57), ("0.3", 35))],
    "room": [(f"expY_{k}_n{'all' if n == 228 else n}_s2", 2, n, None, st)
             for n in (228, 100, 150, 50) for k, st in (("base", ""), ("grow4", GROW))],
    "FG": [(f"expG_stop7500_s{s}_n50", s, 50, "rovnomerne50", STOP) for s in (0, 1, 2)]
          + [(f"expF_nahodne{subset}_s{(subset + i) % 3}_n50", (subset + i) % 3, 50, f"nahodne50_s{subset}", "")
             for i in (1, 2) for subset in (0, 1, 2)],
}
# SK: snímky, zmenšenie, počet testovacích pohľadov, najdlhší beh v hodinách
# EN: images, downscale, number of test views, the longest run in hours
SCENES = {
    "B": ("colmap_reference_20261203-1427/sparse/0", "P1180141.JPG", "4", 16, 0.7),
    "room": ("rec/mask/sparse_default/0", "vid_35ff98e6_f*.jpg", "2", 33, 1.4),
}
SCENES["FG"] = (*SCENES["B"][:4], 0.9)
SPLITS = {"FG": "south-building-expF.json"}


def say(*parts, sep=" "):
    # SK: jeden zápis, aby sa riadky dvoch vlákien nemiešali / EN: one write, so that lines of two threads do not mix
    sys.stdout.write(sep.join(map(str, parts)) + "\n")
    sys.stdout.flush()


def find(pattern):
    found = sorted(glob.glob(f"{os.environ.get('IN', '/kaggle/input')}/**/{pattern}", recursive=True))
    assert found, f"missing input: {pattern} (Add Input)"
    say(pattern, "->", found[0], f"({len(found)})")
    return found[0]


def main(kind, script=HERE / "train_3dgs.py", splits=None):
    splits = splits or HERE / "splits" / SPLITS.get(kind, "south-building.json")
    out = Path(os.environ.get("W", "/kaggle/working"))
    model, photo, downscale, tests, run_h = SCENES[kind]
    sparse, images = find(model), os.path.dirname(find(photo))
    limit, start = float(os.environ.get("LIMIT_H", "7")), time.time()
    jobs, lock, failed = list(JOBS[kind]), threading.Lock(), []
    (out / "logs").mkdir(parents=True, exist_ok=True)

    def train(gpu, name, seed, n, key, strategy, steps=30000):
        env = {k: v for k, v in os.environ.items()
               if k not in ("SPLITS_FILE", "SPLIT_KEY", "STRATEGY", "DENSIFY", "EVAL_SET", "OPACITY_REG", "SCALE_REG")}
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), SEED=str(seed), OPACITY_RESET="1", MAX_JOBS="4",
                   UNDISTORT_DIR=f"{os.environ.get('TMP_DIR', '/kaggle/temp')}/undistorted")
        if strategy:
            env["STRATEGY"] = strategy
        if key:
            env.update(SPLITS_FILE=str(splits), SPLIT_KEY=key)
        with open(out / "logs" / f"{name}.log", "w") as log:
            code = subprocess.run([sys.executable, str(script), sparse, images, str(out / name), str(steps), downscale, "1",
                                   "0" if key or n == 228 else str(n)], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        say(name, "exit", code)
        if code:
            return code
        m = json.loads((out / name / "metrics.json").read_text())
        stop = json.loads(strategy or "{}").get("refine_stop_iter", 15000)
        resets = [r for r in (3000, 6000, 9000, 12000) if r < min(stop, steps)]
        wrong = [what for what, ok in {
            "undistorted": m["undistorted"], "num_train": m["num_train"] == n, "num_test": m["num_test"] == tests,
            "strategy": m["strategy"] == strategy, "seed": m["seed"] == seed, "reset": m["opacity_reset_steps"] == resets,
            "split_key": m["split_key"] == key, "steps": m["steps"] == steps}.items() if not ok]
        if wrong:
            say("WRONG SETTING", name, wrong)
            return 1
        if name != "warmup":
            say("ROW", name, seed, n, strategy, m["psnr_test"], m["ssim_test"], m["psnr_train"], m["final_gaussians"],
                m["peak_vram_mb"], m["time_train_s"], m["undistorted"], m["opacity_reset_steps"],
                ",".join(str(v["psnr"]) for v in m["per_view"]), sep="|")
            say("SSIM", name, ",".join(str(v["ssim"]) for v in m["per_view"]), sep="|")
        return 0

    def worker(gpu):
        while True:
            with lock:
                if not jobs:
                    return
                if (time.time() - start) / 3600 + run_h > limit:
                    say("LIMIT, not started:", [j[0] for j in jobs])
                    failed.extend(j[0] for j in jobs)
                    jobs.clear()
                    return
                job = jobs.pop(0)
            if train(gpu, *job):
                failed.append(job[0])

    # SK: krátky beh skompiluje CUDA jadrá a narovná snímky raz pre obe karty
    # EN: a short run compiles the CUDA kernels and undistorts the images once for both cards
    if train(0, "warmup", *jobs[0][1:], steps=100):
        sys.exit((out / "logs" / "warmup.log").read_text()[-3000:])
    say("warmup", round((time.time() - start) / 60, 1), "min, runs:", len(jobs))
    threads = [threading.Thread(target=worker, args=(g,)) for g in (0, 1)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    say("=== done ===", round((time.time() - start) / 3600, 2), "h, failed:", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
