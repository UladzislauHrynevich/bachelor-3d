"""SK: 50 vybraných snímok (spôsob „both“ z choose_frames.py) proti 50 rovnomerným: 5 behov, Kaggle "GPU T4 x2".

    python train_chosen.py <vyber_malo.json> <vstup Kaggle> <výstup> <repo pre izbu> <repo pre kuchyňu>

Nastavenia sú rovnaké ako v behoch, s ktorými sa porovnáva: izba séria Y (kód f8285ef), kuchyňa séria N (540f019).
Prah 0,0004, 30 000 krokov, reset zapnutý, rovnaké testovacie pohľady.

EN: 50 chosen frames (the "both" way of choose_frames.py) against 50 even ones: 5 runs, Kaggle "GPU T4 x2".

The settings are those of the runs compared with: room series Y (code f8285ef), kitchen series N (540f019).
Threshold 0.0004, 30,000 steps, reset on, the same test views.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

GROW = '{"grow_grad2d": 0.0004}'
# SK: dlhšie behy izby idú prvé / EN: the longer room runs go first
JOBS = [("room", 0), ("room", 1), ("room", 2), ("kitchen", 0), ("kitchen", 1)]


def prepare(sets, source, temp, out, repos):
    """SK: Cesty a nastavenia oboch scén. EN: Paths and settings of both scenes."""
    import pycolmap
    chosen = json.loads(Path(sets).read_text())
    found = list(source.rglob("rec/mask/sparse_default/0"))
    assert len(found) == 1, found
    images = temp / "room_images"
    images.mkdir(parents=True, exist_ok=True)
    for p in source.rglob("vid_*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and "renders" not in p.parts and not (images / p.name).exists():
            shutil.copy(p, images / p.name)
    assert len(list(images.iterdir())) == 300
    names = sorted(i.name for i in pycolmap.Reconstruction(str(found[0])).images.values())
    assert len(names) == 261
    kitchen = next(source.rglob("priprava.json")).parent
    original = json.loads((kitchen / "splits.json").read_text())
    size = max(json.loads((kitchen / "priprava.json").read_text())["main_summary"]["size"])
    scenes = {"room": dict(sparse=found[0], images=images, downscale=2, repo=repos[0], extra={}, test=names[::8],
                           pool=[n for k, n in enumerate(names) if k % 8]),
              "kitchen": dict(sparse=kitchen / "sparse", images=kitchen / "images", downscale=max(1, int(size / 1000 + 0.5)),
                              repo=repos[1], extra={"TEST_FROM_SPLITS": "1"}, test=original["test"], pool=original["train"]["all"])}
    for name, scene in scenes.items():
        train = chosen[name]["both50"]
        assert len(set(train)) == 50 and set(train) <= set(scene["pool"]) and not set(train) & set(scene["test"]), name
        scene["splits"] = out / f"splits_{name}.json"
        scene["splits"].write_text(json.dumps({"test": scene["test"], "train": {"both50": train}}))
        print("SCENE", name, "test", len(scene["test"]), "downscale", scene["downscale"], flush=True)
    return scenes


def run(scene, key, gpu, seed, out, steps=30000):
    name = f"expP_{key}_both_n50_s{seed}" if steps == 30000 else f"warmup_{key}"
    env = {k: v for k, v in os.environ.items() if k not in ("EVAL_SET", "OPACITY_REG", "SCALE_REG", "DENSIFY", "TEST_FROM_SPLITS")}
    env.update(CUDA_VISIBLE_DEVICES=str(gpu), SEED=str(seed), OPACITY_RESET="1", MAX_JOBS="4", SPLITS_FILE=str(scene["splits"]),
               SPLIT_KEY="both50", STRATEGY=GROW, UNDISTORT_DIR=str(out.parent / "temp" / f"undistorted_{key}"), **scene["extra"])
    command = [sys.executable, str(Path(scene["repo"]) / "gpu/train_3dgs.py"), str(scene["sparse"]), str(scene["images"]), str(out / name),
               str(steps), str(scene["downscale"]), "1"]
    with open(out / "logs" / f"{name}.log", "w") as log:
        code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    print(name, "exit", code, flush=True)
    if code:
        print((out / "logs" / f"{name}.log").read_text()[-2000:], flush=True)
        return code
    m = json.loads((out / name / "metrics.json").read_text())
    assert m["num_train"] == 50 and m["num_test"] == len(scene["test"]) and m["undistorted"], name
    if steps == 30000:
        sys.path.insert(0, str(Path(__file__).parent))
        from run_room import row
        print(row(name, seed, GROW, m) + f"\nSSIM|{name}|" + ",".join(str(v["ssim"]) for v in m["per_view"])
              + f"\nNAMES|{name}|" + ",".join(v["image"] for v in m["per_view"]), flush=True)
    return 0


def main(sets, source, out, *repos):
    out, start = Path(out), time.time()
    (out / "logs").mkdir(parents=True, exist_ok=True)
    scenes = prepare(sets, Path(source), out.parent / "temp", out, repos)
    for key, scene in scenes.items():  # SK: kompilácia a narovnanie snímok raz / EN: compile and undistort once
        if run(scene, key, 0, 0, out, steps=100):
            sys.exit("warmup")
    jobs, lock, failed = list(JOBS), threading.Lock(), []

    def worker(gpu):
        while True:
            with lock:
                if not jobs:
                    return
                key, seed = jobs.pop(0)
            try:
                if run(scenes[key], key, gpu, seed, out):
                    failed.append((key, seed))
            except Exception as error:
                failed.append((key, seed))
                print("ERROR", key, seed, repr(error), flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in (0, 1)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    print("ALL DONE", round((time.time() - start) / 3600, 2), "h, failed:", failed, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:6]))
