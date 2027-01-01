"""SK: Séria M: prenos záverov na novú scénu (Mip-NeRF 360, "counter", 240 fotografií interiéru), Kaggle "GPU T4 x2".

Jedna relácia = jeden seed, 13 behov: základ, prah 0,0004 a MCMC pri N = 210 (všetky), 150, 100, 50 rovnomerne a prah
0,0004 pri 50 snímkach v 10 skupinách po 5. Nastavenia ako v izbe (série Y, U, H), nič sa na novej scéne neladí.
Test je každá 8. snímka (30 pohľadov). Snímky images_4 (779x519) sú už narovnané autormi, preto undistort = 0.

EN: Series M: do the conclusions transfer to a new scene (Mip-NeRF 360, "counter", 240 indoor photos).

One session = one seed, 13 runs: base, threshold 0.0004 and MCMC for N = 210 (all), 150, 100, 50 evenly spaced images,
and the threshold 0.0004 for 50 images in 10 groups of 5. Settings as in the room (series Y, U, H), nothing is tuned on
the new scene. Every 8th image is a test view (30 views). The images_4 files (779x519) are already undistorted by the
authors, so undistort = 0.

    python gpu/run_new_scene.py <repo/gpu> <seed> [scene]
"""
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

URL = "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
GROW = '{"grow_grad2d": 0.0004}'
CANDIDATES = {"base": ("", {}), "grow4": (GROW, {}), "mcmc": ('{"cap_max": 1500000}', {"DENSIFY": "mcmc"})}
RUN_H = 1.2


class Remote(io.RawIOBase):
    """SK: Časti vzdialeného archívu, netreba stiahnuť celých 12 GB. EN: Parts of the remote archive, not all 12 GB."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD")).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(5):
            try:
                data = urllib.request.urlopen(request, timeout=120).read()
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(5 * 2 ** attempt)
        assert len(data) == end - self.pos + 1
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def download(scene, where):
    target = Path(where) / scene
    if not (target / "DONE").exists():
        shutil.rmtree(target, ignore_errors=True)
        with zipfile.ZipFile(io.BufferedReader(Remote(URL), 1 << 23)) as archive:
            archive.extractall(where, [n for n in archive.namelist() if n.startswith((f"{scene}/images_4/", f"{scene}/sparse/0/"))])
        (target / "DONE").write_text("ok")
    return target


def registered(sparse):
    """SK: Mená snímok z images.bin. EN: Image names from images.bin."""
    data = (sparse / "images.bin").read_bytes()
    count, at, names = struct.unpack_from("<Q", data)[0], 8, []
    for _ in range(count):
        at += 64
        end = data.index(b"\0", at)
        names.append(data[at:end].decode())
        at = end + 1
        at += 8 + 24 * struct.unpack_from("<Q", data, at)[0]
    assert at == len(data)
    return sorted(names)


def split(names):
    """SK: 10 skupín po 5 susedných trénovacích snímkach (pravidlo série F). EN: 10 groups of 5 neighbouring images."""
    train = [n for i, n in enumerate(names) if i % 8]
    groups = [train[round(g * len(train) / 10) + i] for g in range(10) for i in range(5)]
    assert len(set(groups)) == 50
    return {"test_every": 8, "num_images": len(names), "test": names[::8], "train": {"skupiny50": groups}}


def jobs_of(scene, seed):
    jobs = [(f"expM_{scene}_{c}_n{n or 'all'}_s{seed}", c, n, None) for n in (0, 50, 150, 100) for c in CANDIDATES]
    return jobs + [(f"expM_{scene}_skupiny_n50_s{seed}", "grow4", 50, "skupiny50")]


def main(gpu_dir, seed, scene="counter"):
    sys.path.insert(0, gpu_dir)
    from run_room import row
    start, limit = time.time(), float(os.environ.get("LIMIT_H", "11"))
    out, temp = Path(os.environ.get("W", "/kaggle/working")), Path(os.environ.get("TMP_DIR", "/kaggle/temp"))
    (out / "logs").mkdir(parents=True, exist_ok=True)
    data = download(scene, temp)
    names = registered(data / "sparse/0")
    assert names == sorted(p.name for p in (data / "images_4").iterdir()), "snímky nesedia s rekonštrukciou"
    splits = temp / f"splits_{scene}.json"
    splits.write_text(json.dumps(split(names), indent=1))
    tests, trains = len(names[::8]), len(names) - len(names[::8])
    print("DATA", scene, "images", len(names), "train", trains, "test", tests, flush=True)
    script = os.environ.get("TRAIN", f"{gpu_dir}/train_3dgs.py")
    jobs, lock, failed = jobs_of(scene, seed), threading.Lock(), []

    def train(gpu, name, candidate, n, key, steps=30000):
        strategy, extra = CANDIDATES[candidate]
        env = {k: v for k, v in os.environ.items()
               if k not in ("SPLITS_FILE", "SPLIT_KEY", "STRATEGY", "DENSIFY", "EVAL_SET", "OPACITY_REG", "SCALE_REG")}
        env.update(extra, CUDA_VISIBLE_DEVICES=str(gpu), SEED=str(seed), OPACITY_RESET="1", MAX_JOBS="4")
        if strategy:
            env["STRATEGY"] = strategy
        if key:
            env.update(SPLITS_FILE=str(splits), SPLIT_KEY=key)
        with open(out / "logs" / f"{name}.log", "w") as log:
            code = subprocess.run([sys.executable, script, str(data / "sparse/0"), str(data / "images_4"), str(out / name),
                                   str(steps), "4", "0", str(0 if key else n)], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        print(name, "exit", code, flush=True)
        if code:
            return code
        m = json.loads((out / name / "metrics.json").read_text())
        want = {"num_train": n or trains, "num_test": tests, "strategy": strategy, "seed": seed, "steps": steps, "split_key": key,
                "densify": extra.get("DENSIFY", "default"), "eval_set": "test",
                "opacity_reset_steps": [] if extra else [r for r in (3000, 6000, 9000, 12000) if r < steps]}
        wrong = {k: m[k] for k, v in want.items() if m[k] != v}
        if not m["camera_model"].endswith("PINHOLE"):
            wrong["camera_model"] = m["camera_model"]
        if wrong:
            print("WRONG SETTING", name, wrong, flush=True)
            return 1
        if name != "warmup":
            line = row(name, seed, strategy, m) + f"\nSSIM|{name}|" + ",".join(str(v["ssim"]) for v in m["per_view"]) + "\n"
            sys.stdout.write(line)
            sys.stdout.flush()
        return 0

    def worker(gpu):
        while True:
            with lock:
                if not jobs:
                    return
                if (time.time() - start) / 3600 + RUN_H > limit:
                    print("LIMIT, not started:", [j[0] for j in jobs], flush=True)
                    failed.extend(j[0] for j in jobs)
                    jobs.clear()
                    return
                job = jobs.pop(0)
            if train(gpu, *job):
                failed.append(job[0])

    # SK: krátky beh skompiluje CUDA jadrá raz pre obe karty / EN: a short run compiles the CUDA kernels once for both cards
    if train(0, "warmup", "base", 50, None, steps=100):
        sys.exit((out / "logs/warmup.log").read_text()[-3000:])
    print("JOBS", len(jobs), [j[0] for j in jobs], flush=True)
    threads = [threading.Thread(target=worker, args=(g,)) for g in (0, 1)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    print("=== done ===", round((time.time() - start) / 3600, 2), "h, failed:", failed, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2]), *sys.argv[3:4]))
