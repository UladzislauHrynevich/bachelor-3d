"""SK: Séria N: vlastná scéna s testom zo samostatných videí.

    python own_scene.py prepare <priečinok s videami>   <výstup>              CPU: kontrola videí, snímky, COLMAP, splits
    python own_scene.py tilt <výstup prepare>                                 CPU: naklonené časti modelu, dráha kamier
    python own_scene.py train <výstup prepare> <priečinok gpu> <seed>         Kaggle "GPU T4 x2": 8 behov

Trénuje sa zo snímok hlavného (najdlhšieho) videa: jedna za sekundu, najmenej 200 a najviac 300, ako odporúča systém.
Hlavný test je spolu 30 snímok ostatných videí (t_*.jpg), ktoré išli inou cestou; druhý test je každá 8. snímka hlavného videa (m_*.jpg). Obe skupiny sú mimo trénovania.

EN: Series N: an own scene with a test from separate videos.

prepare runs on a CPU: it checks the videos, takes the frames and runs COLMAP. train needs the Kaggle "GPU T4 x2": 8 runs.
The training frames come from the main (longest) video: one per second, at least 200 and at most 300, as the system
recommends. The main test is 30 frames in total from the other videos (t_*.jpg), filmed along another path; the second test is every 8th frame of the main video (m_*.jpg). Neither is trained on.
"""
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

MIN_FRAMES, MAX_FRAMES, TEST_FRAMES = 200, 300, 30
GROW = '{"grow_grad2d": 0.0004}'
MCMC = '{"cap_max": 1500000}'


def probe(video):
    """SK: Vlastnosti videa podľa ffprobe. EN: Properties of the video from ffprobe."""
    data = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams",
                                               "-show_format", str(video)], text=True))
    stream = next(s for s in data["streams"] if s["codec_type"] == "video")
    keys = ("codec_name", "width", "height", "avg_frame_rate", "nb_frames", "duration", "pix_fmt", "color_transfer")
    rotation = next((d["rotation"] for d in stream.get("side_data_list", []) if "rotation" in d), 0)
    return {k: stream.get(k) for k in keys} | {"rotation": rotation, "bytes": int(data["format"]["size"])}


def extract(video, target, prefix, count=None, first=0):
    """SK: Snímky v rovnakých odstupoch; ku každej ostrosť (rozptyl Laplaciánu pri 480 px) a jas.

    EN: Evenly spaced frames, each with its sharpness (variance of the Laplacian at 480 px) and brightness."""
    import cv2
    capture = cv2.VideoCapture(str(video))
    fps, total = capture.get(cv2.CAP_PROP_FPS), 0
    while capture.grab():
        total += 1
    count = min(total, count or min(MAX_FRAMES, max(MIN_FRAMES, round(total / fps))))
    wanted = {int((i + 0.5) * total / count): first + i for i in range(count)}
    capture, rows = cv2.VideoCapture(str(video)), []
    for index in range(total):
        if not capture.grab():
            break
        if index in wanted:
            image = capture.retrieve()[1]
            name = f"{prefix}_{wanted[index]:04d}.jpg"
            cv2.imwrite(str(target / name), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, None, fx=480 / max(gray.shape), fy=480 / max(gray.shape), interpolation=cv2.INTER_AREA)
            rows.append({"name": name, "video": Path(video).name, "time_s": round(index / fps, 2), "size": [image.shape[1], image.shape[0]],
                         "sharpness": round(float(cv2.Laplacian(small, cv2.CV_64F).var()), 1),
                         "brightness": round(float(gray.mean()), 1)})
    assert len(rows) == count, f"{video}: {len(rows)} of {count} frames"
    return rows


def contact_sheet(folder, rows, path, columns=10, width=180):
    from PIL import Image
    chosen = rows[::max(1, len(rows) // 40)][:40]
    tiles = [Image.open(folder / r["name"]) for r in chosen]
    height = round(width * tiles[0].height / tiles[0].width)
    sheet = Image.new("RGB", (columns * width, -(-len(tiles) // columns) * height))
    for i, tile in enumerate(tiles):
        sheet.paste(tile.resize((width, height)), (i % columns * width, i // columns * height))
    sheet.save(path, quality=85)


def even(names, count):
    """SK: Rovnaký výber ako train_count v train_3dgs.py. EN: The same choice as train_count in train_3dgs.py."""
    return [names[i] for i in np.unique(np.round(np.linspace(0, len(names) - 1, count)).astype(int))]


def make_splits(registered):
    main, test = sorted(n for n in registered if n[0] == "m"), sorted(n for n in registered if n[0] == "t")
    along = main[::8]
    train = [n for n in main if n not in set(along)]
    return {"test": test + along, "test_path": test, "test_along": along,
            "train": {"all": train} | {str(n): even(train, n) for n in (150, 100, 50) if n < len(train)}}


def test_counts(durations, total=TEST_FRAMES):
    """SK: Počet testovacích snímok na video podľa dĺžky, spolu total. EN: Test frames per video by length, total in all."""
    edges = np.round(np.cumsum([0, *durations]) / sum(durations) * total).astype(int)
    return [int(n) for n in np.diff(edges)]


def support(model):
    """SK: Podiel bodov testovacej snímky, ktoré vidia aspoň dve snímky hlavného videa; nízky = miesto tam chýba.

    EN: Share of the points of a test frame seen by at least two frames of the main video; low = that place is missing."""
    main = {i for i, image in model.images.items() if image.name[0] == "m"}
    seen = {i: len({e.image_id for e in p.track.elements} & main) >= 2 for i, p in model.points3D.items()}
    out = {}
    for image in model.images.values():
        if image.name[0] == "t":
            points = [seen[p.point3D_id] for p in image.points2D if p.has_point3D()]
            out[image.name] = [len(points), round(sum(points) / max(1, len(points)), 3)]
    return dict(sorted(out.items()))


def prepare(main_video, *test_videos, out):
    import pycolmap
    out = Path(out)
    images = out / "images"
    images.mkdir(parents=True)
    report = {"videos": {"main": probe(main_video)} | {f"test{i}": probe(v) for i, v in enumerate(test_videos, 1)}}
    print(json.dumps(report["videos"]), flush=True)
    rows = {"main": extract(main_video, images, "m"), "test": []}
    for video, count in zip(test_videos, test_counts([float(probe(v)["duration"]) for v in test_videos])):
        rows["test"] += extract(video, images, "t", count, len(rows["test"]))
    report["frames"] = rows
    for key, part in rows.items():
        sharp, light = (np.array([r[k] for r in part]) for k in ("sharpness", "brightness"))
        report[f"{key}_summary"] = {
            "count": len(part), "size": part[0]["size"], "sharpness_min_median": [float(sharp.min()), float(np.median(sharp))],
            "blurred": int((sharp < np.median(sharp) / 4).sum()), "brightness_min_max": [float(light.min()), float(light.max())],
            "largest_brightness_jump": float(np.abs(np.diff(light)).max())}
        print(key, json.dumps(report[f"{key}_summary"]), flush=True)
        contact_sheet(images, part, out / f"{key}.jpg")
    colmap = out / "colmap"
    with open(out / "colmap.log", "w") as log:
        code = subprocess.run([sys.executable, str(Path(__file__).with_name("colmap_reference.py")), str(images), str(colmap)],
                              stdout=log, stderr=subprocess.STDOUT).returncode
    if code:
        sys.exit((out / "colmap.log").read_text()[-3000:])
    run = json.loads((colmap / "colmap_run.json").read_text())
    best = max(run["models"], key=lambda m: m["registered_images"])
    model = pycolmap.Reconstruction(str(colmap / "sparse" / str(best["model"])))
    registered = {image.name for image in model.images.values()}
    shutil.copytree(colmap / "sparse" / str(best["model"]), out / "sparse")
    shutil.rmtree(colmap)  # databáza má stovky MB / the database has hundreds of MB
    splits = make_splits(registered)
    (out / "splits.json").write_text(json.dumps(splits, indent=1))
    counts = {k: sum(r["name"] in registered for r in v) for k, v in rows.items()}
    report["colmap"] = {"time_s": run["time_s"], "models": [m["registered_images"] for m in run["models"]], "registered": counts,
                        "missing": sorted({r["name"] for v in rows.values() for r in v} - registered),
                        "points3D": best["points3D"], "error_px": best["mean_reprojection_error_px"],
                        "train": {k: len(v) for k, v in splits["train"].items()}, "test_along": len(splits["test_along"])}
    report["test_support"] = support(model)  # [body / points, podiel / share]
    # SK: podmienky z plánu, zapísané pred natáčaním / EN: conditions of the plan, written before the filming
    report["conditions_met"] = counts["main"] >= 0.9 * len(rows["main"]) and counts["test"] >= 20
    (out / "priprava.json").write_text(json.dumps(report, indent=1))
    print("PREPARE|" + json.dumps({"colmap": report["colmap"], "conditions_met": report["conditions_met"],
                                  "test_support": report["test_support"]}), flush=True)


def tilt(out, segments=8):
    """SK: Miestna zvislica v častiach videa oproti celej scéne; veľký rozdiel = časť modelu je naklonená.

    EN: Local vertical in parts of the video against the whole scene; a large difference = a part of the model is tilted."""
    import pycolmap
    from room_level import cam_matrix, find_up, point_normals, unit
    from room_poses import angle
    out = Path(out)
    model = pycolmap.Reconstruction(str(out / "sparse"))
    ids = list(model.points3D)
    index, xyz = {k: i for i, k in enumerate(ids)}, np.array([model.points3D[k].xyz for k in ids])
    normals, weights = point_normals(xyz, np.array([model.points3D[k].track.length() for k in ids]))
    images = {im.name: im for im in model.images.values()}
    main = sorted(n for n in images if n[0] == "m")
    poses = {n: cam_matrix(im) for n, im in images.items()}
    up, score = find_up(normals, weights, unit(np.median([-p[1, :3] for p in poses.values()], 0)), 30)
    parts, local = [list(p) for p in np.array_split(main, segments)], {}
    for part in parts:
        seen = {}
        for name in part:
            for p in images[name].points2D:
                if p.has_point3D():
                    seen[p.point3D_id] = seen.get(p.point3D_id, 0) + 1
        chosen = np.array([index[i] for i, n in seen.items() if n >= 3], int)
        label = f"{part[0][2:6]}-{part[-1][2:6]}"
        if len(chosen) < 300:
            print("TILT", label, "few points", len(chosen), flush=True)
            continue
        ups = [find_up(normals[chosen], weights[chosen], up, 30, seed=z)[0] for z in range(3)]
        local[label] = unit(np.mean(ups, 0))
        print("TILT", label, "points", len(chosen), "vs scene", angle(local[label], up),
              "spread", max(angle(local[label], u) for u in ups), flush=True)
    keys = list(local)
    pairs = {f"{a}/{b}": angle(local[a], local[b]) for i, a in enumerate(keys) for b in keys[i + 1:]}
    worst = max(pairs, key=pairs.get)
    print("TILT|" + json.dumps({"score": round(score, 3), "max_pair": [worst, pairs[worst]], "median_pair": float(np.median(list(pairs.values())))}))
    # SK: dráha kamier zhora a zboku / EN: the camera path from above and from the side
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    side = unit(np.cross(up, [1, 0, 0] if abs(up[0]) < 0.9 else [0, 1, 0]))
    axes = np.stack([side, np.cross(up, side), up])
    near = xyz[np.linalg.norm(xyz - np.median(xyz, 0), axis=1) < np.quantile(np.linalg.norm(xyz - np.median(xyz, 0), axis=1), .95)] @ axes.T
    figure, plots = plt.subplots(1, 2, figsize=(14, 7))
    for plot, (i, j) in zip(plots, ((0, 1), (0, 2))):
        plot.scatter(near[:, i], near[:, j], s=.3, c="0.6")
        for group, color in (("m", "tab:blue"), ("t", "tab:red")):
            centres = np.array([-p[:, :3].T @ p[:, 3] for n, p in sorted(poses.items()) if n[0] == group]) @ axes.T
            plot.plot(centres[:, i], centres[:, j], ".-" if group == "m" else "x", color=color, label=group)
        plot.set_aspect("equal")
        plot.legend()
    figure.savefig(Path.cwd() / "draha.png", dpi=90)


def train(data, gpu_dir, seed, out="/kaggle/working", steps=30000):
    import os
    sys.path.insert(0, gpu_dir)
    from run_room import row
    data, out, lock, failed = Path(data), Path(out), threading.Lock(), []
    splits = json.loads((data / "splits.json").read_text())
    downscale = max(1, int(max(json.loads((data / "priprava.json").read_text())["main_summary"]["size"]) / 1000 + 0.5))
    (out / "logs").mkdir(parents=True, exist_ok=True)
    keys = [k for k in ("all", "50", "150", "100") if k in splits["train"]]
    jobs = [(f"expN_{c}_n{k}_s{seed}", c, k) for k in keys for c in ("grow4", "mcmc")]
    script = os.environ.get("TRAIN", f"{gpu_dir}/train_3dgs.py")

    def one(gpu, name, candidate, key, count):
        mcmc = candidate == "mcmc"
        env = {k: v for k, v in os.environ.items() if k not in ("EVAL_SET", "OPACITY_REG", "SCALE_REG", "DENSIFY")}
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), SEED=str(seed), OPACITY_RESET="1", MAX_JOBS="4", TEST_FROM_SPLITS="1",
                   SPLITS_FILE=str(data / "splits.json"), SPLIT_KEY=key, STRATEGY=MCMC if mcmc else GROW,
                   UNDISTORT_DIR=f"/kaggle/temp/undistorted_{gpu}")
        if mcmc:
            env["DENSIFY"] = "mcmc"
        with open(out / "logs" / f"{name}.log", "w") as log:
            code = subprocess.run([sys.executable, script, str(data / "sparse"), str(data / "images"), str(out / name),
                                   str(count), str(downscale), "1"], env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        print(name, "exit", code, flush=True)
        if code:
            print((out / "logs" / f"{name}.log").read_text()[-2000:], flush=True)
            return code
        m = json.loads((out / name / "metrics.json").read_text())
        assert m["num_train"] == len(splits["train"][key]) and m["num_test"] == len(splits["test"]), name
        assert m["densify"] == ("mcmc" if mcmc else "default") and m["undistorted"], name
        if name != "warmup":
            print(row(name, seed, env["STRATEGY"], m) + f"\nSSIM|{name}|" + ",".join(str(v["ssim"]) for v in m["per_view"])
                  + f"\nNAMES|{name}|" + ",".join(v["image"] for v in m["per_view"]), flush=True)
        return 0

    def worker(gpu):
        while True:
            with lock:
                if not jobs:
                    return
                name, candidate, key = jobs.pop(0)
            try:
                if one(gpu, name, candidate, key, steps):
                    failed.append(name)
            except Exception as error:
                failed.append(name)
                print("ERROR", name, repr(error), flush=True)

    start = time.time()
    if one(0, "warmup", "grow4", "50", 100):
        sys.exit("warmup")
    threads = [threading.Thread(target=worker, args=(g,)) for g in (0, 1)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    print("ALL DONE", round((time.time() - start) / 3600, 2), "h, failed:", failed, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        # SK: priečinok s videami: najdlhšie je hlavné / EN: a folder with the videos: the longest one is the main one
        found = [p for p in Path(sys.argv[2]).rglob("*") if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}]
        assert len(found) >= 2, found
        main_file = max(found, key=lambda p: float(probe(p)["duration"]))
        tests = sorted(p for p in found if p != main_file)
        print("MAIN", main_file.name, "TEST", *[p.name for p in tests], flush=True)
        prepare(main_file, *tests, out=sys.argv[3])
    elif sys.argv[1] == "tilt":
        tilt(sys.argv[2])
    else:
        sys.exit(train(sys.argv[2], sys.argv[3], int(sys.argv[4])))
