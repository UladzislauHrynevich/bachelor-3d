"""SK: Pokrytie testovacích pohľadov trénovacími snímkami, len z póz a bodov COLMAP (bez tréningu 3DGS).

Pre každý testovací pohľad:
  angle_deg    uhol k najbližšej trénovacej kamere: medián cez body scény viditeľné v pohľade,
               minimum cez trénovacie snímky, ktoré s ním zdieľajú aspoň 30 bodov
  seen_by_2    podiel bodov pohľadu, ktoré vidia aspoň 2 trénovacie snímky

Použitie: python gpu/coverage.py <priečinok s images.txt a points3D.txt> <splits.json> <out.csv>

EN: Coverage of the test views by the training images, only from COLMAP poses and points (no 3DGS training).

For each test view:
  angle_deg    angle to the nearest training camera: median over the scene points visible in the view,
               minimum over the training images that share at least 30 points with it
  seen_by_2    share of the points of the view seen by at least 2 training images

Usage: python gpu/coverage.py <folder with images.txt and points3D.txt> <splits.json> <out.csv>
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

MIN_SHARED = 30


def load(model):
    points = {}
    for line in (model / "points3D.txt").open():
        if not line.startswith("#"):
            f = line.split(None, 4)
            points[int(f[0])] = np.array(f[1:4], float)
    lines = [l for l in (model / "images.txt").open() if not l.startswith("#")]
    images = {}
    for head, obs in zip(lines[::2], lines[1::2]):
        h = head.split()
        w, x, y, z = np.array(h[1:5], float) / np.linalg.norm(np.array(h[1:5], float))
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        images[h[9]] = (-R.T @ np.array(h[5:8], float), {i for i in map(int, obs.split()[2::3]) if i in points})
    return images, points


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def view_coverage(images, points, view, train):
    center, ids = images[view]
    order = sorted(ids)
    X = np.array([points[i] for i in order])
    to_view = unit(center - X)
    angles = [np.median(np.degrees(np.arccos(np.clip((to_view * unit(images[t][0] - X)).sum(1), -1, 1))))
              for t in train if len(images[t][1] & ids) >= MIN_SHARED]
    seen = np.array([sum(i in images[t][1] for t in train) for i in order])
    return (min(angles) if angles else float("nan")), float((seen >= 2).mean())


def main(model, splits_file, out):
    images, points = load(Path(model))
    splits = json.loads(Path(splits_file).read_text())
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "n_train", "view", "angle_deg", "seen_by_2"])
        for key, train in splits["train"].items():
            rows = [view_coverage(images, points, v, train) for v in splits["test"]]
            for view, (angle, seen) in zip(splits["test"], rows):
                writer.writerow([key, len(train), Path(view).stem, round(angle, 2), round(seen, 3)])
            a = np.array(rows)
            print(f"{key:14s} N={len(train):3d}  angle mean {np.nanmean(a[:, 0]):.1f} max {np.nanmax(a[:, 0]):.1f} deg"
                  f"  seen by >=2: {a[:, 1].mean():.0%}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
