"""SK: Ktoré snímky z videa trénovať, keď ich má byť málo? Porovnanie spôsobov výberu bez tréningu, z póz a bodov COLMAP.

    python choose_frames.py <výstup.json> <názov>=<sparse>[:<splits.json>] ...

Vyberá sa len z trénovacích snímok; testovacie sa nepoužijú ani pri výbere, ani pri hodnotení. Hodnotia sa nevybrané
trénovacie snímky: uhol k najbližšej vybranej kamere a podiel bodov, ktoré vidia aspoň dve vybrané snímky.

EN: Which video frames to train on when there should be few? Ways of choosing compared without training, from COLMAP.

Only training frames are chosen from; test frames are used neither for choosing nor for rating. The training frames left
out are rated: the angle to the nearest chosen camera and the share of points seen by at least two chosen frames.
"""
import json
import sys
from pathlib import Path

import numpy as np

COUNTS = (50, 100)


def load(sparse, splits=None):
    import pycolmap
    model = pycolmap.Reconstruction(sparse)
    images = {im.name: im for im in model.images.values()}
    names = sorted(images)
    # SK: bez splits platí pravidlo izby: každá 8. snímka je testovacia / EN: without splits the room rule: every 8th is a test frame
    pool = json.loads(Path(splits).read_text())["train"]["all"] if splits else [n for k, n in enumerate(names) if k % 8]
    ids = {p: k for k, p in enumerate(model.points3D)}
    xyz = np.array([p.xyz for p in model.points3D.values()])
    seen, centres = np.zeros((len(pool), len(ids)), bool), []
    for row, name in enumerate(pool):
        im = images[name]
        pose = (im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world).matrix()
        centres.append(-pose[:, :3].T @ pose[:, 3])
        seen[row, [ids[p.point3D_id] for p in im.points2D if p.has_point3D()]] = True
    return pool, np.array(centres), xyz, seen


def angle_matrix(centres, xyz, seen, shared=30):
    """SK: [i, j] = medián uhla bodov snímky i medzi kamerami i a j; 180 = málo spoločných bodov.
    EN: [i, j] = median angle at the points of frame i between cameras i and j; 180 = few shared points."""
    common = seen.astype(np.float32) @ seen.T.astype(np.float32)
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    out = np.full(common.shape, 180.0)
    for i in range(len(centres)):
        points = xyz[seen[i]]
        own = unit(centres[i] - points)
        for j in np.flatnonzero(common[i] >= shared):
            out[i, j] = np.median(np.degrees(np.arccos(np.clip((own * unit(centres[j] - points)).sum(1), -1, 1))))
    np.fill_diagonal(out, 0)
    return out, common / np.maximum(1, np.diag(common))[:, None]


def even(total, count):
    return np.unique(np.round(np.linspace(0, total - 1, count)).astype(int))


def by_overlap(overlap, count):
    """SK: Nová snímka, keď prekrytie s poslednou klesne pod prah; prah sa hľadá tak, aby vyšiel počet.
    EN: A new frame when the overlap with the last one falls below the threshold; the threshold is searched to fit the count."""
    def walk(threshold):
        chosen = [0]
        for k in range(1, len(overlap)):
            if overlap[chosen[-1], k] < threshold:
                chosen.append(k)
        return chosen
    best = min((walk(t) for t in np.linspace(0.01, 0.99, 197)), key=lambda c: abs(len(c) - count))
    best = list(best)
    while len(best) > count:  # SK: presný počet / EN: the exact count
        inner = [overlap[best[k - 1], best[k + 1]] for k in range(1, len(best) - 1)]
        best.pop(1 + int(np.argmax(inner)))
    while len(best) < count:
        gaps = [(overlap[a, b] if b - a > 1 else 9, a, b) for a, b in zip(best, best[1:])]
        _, a, b = min(gaps)
        best = sorted([*best, (a + b) // 2])
    return np.array(best)


def by_points(seen, count, need=3):
    """SK: Hladne: čo najviac bodov videných aspoň 3 snímkami. EN: Greedy: as many points as possible seen by 3 frames."""
    times, chosen = np.zeros(seen.shape[1], int), []
    for _ in range(count):
        gain = (seen & (times < need)).sum(1).astype(float)
        gain[chosen] = -1
        chosen.append(int(gain.argmax()))
        times += seen[chosen[-1]]
    return np.array(sorted(chosen))


def by_angle(angles, count):
    """SK: Hladne: najmenší priemerný uhol k najbližšej vybranej kamere. EN: Greedy: smallest mean angle to the nearest chosen one."""
    nearest, chosen = np.full(len(angles), 180.0), []
    for _ in range(count):
        cost = np.minimum(nearest[:, None], angles).mean(0)
        cost[chosen] = np.inf
        chosen.append(int(cost.argmin()))
        nearest = np.minimum(nearest, angles[:, chosen[-1]])
    return np.array(sorted(chosen))


def by_both(angles, seen, count, raters, tries=3000):
    """SK: Zámeny zlepšujú naraz uhol aj podiel bodov videných dvoma snímkami, oba merané na raters a delené rovnomerným výberom.
    EN: Swaps improve the angle and the share of points seen by two frames together, both measured on raters, relative to the even choice."""
    views = seen[raters].astype(np.float32)
    size = views.sum(1)

    def cost(chosen):
        twice = (seen[chosen].sum(0) >= 2).astype(np.float32)
        return np.minimum(angles[np.ix_(raters, chosen)].min(1), 60).mean(), 1 - (views @ twice / size).mean()
    base = cost(even(len(seen), count))
    total = lambda c: sum(a / b for a, b in zip(cost(c), base))
    rng, chosen = np.random.default_rng(0), even(len(seen), count).tolist()
    best = total(chosen)
    for _ in range(tries):
        new = int(rng.integers(len(seen)))
        if new in chosen:
            continue
        trial = list(chosen)
        trial[int(rng.integers(count))] = new
        value = total(trial)
        if value < best:
            chosen, best = trial, value
    return np.array(sorted(chosen))


def groups(total, count, seed, blocks=10):
    rng, edges, size = np.random.default_rng(seed), np.linspace(0, total, blocks + 1).round().astype(int), count // blocks
    return np.concatenate([np.arange(a, a + size) for a in (rng.integers(lo, max(lo + 1, hi - size + 1)) for lo, hi in zip(edges, edges[1:]))])


def rate(chosen, angles, seen, raters=None):
    rest = np.setdiff1d(np.arange(len(seen)) if raters is None else raters, chosen)
    nearest = angles[np.ix_(rest, chosen)].min(1)
    times = seen[chosen].sum(0)
    share = np.array([(times[seen[k]] >= 2).mean() for k in rest])
    return [float(np.median(nearest)), float(np.quantile(nearest, .9)), float(nearest.max()), float(share.mean()), float(np.quantile(share, .1))]


def compare(name, pool, centres, xyz, seen):
    angles, overlap = angle_matrix(centres, xyz, seen)
    total, sets = len(pool), {}
    print("SCENE|" + json.dumps([name, total, len(xyz)]), flush=True)
    # SK: výber „both“ vidí pri hľadaní len párne snímky, nepárne ho hodnotia nezávisle
    # EN: the "both" choice sees only the even-numbered frames while searching, the odd ones rate it independently
    half, other = np.arange(0, total, 2), np.arange(1, total, 2)
    for count in COUNTS:
        both_half = by_both(angles, seen, count, half)
        for way, chosen in (("even", even(total, count)), ("angle", by_angle(angles, count)), ("both_half", both_half)):
            print("HELD|" + json.dumps([name, count, way, *np.round(rate(chosen, angles, seen, other), 3).tolist()]), flush=True)
        ways = {"even": [even(total, count)], "overlap": [by_overlap(overlap, count)], "points": [by_points(seen, count)],
                "angle": [by_angle(angles, count)], "both": [by_both(angles, seen, count, np.arange(total))],
                "random": [np.sort(np.random.default_rng(s).choice(total, count, False)) for s in range(20)],
                "groups": [groups(total, count, s) for s in range(20)]}
        for way, lists in ways.items():
            assert all(len(set(c.tolist())) == count for c in lists), (way, count)
            values = np.mean([rate(c, angles, seen) for c in lists], 0).round(3).tolist()
            print("RATE|" + json.dumps([name, count, way, *values]), flush=True)
            if len(lists) == 1:
                sets[f"{way}{count}"] = [pool[k] for k in lists[0]]
                print("SET|" + json.dumps([name, count, way, lists[0].tolist()]), flush=True)
    return sets


if __name__ == "__main__":
    result = {}
    for item in sys.argv[2:]:
        name, _, paths = item.partition("=")
        result[name] = compare(name, *load(*paths.split(":")))
    Path(sys.argv[1]).write_text(json.dumps(result))
