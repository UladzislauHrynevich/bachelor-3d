"""SK: Skúška automatického výberu snímok z videa podľa prekrytia. Nie je súčasťou systému.

    python adaptive_frames.py <video> <výstup> [<priečinok prepare z own_scene.py>]

Body poslednej vybranej snímky sa sledujú optickým tokom. Prekrytie = podiel bodov, ktoré sú v obraze ešte vidieť.
Keď klesne pod prah, vyberie sa najostrejšia snímka z tesne predchádzajúceho pásma. Rozmazané snímky sa preskakujú.
Počet snímok vyplynie z videa. Ak sú k dispozícii pózy COLMAP, zmerajú sa nimi skutočné kroky kamery.

EN: A trial of automatic frame selection from a video by overlap. Not a part of the system.

Points of the last chosen frame are followed by optical flow. Overlap = the share of the points still visible. When it
falls below the threshold, the sharpest frame of the band just before is chosen. Blurred frames are skipped. The number
of frames follows from the video. If COLMAP poses are given, they measure the real steps of the camera.
"""
import csv
import json
import multiprocessing
import sys
from pathlib import Path

import cv2
import numpy as np

THRESHOLDS = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4)
# SK: pásmo nad prahom, z ktorého sa vyberá; nikdy nie viac než tretina zvyšku po 1, inak by sa brali susedné snímky
# EN: band above the threshold to choose from; never over a third of the rest up to 1, else adjacent frames would be taken
BAND = 0.1
BLUR = 0.5     # SK: podiel miestneho mediánu ostrosti / EN: share of the local median sharpness
POINTS, SIDE = 800, 640
cv2.setNumThreads(1)
FLOW = dict(winSize=(21, 21), maxLevel=4)


def load(video):
    """SK: Všetky snímky zmenšené a sivé, ich ostrosť a fps. EN: All frames small and grey, their sharpness and fps."""
    capture, frames, sharp = cv2.VideoCapture(str(video)), [], []
    fps = capture.get(cv2.CAP_PROP_FPS)
    while True:
        ok, image = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        scale = SIDE / max(gray.shape)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frames.append(gray)
        sharp.append(cv2.Laplacian(gray, cv2.CV_64F).var())
    return frames, np.array(sharp), fps


def find_blurred(sharp, fps):
    """SK: Ostrosť sa porovnáva len s okolím +-1 s. EN: Sharpness is compared only with the surrounding +-1 s."""
    r = max(1, round(fps))
    return np.array([s < BLUR * np.median(sharp[max(0, i - r):i + r + 1]) for i, s in enumerate(sharp)])


class Tracker:
    """SK: Prekrytie snímky start s každou ďalšou. EN: Overlap of the frame start with each later one."""

    def __init__(self, frames, start):
        self.frames, self.at = frames, start
        found = cv2.goodFeaturesToTrack(frames[start], POINTS, 0.005, 10)
        self.points = np.empty((0, 1, 2), np.float32) if found is None else found
        self.origin, self.count = self.points.copy(), len(self.points)

    def step(self, index):
        """SK: (prekrytie, medián posunu v podiele uhlopriečky). EN: (overlap, median shift as a share of the diagonal)."""
        if len(self.points):
            a, b = self.frames[self.at], self.frames[index]
            new, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, self.points, None, **FLOW)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, new, None, **FLOW)
            h, w = b.shape
            x, y = new[:, 0, 0], new[:, 0, 1]
            keep = ((ok[:, 0] == 1) & (ok2[:, 0] == 1) & (np.linalg.norm(back - self.points, axis=2)[:, 0] < 1)
                    & (x >= 0) & (y >= 0) & (x < w) & (y < h))
            self.points, self.origin = new[keep], self.origin[keep]
        self.at = index
        shift = np.linalg.norm(self.points - self.origin, axis=2) if len(self.points) else np.array([np.nan])
        return len(self.points) / max(1, self.count), float(np.median(shift)) / np.hypot(*self.frames[index].shape)


def select(frames, sharp, blurred, threshold):
    """SK: Vybrané snímky a dôvod vynechania ostatných. EN: The chosen frames and why the others were left out."""
    usable = [int(i) for i in np.flatnonzero(~blurred)]
    chosen, reason = [], {}
    # SK: prvá snímka je najostrejšia z prvých desiatich / EN: the first frame is the sharpest of the first ten
    band_top = threshold + min(BAND, (1 - threshold) / 3)
    current = max(usable[:10], key=lambda i: sharp[i])
    while current is not None:
        chosen.append(current)
        tracker, band, following = Tracker(frames, current), [], None
        for index in usable[usable.index(current) + 1:]:
            overlap, _ = tracker.step(index)
            if overlap < threshold:
                # SK: ak pásmo preskočil jediný skok, berie sa táto snímka / EN: one jump over the band takes this frame
                following = max(band or [index], key=lambda i: sharp[i])
                break
            if overlap <= band_top:
                band.append(index)
                reason[index] = "less_sharp"
            else:
                reason[index] = "similar"
        current = following
    for i in np.flatnonzero(blurred):
        reason[int(i)] = "blurred"
    for i in chosen:
        reason[i] = "chosen"
    # SK: čo ostalo bez dôvodu, leží pred prvou snímkou / EN: what has no reason lies before the first frame
    return chosen, [reason.get(i, "before_first") for i in range(len(frames))]


def uniform(total, count):
    return sorted({int((i + 0.5) * total / count) for i in range(count)})


def neighbour_overlap(frames, blurred, chosen):
    """SK: Prekrytie a posun medzi susednými vybranými. EN: Overlap and shift between neighbouring chosen frames."""
    rows = []
    for a, b in zip(chosen, chosen[1:]):
        tracker, value = Tracker(frames, a), (1.0, 0.0)
        for index in range(a + 1, b + 1):
            if index == b or not blurred[index]:
                value = tracker.step(index)
        rows.append(value)
    return np.array(rows)


class Poses:
    """SK: Dráha kamery z COLMAP, medzi snímkami interpolovaná. EN: The COLMAP camera path, interpolated between frames."""

    def __init__(self, prepared):
        import pycolmap
        prepared = Path(prepared)
        report = json.loads((prepared / "priprava.json").read_text())
        times = {r["name"]: r["time_s"] for r in report["frames"]["main"]}
        model = pycolmap.Reconstruction(str(prepared / "sparse"))
        images = sorted((im for im in model.images.values() if im.name in times), key=lambda im: im.name)
        get = lambda im: (im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world).matrix()
        poses = [get(im) for im in images]
        self.time = np.array([times[im.name] for im in images])
        self.centre = np.array([-p[:, :3].T @ p[:, 3] for p in poses])
        self.look = np.array([p[2, :3] for p in poses])
        self.seen = [{p.point3D_id for p in im.points2D if p.has_point3D()} for im in images]
        depth = [np.median([p[2, :3] @ model.points3D[k].xyz + p[2, 3] for k in s]) for p, s in zip(poses, self.seen) if s]
        self.depth = float(np.median(depth))

    def steps(self, times):
        """SK: Posun (v mediánoch hĺbky) a otočenie (stupne). EN: Shift (in median depths) and turn (degrees)."""
        times = np.asarray(times)
        # SK: mimo zaregistrovaného úseku póza nie je známa / EN: outside the registered part the pose is unknown
        times = times[(times >= self.time[0]) & (times <= self.time[-1])]
        at = lambda v: np.stack([np.interp(times, self.time, c) for c in v.T], 1)
        centre, look = at(self.centre), at(self.look)
        look /= np.linalg.norm(look, axis=1, keepdims=True)
        return (np.linalg.norm(np.diff(centre, axis=0), axis=1) / self.depth,
                np.degrees(np.arccos(np.clip((look[1:] * look[:-1]).sum(1), -1, 1))))

    def check(self, frames, blurred, fps, lags=(1, 2, 4, 8)):
        """SK: Prekrytie z toku oproti podielu spoločných bodov COLMAP. EN: Flow overlap against shared COLMAP points."""
        rows = []
        for lag in lags:
            for a in range(0, len(self.time) - lag, 4):
                i, j = (min(len(frames) - 1, round(self.time[k] * fps)) for k in (a, a + lag))
                flow = neighbour_overlap(frames, blurred, [i, j])[0, 0]
                rows.append((lag, flow, len(self.seen[a] & self.seen[a + lag]) / max(1, len(self.seen[a]))))
        rows = np.array(rows)
        rank = lambda v: np.argsort(np.argsort(v))
        return {"pairs": len(rows), "spearman": round(float(np.corrcoef(rank(rows[:, 1]), rank(rows[:, 2]))[0, 1]), 3),
                "medians_lag_flow_colmap": [[int(l)] + np.median(rows[rows[:, 0] == l][:, 1:], 0).round(3).tolist()
                                            for l in lags]}


def describe(name, chosen, frames, blurred, fps, poses):
    pairs, gaps = neighbour_overlap(frames, blurred, chosen), np.diff(chosen) / fps
    row = {"name": name, "count": len(chosen), "blurred": int(blurred[chosen].sum()),
           "overlap_min": pairs[:, 0].min(), "overlap_p5": np.quantile(pairs[:, 0], .05),
           "overlap_median": np.median(pairs[:, 0]), "overlap_max": pairs[:, 0].max(),
           "pairs_above_095": int((pairs[:, 0] > .95).sum()), "pairs_below_03": int((pairs[:, 0] < .3).sum()),
           "gap_s_median": np.median(gaps), "gap_s_max": gaps.max(), "gap_s_min": gaps.min()}
    if poses:
        shift, turn = poses.steps(np.array(chosen) / fps)
        row |= {"shift_median": np.median(shift), "shift_max": shift.max(), "turn_median": np.median(turn),
                "turn_p95": np.quantile(turn, .95), "turn_max": turn.max()}
    return {k: round(float(v), 3) if isinstance(v, (float, np.floating)) else v for k, v in row.items()}


def one(job):
    frames, sharp, blurred, fps, poses = STATE
    kind, value = job
    if kind == "uniform":
        chosen = uniform(len(frames), value)
        return chosen, describe(f"uniform_{value}", chosen, frames, blurred, fps, poses)
    chosen, reason = select(frames, sharp, blurred, value)
    row = describe(f"overlap_{value}", chosen, frames, blurred, fps, poses)
    return chosen, row | {"left_out": {r: reason.count(r) for r in ("similar", "less_sharp", "blurred", "before_first")}}


def main(video, out, prepared=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frames, sharp, fps = load(video)
    blurred, total = find_blurred(sharp, fps), len(frames)
    poses = Poses(prepared) if prepared else None
    print("VIDEO|" + json.dumps({"frames": total, "fps": round(fps, 3), "seconds": round(total / fps, 1),
                                 "blurred": int(blurred.sum()), "size": frames[0].shape}), flush=True)
    if poses:
        print("CHECK|" + json.dumps(poses.check(frames, blurred, fps)), flush=True)
    # SK: fork: snímky zdieľajú všetky procesy bez kopírovania / EN: fork: all processes share the frames without copying
    global STATE
    STATE = frames, sharp, blurred, fps, poses
    jobs = [("overlap", t) for t in THRESHOLDS] + [("uniform", round(total / fps)), ("uniform", 200)]
    rows, picks = [], {}
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for chosen, row in pool.imap(one, jobs, chunksize=1):
            picks[row["name"]] = chosen
            rows.append(row)
        # SK: rovnako veľa snímok rovnomerne / EN: the same number of frames, evenly
        counts = {len(c) for k, c in picks.items() if k.startswith("overlap")}
        for chosen, row in pool.imap(one, [("uniform", n) for n in sorted(counts) if f"uniform_{n}" not in picks], chunksize=1):
            picks[row["name"]] = chosen
            rows.append(row)
    for row in rows:
        print("ROW|" + json.dumps(row), flush=True)
    print("BLURRED|" + json.dumps(np.flatnonzero(blurred).tolist()), flush=True)
    (out / "vyber.json").write_text(json.dumps({"fps": fps, "picks": picks, "rows": rows}))
    with open(out / "snimky.csv", "w", newline="") as f:
        csv.writer(f).writerows([("frame", "sharpness", "blurred"), *((i, round(s, 1), int(b)) for i, (s, b) in enumerate(zip(sharp, blurred)))])
    print("PICKS|" + json.dumps({k: v for k, v in picks.items() if k.startswith("overlap")}), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
