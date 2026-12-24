"""SK: Pózy kamier vlastnej izby s maskou obrazoviek a bez nej (COLMAP) a kontrola náklonu stola.

Prepis notebooku room-recolmap-masked (Kaggle, T4 x2, 23.12.2026, 4288 s; bočné náhľady vynechané).
FEATURES=aliked zopakuje postup s príznakmi ALIKED a LightGlue (viď colmap_reference.py), aby sa zaregistrovalo viac
snímok stien a stropu; výstup daj do iného priečinka.
Varianty: mask / nomask × default / strict. Série X a Y používajú mask/sparse_default/0.

    pip install pycolmap-cuda12==4.2.1 scipy
    python gpu/room_poses.py snimky masky vystup [stara_rekonstrukcia/sparse/0]

EN: Camera poses of the own room with and without a mask over the screens (COLMAP), and a check of the table tilt.

Rewritten from the notebook room-recolmap-masked (Kaggle, T4 x2, 23 Dec 2026, 4288 s; side previews left out).
FEATURES=aliked repeats the procedure with ALIKED features and LightGlue (see colmap_reference.py) to register more
images of walls and the ceiling; use a different output folder. Variants: mask / nomask × default / strict. Series X
and Y use mask/sparse_default/0.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from colmap_reference import feature_options
from room_level import cam_matrix, find_up, point_normals, unit

# SK: Čísla snímok videa b0c8b72a, na ktorých je daný nábytok
# EN: Frame numbers of the video b0c8b72a that show the given furniture
GROUPS = {
    "desk": [(6650, 6900), (4250, 4450)],
    "bed+shelf A": [(2950, 3150), (3900, 4200), (6400, 6600), (7750, 8300)],
    "bed+shelf B": [(0, 480), (1240, 1300), (2350, 2620), (4600, 4760), (7120, 7330)],
    "floor+wardrobe": [(560, 760), (2650, 2760), (6220, 6350), (3440, 3700)],
}


def step(mode, images, out, mask):
    """Jeden proces COLMAP: „match“ = príznaky a párovanie, „default“ / „strict“ = rekonštrukcia."""
    import pycolmap

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    db = out / "database.db"
    if mode == "match":
        extraction, matching = feature_options(os.environ.get("FEATURES") or "sift")
        reader = pycolmap.ImageReaderOptions()
        if mask != "-":
            reader.mask_path = mask
        pycolmap.extract_features(db, images, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
                                  extraction_options=extraction)
        pycolmap.match_exhaustive(db, matching_options=matching)
        return
    o = mapping_options(mode)
    sparse = out / f"sparse_{mode}"
    shutil.rmtree(sparse, ignore_errors=True)
    sparse.mkdir()
    # SK: dva varianty bežia naraz, každý má vlastnú kópiu databázy
    # EN: two variants run at once, each has its own copy of the database
    copy = out / f"{mode}.db"
    shutil.copy(db, copy)
    models = pycolmap.incremental_mapping(copy, images, sparse, o)
    copy.unlink()
    print("MAPPED", out.name, mode, [(k, m.num_reg_images(), m.num_points3D(), round(m.compute_mean_reprojection_error(), 3))
                                     for k, m in models.items()], flush=True)


def mapping_options(mode):
    import pycolmap

    o = pycolmap.IncrementalPipelineOptions()
    o.random_seed = 0
    o.num_threads = 2
    if mode == "strict":
        o.min_num_matches = 45
        o.structure_less_registration_fallback = False
        o.mapper.abs_pose_min_num_inliers = 45
        o.mapper.abs_pose_min_inlier_ratio = .35
    return o


def angle(a, b):
    return round(float(np.degrees(np.arccos(np.clip(a @ b, -1, 1)))), 1)


def load(path):
    """SK: Rekonštrukcia a pre každé číslo snímky otočenie kamery a body, ktoré vidí.

    EN: The reconstruction and, for each frame number, the camera rotation and the points it sees.
    """
    import pycolmap

    rec, cams = pycolmap.Reconstruction(str(path)), {}
    for im in rec.images.values():
        if im.has_pose:
            cams[int(im.name.split("_f")[1][:6])] = (cam_matrix(im)[:, :3], [q.point3D_id for q in im.points2D if q.has_point3D()])
    return rec, cams


def measure(tag, path):
    """SK: Vypíše miestnu zvislicu pri každej skupine nábytku a uhly medzi skupinami.

    EN: Prints the local vertical at each group of furniture and the angles between the groups.
    """
    rec, cams = load(path)
    frames = np.array(sorted(cams))
    ids = list(rec.points3D)
    index = {k: n for n, k in enumerate(ids)}
    X = np.array([rec.points3D[k].xyz for k in ids])
    print(f"== {tag}: cameras {len(frames)}, points {len(X)}, error {rec.compute_mean_reprojection_error():.3f}")
    N, w = point_normals(X, np.array([rec.points3D[k].track.length() for k in ids]))
    up, _ = find_up(N, w, unit(np.median([-cams[f][0][1] for f in frames], 0)), 30)
    local = {}
    for g, ranges in GROUPS.items():
        seen = {}
        for a, b in ranges:
            for f in frames[(frames >= a) & (frames <= b)]:
                for t in cams[f][1]:
                    seen[t] = seen.get(t, 0) + 1
        I = np.array([index[t] for t, v in seen.items() if v >= 3], int)
        if len(I) < 300:
            print("  ", g, "too few points", len(I))
            continue
        e = np.linalg.norm(X[I] - np.median(X[I], 0), axis=1)
        I = I[e < np.quantile(e, .85)]
        us = [find_up(N[I], w[I], up, 30, seed=z)[0] for z in range(3)]
        local[g] = unit(np.mean(us, 0))
        print(f"   {g:15s} pts {len(I):6d} vertical vs global {angle(local[g], up):5.1f} deg, spread {max(angle(local[g], a) for a in us)}")
    k = list(local)
    print("   BETWEEN", ", ".join(f"{a}/{b} {angle(local[a], local[b])}" for i, a in enumerate(k) for b in k[i + 1:]), flush=True)
    return cams


def group_rotation(A, B, ref, g):
    """SK: O koľko stupňov je skupina g v B otočená oproti A po zarovnaní oboch podľa skupiny ref.

    EN: By how many degrees group g is rotated in B against A after both are aligned by the group ref.
    """
    def rel(ranges):
        fs = [f for a, b in ranges for f in A if a <= f <= b and f in B]
        u, _, v = np.linalg.svd(sum(B[f][0].T @ A[f][0] for f in fs))
        return u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v

    a, b = rel(GROUPS[ref]), rel(GROUPS[g])
    return round(float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))), 1)


def run(jobs, images, out):
    """Dva kroky naraz, každý na jednej karte. / Two steps at once, each on its own card."""
    procs = [subprocess.Popen([sys.executable, __file__, "--step", mode, str(images), str(out / name), str(mask)],
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g % 2)}) for g, (mode, name, mask) in enumerate(jobs)]
    codes = [p.wait() for p in procs]
    assert not any(codes), (jobs, codes)


def main(images, masks, out, old=None):
    out = Path(out)
    assert len(list(Path(images).iterdir())) == len(list(Path(masks).iterdir())), "každá snímka musí mať masku"
    run([("match", "mask", masks), ("match", "nomask", "-")], images, out)
    run([("default", "mask", "-"), ("strict", "mask", "-")], images, out)
    run([("strict", "nomask", "-"), ("default", "nomask", "-")], images, out)
    base = measure("OLD", old) if old else None
    for p in sorted(out.glob("*/sparse_*/*")):
        cams = measure("-".join(p.parts[-3:]), p)
        for g in GROUPS if base else ():
            if g != "bed+shelf A":
                print("   turned vs OLD (aligned on bed+shelf A):", g, group_rotation(base, cams, "bed+shelf A", g))


if __name__ == "__main__":
    if sys.argv[1] == "--step":
        step(*sys.argv[2:6])
    else:
        main(*sys.argv[1:])
