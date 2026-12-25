"""SK: Zvislý smer scény a vyrovnanie modelu (vlastná izba, séria X a Y).

COLMAP volí osi sveta ľubovoľne, preto je scéna naklonená. Zvislica sa hľadá z normál plôch: podlaha a stoly sú
na ňu kolmé, steny s ňou rovnobežné. Vyrovnaný .ply slúži len na prezeranie, metriky sa počítajú pred otočením.
Prepis kódu z notebookov expx-room-fixed-poses a room-recolmap-masked (Kaggle, 23.12.2026).

    python gpu/room_level.py sparse/0 point_cloud.ply level_model.ply [transform.json]

EN: Vertical direction of the scene and levelling of the model (own room, series X and Y).

COLMAP picks the world axes arbitrarily, so the scene is tilted. The vertical is found from surface normals: the
floor and tables are perpendicular to it, walls are parallel. The levelled .ply is for viewing only, metrics are
computed before the rotation. Rewritten from the notebooks expx-room-fixed-poses and room-recolmap-masked (Kaggle, 23
Dec 2026).
"""
import json
import sys
from pathlib import Path

import numpy as np


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def between(a, b):
    """SK: Najmenšie otočenie, ktoré prevedie smer a na smer b.

    EN: The smallest rotation that turns direction a into direction b.
    """
    a, b = unit(a), unit(b)
    v = np.cross(a, b)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + a @ b)


def cone(u, deg, n, rng):
    """n náhodných smerov do deg stupňov od u. / n random directions within deg degrees of u."""
    t = np.radians(deg) * np.sqrt(rng.random(n))
    p = rng.random(n) * 2 * np.pi
    v = np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], 1)
    return v @ between(np.array([0, 0, 1.]), u).T if u[2] > -.999 else -v


def find_up(N, w, u0, deg=25, seed=0, tol=4):
    """SK: Smer blízko u0, s ktorým sú normály N (váhy w) rovnobežné (podlaha, stoly) alebo naň kolmé (steny).

    EN: Direction near u0 to which the normals N (weights w) are parallel (floor, tables) or perpendicular (walls).
    """
    rng = np.random.default_rng(seed)
    if len(N) > 40000:
        i = rng.choice(len(N), 40000, p=w / w.sum())
        N, w = N[i], np.ones(40000)

    def score(U, t):
        d, s = np.abs(N @ U.T), np.sin(np.radians(t))
        horiz = (w[:, None] * np.exp(-(1 - np.minimum(d, 1) ** 2) / (2 * s * s))).sum(0)
        wall = (w[:, None] * np.exp(-d * d / (2 * s * s))).sum(0)
        return (horiz + .5 * wall) / w.sum()

    u = unit(np.asarray(u0, float))
    for r, t in ((deg, 2 * tol), (8, tol), (3, tol / 2), (1, tol / 2)):
        U = np.vstack([u[None], cone(u, r, 700, rng)])
        s = np.concatenate([score(U[k:k + 100], t) for k in range(0, len(U), 100)])
        u = U[s.argmax()]
    return u, float(s.max())


def sh_basis(d):
    """SK: Reálne sférické harmonické stupňa 1 až 3 v poradí a so znamienkami 3DGS.

    EN: Real spherical harmonics of degree 1 to 3 in the order and with the signs of 3DGS.
    """
    x, y, z = d.T
    xx, yy, zz = x * x, y * y, z * z
    return np.stack([
        -.4886025119029199 * y, .4886025119029199 * z, -.4886025119029199 * x,
        1.0925484305920792 * x * y, -1.0925484305920792 * y * z, .31539156525252005 * (2 * zz - xx - yy),
        -1.0925484305920792 * x * z, .5462742152960396 * (xx - yy),
        -.5900435899266435 * y * (3 * xx - yy), 2.890611442640554 * x * y * z,
        -.4570457994644658 * y * (4 * zz - xx - yy), .3731763325901154 * z * (2 * zz - 3 * xx - 3 * yy),
        -.4570457994644658 * x * (4 * zz - xx - yy), 1.445305721320277 * z * (xx - yy),
        -.5900435899266435 * x * (xx - 3 * yy)], 1)


def rotate(A, R):
    """SK: Otočí na mieste maticu .ply so 62 stĺpcami (formát INRIA): polohy, SH koeficienty a kvaternióny.

    EN: Rotates a 62-column .ply matrix in place (INRIA format): positions, SH coefficients and quaternions.
    """
    A[:, :3] = A[:, :3] @ R.T
    d = unit(np.random.default_rng(0).normal(size=(400, 3)))
    D = np.linalg.pinv(sh_basis(d @ R.T)) @ sh_basis(d)
    n = len(A)
    A[:, 9:54] = (A[:, 9:54].reshape(n, 3, 15) @ D.T.astype(np.float32)).reshape(n, 45)
    w = np.sqrt(max(0, 1 + np.trace(R))) / 2
    q = np.array([w, (R[2, 1] - R[1, 2]) / 4 / w, (R[0, 2] - R[2, 0]) / 4 / w, (R[1, 0] - R[0, 1]) / 4 / w])
    a = A[:, 58:62].copy()
    A[:, 58] = q[0] * a[:, 0] - a[:, 1:] @ q[1:]
    A[:, 59:62] = q[0] * a[:, 1:] + a[:, :1] * q[1:] + np.cross(q[1:], a[:, 1:])


def point_normals(xyz, track_len):
    """SK: Normály riedkych bodov z 14 najbližších susedov a váhy: rovinné okolie, stopa aspoň 3, nie osamelé body.

    EN: Normals of the sparse points from the 14 nearest neighbours and weights: flat surroundings, track of at least 3,
    no isolated points.
    """
    from scipy.spatial import cKDTree

    d, nn = cKDTree(xyz).query(xyz, k=14)
    Q = xyz[nn] - xyz[nn].mean(1, keepdims=True)
    ev, V = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
    flat = np.clip(1 - ev[:, 0] / np.maximum(ev[:, 1], 1e-12) * 3, 0, 1)
    return V[:, :, 0], flat * (track_len >= 3) * (d[:, -1] < np.quantile(d[:, -1], .9))


def cam_matrix(image):
    # vlastnosť alebo metóda podľa verzie pycolmap / property or method depending on the pycolmap version
    M = image.cam_from_world
    return (M() if callable(M) else M).matrix()


def scene_up(sparse_dir):
    """SK: Zvislica celej scény; východiskom je mediánový smer „hore“ kamier.

    EN: Vertical of the whole scene; it starts from the median "up" direction of the cameras.
    """
    import pycolmap

    rec = pycolmap.Reconstruction(str(sparse_dir))
    pts = [p for p in rec.points3D.values() if p.track.length() >= 3]
    N, w = point_normals(np.array([p.xyz for p in pts]), np.full(len(pts), 3))
    ups = [-cam_matrix(im)[1, :3] for im in rec.images.values() if im.has_pose]
    return find_up(N, w, unit(np.median(ups, 0)), 30)


def level_ply(src, dst, R):
    raw = Path(src).read_bytes()
    h = raw.index(b"end_header\n") + 11
    A = np.frombuffer(raw, np.float32, offset=h).reshape(-1, 62).copy()
    rotate(A, R)
    Path(dst).write_bytes(raw[:h] + A.tobytes())


def viewer_pose(cam_from_world, R):
    """SK: Póza viewera (x, y, z, yaw, pitch) pre kameru COLMAP 3×4 v scéne otočenej o R; náklon do strany sa vynechá.

    EN: Viewer pose (x, y, z, yaw, pitch) of a 3×4 COLMAP camera in the scene rotated by R; the roll is left out.
    """
    flip = np.array([1, -1, -1])  # súbor → svet viewera, ako v render_server.py / file → viewer world, as in render_server.py
    rot, t = cam_from_world[:, :3], cam_from_world[:, 3]
    x, y, z = flip * (R @ (-rot.T @ t))
    fx, fy, fz = flip * (R @ rot[2])
    return [float(v) for v in (x, y, z, np.degrees(np.arctan2(-fx, -fz)), np.degrees(np.arcsin(np.clip(fy, -1, 1))))]


def start_pose(sparse_dir, R):
    """SK: Začiatočný pohľad viewera: skutočná kamera, ktorá vidí najviac bodov; prednosť majú takmer vodorovné pohľady.

    EN: First view of the viewer: the real camera that sees the most points; nearly horizontal views come first.
    """
    import pycolmap

    rec = pycolmap.Reconstruction(str(sparse_dir))
    views = []
    for image in rec.images.values():
        if image.has_pose:
            points = image.num_points3D
            pose = viewer_pose(cam_matrix(image), R)
            views.append((abs(pose[4]) <= 30, points() if callable(points) else points, pose))
    return [round(v, 4) for v in max(views)[2]]


if __name__ == "__main__":
    up, score = scene_up(sys.argv[1])
    print("UP", up.round(4), "score", round(score, 3))
    R = between(up, np.array([0, -1., 0]))
    level_ply(sys.argv[2], sys.argv[3], R)
    if len(sys.argv) > 4:  # x_vyrovnané = R @ x_colmap / x_levelled = R @ x_colmap
        Path(sys.argv[4]).write_text(json.dumps({"levelled": True, "rotation": R.tolist(), "score": round(score, 3),
                                                 "start_pose": start_pose(sys.argv[1], R)}))
