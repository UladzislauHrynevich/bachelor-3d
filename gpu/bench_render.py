"""SK: Séria L: rýchlosť serverového renderu 3DGS na GPU podľa veľkosti modelu a rozlíšenia.

    python bench_render.py modely.json vystup.csv [opakovania]

modely.json: [{"name": ..., "ply": ..., "sparse": priečinok COLMAP}]. Pre každý model spustí skutočný
render_server.py, prejde kamery natáčania v poradí snímok (po jednej požiadavke naraz, ako viewer)
a zapíše rozpad času. Klient beží na tom istom počítači: internet v meraní NIE JE.
Náklon kamery (roll) server nepodporuje, preto sa vynechá; poloha, yaw a pitch zostávajú.

EN: Series L: speed of server-side 3DGS rendering on a GPU by model size and resolution.

modely.json: [{"name": ..., "ply": ..., "sparse": COLMAP folder}]. For each model it starts the real
render_server.py, goes through the filming cameras in image order (one request at a time, like the viewer)
and writes the breakdown of the time. The client runs on the same computer: the internet is NOT in the measurement.
The server does not support camera roll, so it is left out; position, yaw and pitch stay.
"""
import csv
import http.client
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from urllib.parse import urlencode

HERE = os.path.dirname(os.path.abspath(__file__))
RES = [(640, 360), (960, 540), (1280, 720), (1920, 1080)]
HEAD = ["model", "gaussians", "rep", "w", "h", "view", "rtt_ms", "server_ms", "render_ms", "readback_ms", "encode_ms", "jpeg_bytes"]
FLIP = (1, -1, -1)


def viewmat_to_pose(m):
    """SK: Opak render_server.pose_to_viewmat: svet→kamera (OpenCV) → x, y, z, yaw, pitch viewera (bez rollu).

    EN: Inverse of render_server.pose_to_viewmat: world→camera (OpenCV) → x, y, z, yaw, pitch of the viewer (no roll).
    """
    r = [[FLIP[i] * m[k][i] * FLIP[k] for k in range(3)] for i in range(3)]  # kamera→svet / camera→world
    ft = [FLIP[i] * m[i][3] for i in range(3)]
    x, y, z = (-sum(r[i][k] * ft[k] for k in range(3)) for i in range(3))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -r[1][2]))))
    yaw = math.degrees(math.atan2(r[0][2], r[2][2]))
    return x, y, z, yaw, pitch


def load_poses(sparse):
    import pycolmap
    rec = pycolmap.Reconstruction(sparse)
    out = []
    for img in sorted(rec.images.values(), key=lambda i: i.name):
        c = img.cam_from_world
        out.append(viewmat_to_pose((c() if callable(c) else c).matrix().tolist()))
    return out


def start_server(ply, port):
    p = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "render_server.py"), ply, "--port", str(port)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    n = token = None
    for line in p.stdout:
        print("  |", line.rstrip(), flush=True)
        if m := re.search(r"načítané (\d+)", line):
            n = int(m.group(1))
        if m := re.search(r"TOKEN:\s+(\S+)", line):
            token = m.group(1)
        if line.startswith("test:"):
            return p, n, token
    raise RuntimeError(f"server sa nespustil: {ply}")


def ask(conn, token, pose, w, h):
    q = urlencode(dict(zip(("x", "y", "z", "yaw", "pitch"), (f"{v:.5f}" for v in pose)), token=token, w=w, h=h, fov=60, q=80))
    t = time.perf_counter()
    conn.request("GET", "/render?" + q)
    r = conn.getresponse()
    body = r.read()
    rtt = (time.perf_counter() - t) * 1e3
    if r.status != 200:
        raise RuntimeError(f"{r.status} {body[:200]!r}")
    ms = [float(r.headers[k]) for k in ("X-Server-Ms", "X-Render-Ms", "X-Readback-Ms", "X-Encode-Ms")]
    return [rtt, *ms, len(body)], body


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, math.ceil(p * len(v)) - 1)]


def main(models, out, reps=3):
    rng = random.Random(0)
    shots = os.path.join(os.path.dirname(os.path.abspath(out)), "ukazky")
    os.makedirs(shots, exist_ok=True)
    with open(out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(HEAD)
        for i, m in enumerate(models):
            print("===", m["name"], m["ply"], flush=True)
            poses = load_poses(m["sparse"])
            # SK: tá istá trasa sa potom prejde v klientskom vieweri: každá k-ta kamera, najviac 64
            # EN: the same path is then flown in the client viewer: every k-th camera, at most 64
            path = [[round(c, 3) for c in p] for p in poses[::math.ceil(len(poses) / 64)]]
            for j in range(0, len(path), 8):
                print(f"TRASA {m['name']} {json.dumps(path[j:j + 8], separators=(',', ':'))}", flush=True)
            proc, n, token = start_server(m["ply"], 8765 + i)
            try:
                conn = http.client.HTTPConnection("127.0.0.1", 8765 + i, timeout=120)
                # zahriatie každého rozlíšenia, nezapisuje sa / warm-up of each resolution, not recorded
                for w, h in RES:
                    for p in poses[:10]:
                        ask(conn, token, p, w, h)
                for k in (0, len(poses) // 2):
                    with open(os.path.join(shots, f"{m['name']}_{k}.jpg"), "wb") as g:
                        g.write(ask(conn, token, poses[k], 1280, 720)[1])
                rows = []
                for rep in range(reps):
                    # SK: poradie rozlíšení náhodné, aby drift GPU neskreslil jedno
                    # EN: random order of resolutions, so that GPU drift does not distort one of them
                    for w, h in rng.sample(RES, len(RES)):
                        for v, p in enumerate(poses):
                            rows.append([m["name"], n, rep, w, h, v, *(round(x, 3) for x in ask(conn, token, p, w, h)[0])])
                wr.writerows(rows)
                f.flush()
                for w, h in RES:
                    s = [r for r in rows if r[3] == w]
                    rtt, ren = [r[6] for r in s], [r[8] for r in s]
                    print(f"{m['name']:>14} {n:>8} {w}x{h}: render p50 {pct(ren, .5):.1f} p95 {pct(ren, .95):.1f} | "
                          f"rtt p50 {pct(rtt, .5):.1f} p95 {pct(rtt, .95):.1f} ms | {1000 * len(rtt) / sum(rtt):.1f} fps (n={len(rtt)})", flush=True)
            finally:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main(json.load(open(sys.argv[1])), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3)
