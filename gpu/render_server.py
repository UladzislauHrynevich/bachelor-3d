"""SK: Serverový render 3DGS: klient pošle pózu kamery, server vráti JPEG snímku z gsplat.

Spustenie na Kaggle (GPU T4, Internet On):
    !pip install -q gsplat==1.5.3
    !python gpu/render_server.py /kaggle/input/<dataset>/point_cloud.ply --tunnel

Požiadavka:  GET /render?token=..&x=..&y=..&z=..&yaw=..&pitch=..&w=960&h=540&fov=60&q=80
Odpoveď:     image/jpeg + hlavičky X-Render-Ms, X-Readback-Ms, X-Encode-Ms, X-Server-Ms
             (rozpad latencie na strane servera; sieť meria klient).
Spoločná prehliadka: POST /session (gpu/session.py), bod scény pod kurzorom: GET /pick?…&u=..&v=.. (0–1 od ľavého
horného rohu). Bez GPU a bez modelu, iba pre účastníkov s vlastným súborom: --session-only.

Póza je v rovnakých súradniciach ako klientsky viewer (viewer/src/main.ts):
scéna zo súboru je otočená o 180° okolo osi X (INRIA/COLMAP má os Y nadol),
kamera three.js: Euler YXZ (yaw okolo Y, potom pitch okolo X), pozerá sa po −Z.
gsplat očakáva viewmat svet→kamera v konvencii OpenCV (x doprava, y nadol, z dopredu).

Server je cez tunel verejne dostupný → každá požiadavka musí niesť náhodný token.

EN: Server-side 3DGS rendering: the client sends a camera pose, the server returns a JPEG frame from gsplat.

The start on Kaggle (GPU T4, Internet On) and the request format are shown above.
Response:    image/jpeg + headers X-Render-Ms, X-Readback-Ms, X-Encode-Ms, X-Server-Ms
             (breakdown of the latency on the server side; the client measures the network).
Shared viewing: POST /session (gpu/session.py), scene point under the cursor: GET /pick?…&u=..&v=.. (0–1 from the
top left corner). Without a GPU and a model, only for participants with their own file: --session-only.

The pose uses the same coordinates as the client viewer (viewer/src/main.ts):
the scene from the file is rotated by 180° around the X axis (INRIA/COLMAP has the Y axis pointing down),
three.js camera: Euler YXZ (yaw around Y, then pitch around X), looking along −Z.
gsplat expects a world→camera viewmat in the OpenCV convention (x right, y down, z forward).

The tunnel makes the server public → every request must carry a random token.
"""
import argparse
import io
import json
import math
import os
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # spúšťa sa aj ako skript / also started as a script
from gpu.session import Session, SessionFull, parse_state  # noqa: E402
from gpu.tunnel import QuickTunnel  # noqa: E402

# SK: verejná stránka viewera (.github/workflows/viewer-pages.yml); neobsahuje žiadnu scénu
# EN: public page of the viewer (.github/workflows/viewer-pages.yml); it contains no scene
VIEWER_URL = "https://uladzislauhrynevich.github.io/bachelor-3d"

MAX_W, MAX_H = 1920, 1080

# ---------- SK: čistá geometria (bez torch, testované v tests/test_render_server.py) ----------
# ---------- EN: pure geometry (no torch, tested there) ----------

# SK: súbor → svet viewera (180° okolo X) a zároveň OpenGL → OpenCV kamera
# EN: file → viewer world (180° around X) and also OpenGL → OpenCV camera
FLIP = (1, -1, -1)


def camera_rotation(yaw_deg, pitch_deg):
    """SK: R = Ry(yaw) · Rx(pitch) — kamera→svet, ako three.js Euler 'YXZ' bez rollu.

    EN: R = Ry(yaw) · Rx(pitch), camera→world, like the three.js Euler 'YXZ' without roll.
    """
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    cy, sy, cp, sp = math.cos(y), math.sin(y), math.cos(p), math.sin(p)
    return [[cy, sy * sp, sy * cp],
            [0.0, cp, -sp],
            [-sy, cy * sp, cy * cp]]


def pose_to_viewmat(x, y, z, yaw, pitch):
    """SK: 4×4 svet(súbor)→kamera(OpenCV): x_cam = D · Rᵀ · (F · x_súbor − p), D = F = diag(1, −1, −1).

    EN: 4×4 world(file)→camera(OpenCV): x_cam = D · Rᵀ · (F · x_file − p), D = F = diag(1, −1, −1).
    """
    r = camera_rotation(yaw, pitch)
    rt = [[r[j][i] for j in range(3)] for i in range(3)]
    rot = [[FLIP[i] * rt[i][k] * FLIP[k] for k in range(3)] for i in range(3)]
    p = (x, y, z)
    t = [-FLIP[i] * sum(rt[i][k] * p[k] for k in range(3)) for i in range(3)]
    return [rot[0] + [t[0]], rot[1] + [t[1]], rot[2] + [t[2]], [0.0, 0.0, 0.0, 1.0]]


def intrinsics(w, h, fov_deg):
    """SK: K pre vertikálne zorné pole (ako PerspectiveCamera.fov v three.js).

    EN: K for a vertical field of view (like PerspectiveCamera.fov in three.js).
    """
    f = 0.5 * h / math.tan(math.radians(fov_deg) / 2)
    return [[f, 0.0, w / 2], [0.0, f, h / 2], [0.0, 0.0, 1.0]]


def ray_direction(req, u, v):
    """SK: Lúč cez bod (u, v) snímky v svete viewera; krok 1 pozdĺž neho je jednotka hĺbky pozdĺž osi pohľadu.

    EN: Ray through the point (u, v) of the frame in the viewer world; a step of 1 along it is one unit of depth
    along the view axis.
    """
    half = math.tan(math.radians(req["fov"]) / 2)
    cam = ((2 * u - 1) * half * req["w"] / req["h"], (1 - 2 * v) * half, -1.0)
    r = camera_rotation(req["yaw"], req["pitch"])
    return [sum(r[i][k] * cam[k] for k in range(3)) for i in range(3)]


def surface_depth(req, u, v, means, quats, scales, opacities):
    """SK: Hĺbka, v ktorej lúč cez bod (u, v) stratí polovicu svetla; None, ak ju model nestratí nikde.
    Nie je to priemer hĺbok (render_mode="ED" v gsplat): ten leží medzi hmlou, predmetom a stenou za ním, kde nič
    nie je.
    Vlastník značky chybu nevidí, lebo leží na jeho lúči, ostatní vidia značku vedľa predmetu.
    Počíta sa na CPU z polí numpy (súradnice súboru, kvaternióny wxyz), GPU medzitým vykresľuje snímky.

    EN: Depth at which the ray through the point (u, v) has lost half of its light; None if the model never stops that
    much. It is not the mean depth (render_mode="ED" in gsplat): that lies between fog, the object and the wall behind it,
    where there is nothing. The owner of the marker does not see the error, because it lies on their own ray; the others
    see the marker beside the object. Computed on the CPU from numpy arrays (file coordinates, wxyz quaternions), while
    the GPU goes on rendering frames.
    """
    import numpy as np
    eye = np.array([req["x"], req["y"], req["z"]]) * FLIP
    ray = np.array(ray_direction(req, u, v)) * FLIP
    axis = np.array(camera_rotation(req["yaw"], req["pitch"]))[:, 2] * FLIP * -1
    to = means - eye
    # podľa hĺbky stredov skladá snímku aj gsplat / gsplat composites the frame by the depth of the centres too
    z = to @ axis
    # SK: najprv lacný výber: lúč sa gaussiánu môže dotknúť iba do troch sigma najdlhšej osi
    # EN: a cheap selection first: the ray can touch a Gaussian only within three sigma of its longest axis
    off = to - (to @ ray / (ray @ ray))[:, None] * ray
    near = np.flatnonzero((z > 0.01) & ((off * off).sum(1) < (3 * scales.max(1)) ** 2))
    near = near[np.argsort(z[near])]
    q, s = quats[near].astype(float), scales[near].astype(float)
    w, x, y, k = q.T
    rot = np.array([[1 - 2 * (y * y + k * k), 2 * (x * y - w * k), 2 * (x * k + w * y)],
                    [2 * (x * y + w * k), 1 - 2 * (x * x + k * k), 2 * (y * k - w * x)],
                    [2 * (x * k - w * y), 2 * (y * k + w * x), 1 - 2 * (x * x + y * y)]])
    # v súradniciach, kde je gaussián guľou s polomerom 1 / in the coordinates where the Gaussian is a unit ball
    a = np.einsum("jin,nj->ni", rot, to[near].astype(float)) / s
    d = np.einsum("jin,j->ni", rot, ray) / s
    t = (a * d).sum(1) / (d * d).sum(1)  # kde je lúč stredu najbližšie / where the ray is closest to the centre
    dist2 = ((a - t[:, None] * d) ** 2).sum(1)
    alpha = np.where((dist2 < 9) & (t > 0), opacities[near] * np.exp(-dist2 / 2), 0)
    passed = np.cumprod(1 - alpha)
    hit = np.flatnonzero(passed <= 0.5)
    return float(t[hit[0]]) if len(hit) else None


def pick_point(req, u, v, depth):
    """SK: Bod sveta viewera v bode (u, v) snímky a v hĺbke depth pozdĺž osi pohľadu.

    EN: Point of the viewer world at the point (u, v) of the frame and at depth `depth` along the view axis.
    """
    return [p + depth * d for p, d in zip((req["x"], req["y"], req["z"]), ray_direction(req, u, v))]


def parse_ply_header(head: bytes):
    """SK: Vráti (počet, [názvy vlastností], offset dát) pre binary_little_endian PLY s float vlastnosťami.

    EN: Returns (count, [property names], data offset) for a binary_little_endian PLY with float properties.
    """
    end = head.find(b"end_header\n")
    if not head.startswith(b"ply") or end < 0:
        raise ValueError("nie je PLY")
    lines = head[:end].decode("ascii").split("\n")
    if "format binary_little_endian 1.0" not in lines:
        raise ValueError("podporovaný je iba binary_little_endian")
    count, props, in_vertex = None, [], False
    for line in lines:
        p = line.split()
        if p[:1] == ["element"]:
            if in_vertex:
                raise ValueError("viac elementov nie je podporovaných")
            in_vertex = p[1] == "vertex"
            count = int(p[2]) if in_vertex else count
        elif p[:1] == ["property"] and in_vertex:
            if p[1] not in ("float", "float32"):
                raise ValueError(f"vlastnosť {p[2]}: typ {p[1]}, očakáva sa float")
            props.append(p[2])
    for need in ("x", "y", "z", "opacity", "scale_0", "rot_0", "f_dc_0"):
        if need not in props:
            raise ValueError(f"chýba vlastnosť {need}")
    return count, props, end + len(b"end_header\n")


def parse_query(qs: str):
    """SK: Validácia vstupu z internetu: konečné čísla a rozumné rozsahy, inak ValueError.

    EN: Validation of input from the internet: finite numbers and sensible ranges, otherwise ValueError.
    """
    q = {k: v[0] for k, v in parse_qs(qs).items()}
    def num(k, default=None, lo=-1e6, hi=1e6):
        v = float(q[k]) if k in q else default
        if v is None or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f"parameter {k}")
        return v
    return {
        "token": q.get("token", ""),
        "x": num("x"), "y": num("y"), "z": num("z"),
        "yaw": num("yaw", lo=-1e5, hi=1e5), "pitch": num("pitch", lo=-90, hi=90),
        "w": int(num("w", 960, 16, MAX_W)), "h": int(num("h", 540, 16, MAX_H)),
        "fov": num("fov", 60, 10, 120), "q": int(num("q", 80, 10, 95)),
        "u": num("u", 0.5, 0, 1), "v": num("v", 0.5, 0, 1),
    }

# ---------- GPU časť (torch + gsplat, iba na Kaggle/Colab) / GPU part (torch + gsplat, only on Kaggle/Colab) ----------


def load_gaussians(path, device):
    import torch
    with open(path, "rb") as f:
        data = f.read()
    n, props, off = parse_ply_header(data[:65536])
    a = torch.frombuffer(bytearray(data[off:off + n * len(props) * 4]), dtype=torch.float32).view(n, len(props))
    col = {name: i for i, name in enumerate(props)}
    pick = lambda names: a[:, [col[k] for k in names]]
    rest = sorted((k for k in props if k.startswith("f_rest_")), key=lambda k: int(k[7:]))
    k = 1 + len(rest) // 3  # počet SH koeficientov na kanál / number of SH coefficients per channel
    sh_degree = int(round(math.sqrt(k))) - 1
    assert (sh_degree + 1) ** 2 == k, f"neočakávaný počet f_rest: {len(rest)}"
    dc = pick(["f_dc_0", "f_dc_1", "f_dc_2"]).view(n, 1, 3)
    # SK: INRIA ukladá f_rest po kanáloch: [N, 3, K-1] → gsplat chce [N, K, 3]
    # EN: INRIA stores f_rest by channel: [N, 3, K-1] → gsplat wants [N, K, 3]
    sh = torch.cat([dc, pick(rest).view(n, 3, k - 1).transpose(1, 2)], 1) if rest else dc
    g = {
        "means": pick(["x", "y", "z"]),
        "quats": torch.nn.functional.normalize(pick(["rot_0", "rot_1", "rot_2", "rot_3"]), dim=-1),  # wxyz
        "scales": torch.exp(pick(["scale_0", "scale_1", "scale_2"])),
        "opacities": torch.sigmoid(a[:, col["opacity"]]),
        "colors": sh,
    }
    return {key: v.contiguous().to(device) for key, v in g.items()}, sh_degree, n


class Renderer:
    def __init__(self, path):
        import torch
        self.torch = torch
        self.g, self.sh_degree, self.n = load_gaussians(path, "cuda")
        # na výber bodu, pozri surface_depth / for picking a point, see surface_depth
        self.cpu = {k: self.g[k].cpu().numpy() for k in ("means", "quats", "scales", "opacities")}
        # jedna GPU → požiadavky sa vykresľujú postupne / one GPU → requests are rendered one after another
        self.lock = threading.Lock()

    def render(self, req):
        import torch
        from gsplat import rasterization
        from PIL import Image
        view = torch.tensor(pose_to_viewmat(req["x"], req["y"], req["z"], req["yaw"], req["pitch"]), device="cuda")
        k = torch.tensor(intrinsics(req["w"], req["h"], req["fov"]), device="cuda")
        with self.lock:
            t0 = time.perf_counter()
            img, _, _ = rasterization(**self.g, viewmats=view[None], Ks=k[None],
                                      width=req["w"], height=req["h"], sh_degree=self.sh_degree)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            rgb = (img[0].clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
            t2 = time.perf_counter()
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, "JPEG", quality=req["q"])
        t3 = time.perf_counter()
        return buf.getvalue(), {"X-Render-Ms": (t1 - t0) * 1e3, "X-Readback-Ms": (t2 - t1) * 1e3, "X-Encode-Ms": (t3 - t2) * 1e3}

    def depth(self, req):
        """SK: Hĺbka povrchu v bode (u, v) snímky, None ak tam model takmer nič nemá.

        EN: Depth of the surface at the point (u, v) of the frame, None if the model has almost nothing there.
        """
        return surface_depth(req, req["u"], req["v"], **self.cpu)


def start_page(session_only):
    """SK: Stránka pre toho, kto otvorí adresu servera namiesto odkazu. Token na nej nesmie byť: adresu vidí každý.

    EN: Page for whoever opens the server address instead of the link. It must not show the token: anyone can open it.
    """
    link, more = (("SPOLOČNÁ PREHLIADKA", "Then open the scene file (.ply) there: this server sends no pictures.")
                  if session_only else ("VIEWER or SPOLOČNÁ PREHLIADKA", "The scene appears there by itself."))
    return f"""<!DOCTYPE html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bachelor 3D: server is running</title>
<style>body {{ font: 17px/1.5 system-ui, sans-serif; max-width: 34em; margin: 12vh auto; padding: 0 1em;
background: #111; color: #ddd }}</style>
<h1>The server is running</h1>
<p>This address is only for the viewer, there is nothing to see here.</p>
<p>Open the whole link printed next to <b>{link}</b> where the server was started,
or ask the person who started it to send you that link. {more}</p>
</html>
""".encode()


def make_handler(renderer, token):
    """renderer None: iba spoločná prehliadka, bez snímok. / renderer None: only shared viewing, no frames."""
    session = Session()

    class Handler(BaseHTTPRequestHandler):
        # SK: keep-alive: bez nového TCP/TLS spojenia na každú snímku
        # EN: keep-alive: no new TCP/TLS connection for every frame
        protocol_version = "HTTP/1.1"
        # SK: TCP_NODELAY: hlavičky a telo idú v dvoch zápisoch; s Nagleho algoritmom a oneskoreným ACK klienta
        # pri keep-alive čaká každá odpoveď ~40 ms navyše (namerané vo vieweri na localhoste: sieť 47 ms → pozri docs/viewer.md)
        # EN: TCP_NODELAY: headers and body go in two writes; with Nagle's algorithm and the client's delayed ACK every
        # keep-alive response waits ~40 ms longer (measured in the viewer on localhost: network 47 ms → see
        # docs/viewer.md)
        disable_nagle_algorithm = True

        def send(self, code, body, ctype="text/plain", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Expose-Headers", "X-Render-Ms, X-Readback-Ms, X-Encode-Ms, X-Server-Ms")
            for k, v in (extra or {}).items():
                self.send_header(k, f"{v:.3f}")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            t0 = time.perf_counter()
            url = urlparse(self.path)
            if url.path == "/":
                return self.send(200, start_page(renderer is None), "text/html; charset=utf-8")
            if url.path == "/health" and renderer is None:
                return self.send(200, b"ok session only\n")
            if url.path == "/health":
                return self.send(200, f"ok {renderer.n} gaussians, sh_degree {renderer.sh_degree}\n".encode())
            if url.path not in ("/render", "/pick") or renderer is None:
                return self.send(404, b"not found\n")
            try:
                req = parse_query(url.query)
            except (ValueError, KeyError) as e:
                return self.send(400, f"bad request: {e}\n".encode())
            if not secrets.compare_digest(req["token"], token):
                return self.send(403, b"bad token\n")
            try:
                if url.path == "/pick":
                    depth = renderer.depth(req)
                    point = None if depth is None else pick_point(req, req["u"], req["v"], depth)
                    return self.send(200, json.dumps({"point": point}).encode(), "application/json")
                jpeg, timing = renderer.render(req)
            # SK: napr. nedostatok pamäte GPU pri veľkom rozlíšení: odpoveď 500 namiesto zhodeného spojenia
            # EN: e.g. not enough GPU memory at a high resolution: response 500 instead of a dropped connection
            except Exception as e:
                return self.send(500, f"render failed: {type(e).__name__}: {e}\n".encode())
            timing["X-Server-Ms"] = (time.perf_counter() - t0) * 1e3
            self.send(200, jpeg, "image/jpeg", timing)

        def do_POST(self):
            length = self.headers.get("Content-Length", "")
            if not length.isdecimal() or int(length) > 2048:
                # SK: telo ostalo neprečítané, spojenie sa nedá použiť ďalej
                # EN: the body was not read, the connection cannot be used again
                self.close_connection = True
                return self.send(413, b"body too large\n")
            body = self.rfile.read(int(length))
            if urlparse(self.path).path != "/session":
                return self.send(404, b"not found\n")
            try:
                state = parse_state(body)
            except (ValueError, RecursionError) as e:
                return self.send(400, f"bad request: {e}\n".encode())
            if not secrets.compare_digest(state["token"].encode(errors="replace"), token.encode()):
                return self.send(403, b"bad token\n")
            try:
                reply = session.update(state)
            except SessionFull:
                return self.send(409, b"session full\n")
            self.send(200, json.dumps(reply).encode(), "application/json")

        def log_message(self, *args):
            pass  # bez logu na každú snímku / no log for every frame
    return Handler


def viewer_link(viewer, base, token, params=("render",)):
    """SK: Odkaz, ktorý viewer rovno pripojí. Adresa a token sú za #, takže sa neposielajú hostingu viewera.

    EN: Link that connects the viewer at once. Address and token are after #, so they are not sent to the viewer's host.
    """
    return f"{viewer.rstrip('/')}/#{urlencode({**dict.fromkeys(params, base), 'token': token})}"


def announce(base, token, viewer, session_only=False):
    if session_only:
        print(f"\nSERVER: {base}\nTOKEN:  {token}\n\nSPOLOČNÁ PREHLIADKA (každý si otvorí ten istý súbor sám): "
              f"{viewer_link(viewer, base, token, ('session',))}\n", flush=True)
        return
    print(f"\nSERVER: {base}\nTOKEN:  {token}\ntest:   {base}/render?token={token}&x=0&y=0&z=5&yaw=0&pitch=0"
          f"\n\nVIEWER (aj z telefónu): {viewer_link(viewer, base, token)}"
          f"\nviewer na počítači:     {viewer_link('http://localhost:5173', base, token)}"
          f"\nSPOLOČNÁ PREHLIADKA:    {viewer_link(viewer, base, token, ('render', 'session'))}\n", flush=True)


def scene_url(backend, job_id):
    """SK: URL natrénovanej scény úlohy v backende (GET /processing-jobs/{id}/scene.ply).

    EN: URL of the trained scene of a job in the backend (GET /processing-jobs/{id}/scene.ply).
    """
    return f"{backend.rstrip('/')}/processing-jobs/{job_id}/scene.ply"


def download_scene(backend, job_id, out_dir="."):
    """SK: Stiahne scene.ply dokončenej úlohy z backendu a vráti lokálnu cestu.

    EN: Downloads scene.ply of a finished job from the backend and returns the local path.
    """
    from urllib.request import urlretrieve
    path = os.path.join(out_dir, f"scene_{job_id}.ply")
    url = scene_url(backend, job_id)
    print("sťahujem", url)
    urlretrieve(url, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply", nargs="?", help="lokálny point_cloud.ply (alebo použi --job)")
    ap.add_argument("--job", help="ID dokončenej úlohy v backende; scéna sa stiahne z /processing-jobs/<id>/scene.ply")
    ap.add_argument("--backend", default="http://127.0.0.1:8000", help="adresa FastAPI backendu pre --job")
    ap.add_argument("--port", type=int, default=8765, help="predvolene 8765, aby nekolidoval s backendom na 8000")
    ap.add_argument("--tunnel", action="store_true", help="zverejniť cez Cloudflare quick tunnel")
    ap.add_argument("--viewer", default=VIEWER_URL, help="adresa viewera pre vypísaný odkaz")
    ap.add_argument("--session-only", action="store_true", help="iba spoločná prehliadka: bez GPU, bez modelu")
    args = ap.parse_args()
    if bool(args.ply) + bool(args.job) + args.session_only != 1:
        ap.error("zadaj buď cestu k .ply, alebo --job, alebo --session-only")
    if args.job:
        args.ply = download_scene(args.backend, args.job)
    serve(None if args.session_only else load_renderer(args.ply), args)


def load_renderer(ply):
    import torch
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
    t = time.perf_counter()
    renderer = Renderer(ply)
    print(f"načítané {renderer.n} gaussiánov, sh_degree {renderer.sh_degree}, {time.perf_counter() - t:.1f} s")
    # zahriatie: prvé volanie kompiluje CUDA jadrá / warm-up: the first call compiles the CUDA kernels
    renderer.render(parse_query("x=0&y=0&z=5&yaw=0&pitch=0&w=64&h=64"))
    print("zahriatie hotové")
    return renderer


def serve(renderer, args):
    say = lambda url: announce(url, token, args.viewer, session_only=renderer is None)
    token = secrets.token_urlsafe(16)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(renderer, token))
    if not args.tunnel:
        say(f"http://localhost:{args.port}")
        return server.serve_forever()
    # SK: server musí bežať už pred tunelom: adresa sa vypíše až po overení /health cez internet
    # EN: the server must run before the tunnel: the address is printed only after /health is checked over the internet
    threading.Thread(target=server.serve_forever, daemon=True).start()
    tunnel = QuickTunnel(args.port, "/health")
    try:
        say(tunnel.start())
        tunnel.watch(say)
        threading.Event().wait()
    finally:
        tunnel.stop()


if __name__ == "__main__":
    main()
