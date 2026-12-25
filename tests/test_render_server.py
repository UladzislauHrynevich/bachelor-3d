"""SK: Čistá geometria a validácia render servera (bez GPU). Referenčné hodnoty sú z three.js 0.187.

EN: Pure geometry and validation of the rendering server (no GPU). The reference values come from three.js 0.187.
"""
import math
import struct

import pytest

from gpu.render_server import intrinsics, parse_ply_header, parse_query, pose_to_viewmat


def apply(m, p):
    return [sum(m[i][k] * p[k] for k in range(3)) + m[i][3] for i in range(3)]


# SK: (póza, body v súradniciach súboru, súradnice kamery three.js = OpenGL) — vypočítané cez
# PerspectiveCamera.matrixWorldInverse a skupinu otočenú o 180° okolo X, ako vo viewer/src/main.ts
# EN: (pose, points in file coordinates, three.js camera coordinates = OpenGL), computed with
# PerspectiveCamera.matrixWorldInverse and a group rotated by 180° around X, as in viewer/src/main.ts
GOLDEN = [
    ((0, 0, 5, 0, 0), [[0, 0, -5], [1, -2, -8], [-2, -0.5, -4]]),
    ((1.5, -2, 3, 37, -20), [[0.607492, 3.007583, -2.415657], [3.211572, 1.741813, -4.785592], [-1.591594, 2.676253, -2.967238]]),
    ((-4, 1, 0.5, -120, 65), [[-2.433013, -3.335584, -0.45203], [-5.531089, -3.606244, 1.628515], [-0.566987, -2.430275, 0.521811]]),
]
POINTS = [(0, 0, 0), (1, 2, 3), (-2, 0.5, -1)]


@pytest.mark.parametrize("pose,gl", GOLDEN)
def test_viewmat_matches_threejs_viewer(pose, gl):
    m = pose_to_viewmat(*pose)
    for p, (gx, gy, gz) in zip(POINTS, gl):
        # OpenCV = OpenGL s otočenými osami y a z / OpenCV = OpenGL with the y and z axes flipped
        assert apply(m, p) == pytest.approx([gx, -gy, -gz], abs=1e-5)


def test_viewer_lookat_puts_target_on_optical_axis():
    # SK: rovnaký vzorec ako lookAt() vo viewer/src/main.ts, v súradniciach sveta (= F · súbor)
    # EN: the same formula as lookAt() in viewer/src/main.ts, in world coordinates (= F · file)
    eye, target_file = (2.0, 3.0, 7.0), (0.5, -1.0, 1.0)
    target = (target_file[0], -target_file[1], -target_file[2])
    d = [t - e for t, e in zip(target, eye)]
    yaw = math.degrees(math.atan2(-d[0], -d[2]))
    pitch = math.degrees(math.atan2(d[1], math.hypot(d[0], d[2])))
    x, y, z = apply(pose_to_viewmat(*eye, yaw, pitch), target_file)
    assert (x, y) == pytest.approx((0, 0), abs=1e-9) and z > 0


def test_intrinsics_vertical_fov():
    k = intrinsics(1600, 900, 90)
    assert k[1][1] == pytest.approx(450) and k[0][0] == k[1][1] and (k[0][2], k[1][2]) == (800, 450)


def ply(props, n=2, fmt="binary_little_endian"):
    head = f"ply\nformat {fmt} 1.0\nelement vertex {n}\n" + "".join(f"property {t} {p}\n" for t, p in props) + "end_header\n"
    return head.encode() + struct.pack(f"<{n * len(props)}f", *range(n * len(props)))


INRIA = [("float", p) for p in ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
                                 "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]]


def test_parse_ply_header():
    data = ply(INRIA)
    n, props, off = parse_ply_header(data)
    assert n == 2 and props[:3] == ["x", "y", "z"] and len(data) - off == 2 * len(INRIA) * 4


@pytest.mark.parametrize("data", [
    b"not a ply",
    ply(INRIA, fmt="ascii"),
    ply([("uchar", "x")] + INRIA[1:]),
    ply(INRIA[1:]),  # chýba x / x is missing
])
def test_parse_ply_header_rejects(data):
    with pytest.raises(ValueError):
        parse_ply_header(data)


def test_parse_query_defaults_and_limits():
    q = parse_query("token=t&x=1&y=2&z=3&yaw=45&pitch=-10")
    assert (q["w"], q["h"], q["fov"], q["q"]) == (960, 540, 60, 80)
    for bad in ["x=1&y=2&yaw=0&pitch=0",          # chýba z / z is missing
                "x=nan&y=0&z=0&yaw=0&pitch=0",
                "x=0&y=0&z=0&yaw=0&pitch=95",
                "x=0&y=0&z=0&yaw=0&pitch=0&w=8000",
                "x=abc&y=0&z=0&yaw=0&pitch=0"]:
        with pytest.raises(ValueError):
            parse_query(bad)


def test_http_handler_token_validation_and_timing_headers():
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    from gpu.render_server import make_handler

    class FakeRenderer:
        n, sh_degree = 3, 3
        def render(self, req):
            return b"\xff\xd8jpeg", {"X-Render-Ms": 1.5, "X-Readback-Ms": 0.25, "X-Encode-Ms": 2.0}

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(FakeRenderer(), "secret"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    pose = "x=0&y=0&z=5&yaw=0&pitch=0"
    try:
        def status(path):
            try:
                return urllib.request.urlopen(base + path).status
            except urllib.error.HTTPError as e:
                return e.code
        assert status("/health") == 200
        assert status(f"/render?token=wrong&{pose}") == 403
        assert status(f"/render?{pose}") == 403
        assert status("/render?token=secret&x=1") == 400
        assert status("/nope") == 404
        page = urllib.request.urlopen(base + "/")
        text = page.read().decode()
        assert page.headers["Content-Type"].startswith("text/html") and "VIEWER" in text
        assert "secret" not in text  # adresu servera vidí každý / anyone can open the server address
        r = urllib.request.urlopen(f"{base}/render?token=secret&{pose}")
        assert r.read() == b"\xff\xd8jpeg" and r.headers["Content-Type"] == "image/jpeg"
        assert r.headers["Access-Control-Allow-Origin"] == "*"
        assert float(r.headers["X-Render-Ms"]) == 1.5 and float(r.headers["X-Server-Ms"]) >= 0
    finally:
        server.shutdown()


def test_session_only_server_explains_itself():
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    from gpu.render_server import make_handler

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(None, "secret"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        text = urllib.request.urlopen(base + "/").read().decode()
        assert "SPOLOČNÁ PREHLIADKA" in text and ".ply" in text and "secret" not in text
        # podľa týchto dvoch odpovedí viewer prejde do režimu klienta / by these two answers the viewer goes to client mode
        assert urllib.request.urlopen(base + "/health").read().startswith(b"ok session only")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/render?token=secret&x=0&y=0&z=5&yaw=0&pitch=0")
        assert e.value.code == 404
    finally:
        server.shutdown()


def test_scene_url():
    from gpu.render_server import scene_url
    assert scene_url("http://127.0.0.1:8000/", "abc") == "http://127.0.0.1:8000/processing-jobs/abc/scene.ply"


def test_download_scene_from_http(tmp_path):
    """SK: --job: scéna sa stiahne cez HTTP z cesty, ktorú obsluhuje backend.

    EN: --job: the scene is downloaded over HTTP from the path served by the backend.
    """
    import functools
    import threading
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    from gpu.render_server import download_scene

    served = tmp_path / "srv" / "processing-jobs" / "job1"
    served.mkdir(parents=True)
    (served / "scene.ply").write_bytes(b"ply\nfake")
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(tmp_path / "srv"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        path = download_scene(f"http://127.0.0.1:{server.server_port}", "job1", out_dir=str(tmp_path))
    finally:
        server.shutdown()
    assert open(path, "rb").read() == b"ply\nfake"
