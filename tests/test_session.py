"""SK: Spoločná prehliadka: výmena stavu, neplatný vstup, HTTP a výber bodu scény (bez GPU).

EN: Shared viewing: state exchange, invalid input, HTTP and picking a scene point (no GPU).
"""
import json
import math
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from gpu.render_server import intrinsics, make_handler, pick_intrinsics, pick_point, pose_to_viewmat
from gpu.session import MAX_PEOPLE, TIMEOUT, Session, SessionFull, parse_state


def state(key, seq=1, x=0.0, **extra):
    data = {"token": "secret", "id": key * 8, "seq": seq, "name": key, "pos": [x, 0, 0], "rot": [0, 0, 0, 1], "marker": None}
    return json.dumps({**data, **extra}).encode()


class Clock:
    now = 0.0
    def __call__(self):
        return self.now


def test_people_see_each_other_but_not_secret_ids():
    s = Session()
    assert s.update(parse_state(state("a", x=1))) == {"you": 1, "people": []}
    reply = s.update(parse_state(state("b", marker=[1, 2, 3])))
    assert reply == {"you": 2, "people": [{"n": 1, "name": "a", "pos": [1, 0, 0], "rot": [0, 0, 0, 1], "marker": None}]}
    assert s.update(parse_state(state("a", 2)))["people"][0]["marker"] == [1, 2, 3]


def test_late_request_does_not_move_the_camera_back():
    s = Session()
    s.update(parse_state(state("a", seq=5, x=5)))
    s.update(parse_state(state("a", seq=4, x=4)))
    assert s.update(parse_state(state("b")))["people"][0]["pos"] == [5, 0, 0]


def test_silent_and_leaving_people_disappear_and_free_their_number():
    clock = Clock()
    s = Session(clock)
    s.update(parse_state(state("a")))
    clock.now = TIMEOUT + 1
    assert s.update(parse_state(state("b"))) == {"you": 1, "people": []}
    s.update(parse_state(state("c")))
    s.update(parse_state(state("b", leave=True)))
    assert s.update(parse_state(state("d"))) == {"you": 1, "people": [
        {"n": 2, "name": "c", "pos": [0, 0, 0], "rot": [0, 0, 0, 1], "marker": None}]}


def test_request_overtaken_by_leaving_does_not_return_the_person():
    s = Session()
    s.update(parse_state(state("a")))
    s.update(parse_state(state("a", leave=True)))
    assert s.update(parse_state(state("a", 2))) == {"you": None, "people": []}
    assert s.update(parse_state(state("b"))) == {"you": 1, "people": []}


def test_session_has_a_limit():
    s = Session()
    for i in range(MAX_PEOPLE):
        s.update(parse_state(state(str(i))))
    with pytest.raises(SessionFull):
        s.update(parse_state(state("x")))
    assert s.update(parse_state(state("0", 2)))["you"] == 1  # kto je dnu, zostáva / whoever is in, stays


@pytest.mark.parametrize("body", [
    b"", b"[]", b"\xff", b"{}",
    state("a", id="short"), state("a", seq="1"), state("a", seq=True), state("a", name=5), state("a", token=None),
    state("a", pos=[0, 0]), state("a", pos=[0, 0, float("nan")]), state("a", pos=[0, 0, 1e9]), state("a", pos=[0, 0, True]),
    state("a", rot=None), state("a", marker=[1, 2]), state("a", marker="x"),
])
def test_parse_state_rejects(body):
    with pytest.raises(ValueError):
        parse_state(body)


def test_name_is_cleaned():
    assert parse_state(state("a", name="  Ja\nna\x00" + "x" * 50))["name"] == "Jana" + "x" * 20


POSE = {"x": 1.5, "y": -2, "z": 3, "yaw": 37, "pitch": -20, "w": 960, "h": 540, "fov": 60}


@pytest.mark.parametrize("u,v", [(0.5, 0.5), (0.1, 0.8), (0.93, 0.02)])
def test_picked_point_projects_back_to_the_clicked_pixel(u, v):
    p = pick_point(POSE, u, v, 4.0)
    in_file = (p[0], -p[1], -p[2])
    m = pose_to_viewmat(*(POSE[k] for k in ("x", "y", "z", "yaw", "pitch")))
    x, y, z = (sum(m[i][k] * in_file[k] for k in range(3)) + m[i][3] for i in range(3))
    assert z == pytest.approx(4.0)
    for k, centre in ((intrinsics(960, 540, 60), (u * 960, v * 540)), (pick_intrinsics(960, 540, 60, u, v), (8.5, 8.5))):
        assert (k[0][0] * x / z + k[0][2], k[1][1] * y / z + k[1][2]) == pytest.approx(centre)


class FakeRenderer:
    n, sh_degree = 3, 3
    def depth(self, req):
        return None if req["u"] > 0.9 else 4.0


@pytest.fixture
def server():
    servers = []
    def start(renderer):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(renderer, "secret"))
        servers.append(srv)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        def ask(path, body=None):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}{path}", body) as r:
                    assert r.headers["Access-Control-Allow-Origin"] == "*"
                    return r.status, r.read()
            except urllib.error.HTTPError as e:
                return e.code, None
        return ask
    yield start
    for srv in servers:
        srv.shutdown()


def test_session_over_http_without_a_model(server):
    ask = server(None)
    assert ask("/health")[0] == 200
    assert ask("/render?token=secret&x=0&y=0&z=5&yaw=0&pitch=0")[0] == 404
    assert json.loads(ask("/session", state("a"))[1]) == {"you": 1, "people": []}
    assert json.loads(ask("/session", state("b"))[1])["people"][0]["name"] == "a"
    assert ask("/session", state("c", token="wrong"))[0] == 403
    assert ask("/session", state("c", token="\ud800"))[0] == 403
    assert ask("/session", b"{}")[0] == 400
    assert ask("/session", b"x" * 3000)[0] == 413
    assert ask("/other", state("a"))[0] == 404


def test_pick_over_http(server):
    ask = server(FakeRenderer())
    query = "x=0&y=0&z=5&yaw=0&pitch=0&w=960&h=540"
    point = json.loads(ask(f"/pick?token=secret&{query}&u=0.5&v=0")[1])["point"]
    assert point == pytest.approx([0, 4 * math.tan(math.radians(30)), 1])
    assert json.loads(ask(f"/pick?token=secret&{query}&u=0.95&v=0.5")[1]) == {"point": None}
    assert ask(f"/pick?token=wrong&{query}")[0] == 403
    assert ask(f"/pick?token=secret&{query}&u=2")[0] == 400
