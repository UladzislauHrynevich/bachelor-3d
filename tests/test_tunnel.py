"""SK: Tunely: cloudflared a verejné DNS sú nahradené; chisel sa skúša naozaj, ak je nainštalovaný.

EN: Tunnels: cloudflared and public DNS are replaced; chisel is tried for real if it is installed.
"""
import os
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen

import httpx
import pytest

from backend.worker import worker
from gpu import tunnel
from gpu.render_server import viewer_link

GOOD = 'echo "INF |  https://good-name-here.trycloudflare.com  |" >&2; exec sleep 30'


@pytest.fixture
def cloudflared(tmp_path, monkeypatch):
    """SK: Falošný cloudflared: pri n-tom spustení vykoná n-tý skript (posledný sa opakuje).

    EN: Fake cloudflared: the n-th start runs the n-th script (the last one repeats).
    """
    def install(*scripts):
        for i, script in enumerate(scripts):
            (tmp_path / f"{i}.sh").write_text(script)
        binary = tmp_path / "cloudflared"
        binary.write_text(f'''#!/bin/sh
n=$(cat {tmp_path}/n 2>/dev/null || echo 0); echo $((n + 1)) > {tmp_path}/n
[ $n -gt {len(scripts) - 1} ] && n={len(scripts) - 1}
. {tmp_path}/$n.sh
''')
        binary.chmod(0o755)
        monkeypatch.setattr(tunnel, "cloudflared_binary", lambda: str(binary))
    monkeypatch.setattr(tunnel, "_published", lambda url: True)
    monkeypatch.setattr(tunnel, "_reachable", lambda url: True)
    return install


def fast_sleep(monkeypatch):
    slept, real = [], time.sleep
    monkeypatch.setattr(tunnel.time, "sleep", lambda s: (slept.append(s), real(min(s, 0.05)))[0])
    return slept


def test_rate_limit_waits_longer_and_then_succeeds(cloudflared, monkeypatch, capsys):
    cloudflared('echo "quick tunnel provisioning failed with status 429: [10000]" >&2; exit 1', GOOD)
    slept = fast_sleep(monkeypatch)
    t = tunnel.QuickTunnel(1)
    try:
        assert t.start() == "https://good-name-here.trycloudflare.com"
    finally:
        t.stop()
    assert 60 in slept and "429" in capsys.readouterr().out


def test_blocked_port_is_named(cloudflared, monkeypatch):
    cloudflared('echo "TCP region1 FAIL HTTP/2 connection is blocked or unreachable" >&2; exit 1')
    fast_sleep(monkeypatch)
    with pytest.raises(tunnel.TunnelError, match="7844"):
        tunnel.QuickTunnel(1, attempts=2).start()


def test_http2_first_then_quic(cloudflared, tmp_path, monkeypatch):
    cloudflared(f'echo "$@" >> {tmp_path}/args; exit 1', f'echo "$@" >> {tmp_path}/args; ' + GOOD)
    fast_sleep(monkeypatch)
    t = tunnel.QuickTunnel(1)
    try:
        t.start()
    finally:
        t.stop()
    first, second = (tmp_path / "args").read_text().splitlines()
    assert "--protocol http2" in first and "--protocol quic" in second


def test_unpublished_address_is_never_announced(cloudflared, monkeypatch):
    cloudflared(GOOD)
    monkeypatch.setattr(tunnel, "_published", lambda url: False)
    fast_sleep(monkeypatch)
    with pytest.raises(tunnel.TunnelError, match="limite"):
        tunnel.QuickTunnel(1, attempts=1, ready_timeout=0.3).start()


def test_crashed_tunnel_is_replaced(cloudflared):
    cloudflared(GOOD, GOOD.replace("good", "second"))
    t = tunnel.QuickTunnel(1)
    announced = threading.Event()
    try:
        t.start()
        t.watch(lambda url: announced.set(), interval=0.1)
        t.proc.kill()
        assert announced.wait(15) and t.url == "https://second-name-here.trycloudflare.com"
    finally:
        t.stop()


@pytest.mark.parametrize("link", ["https://a-b.trycloudflare.com", "a#b:c", "https://a.com/x#b:c", "https://a.com#b", "https://a.com#b:c d"])
def test_bad_link_is_rejected(link):
    with pytest.raises(ValueError):
        tunnel.parse_connect_link(link)


def test_viewer_link_keeps_token_out_of_the_request():
    link = viewer_link("https://v.example/app/", "https://a-b.trycloudflare.com", "t_-1")
    assert link == "https://v.example/app/#render=https%3A%2F%2Fa-b.trycloudflare.com&token=t_-1"


def test_status_already_written_is_not_an_error(monkeypatch):
    request = httpx.Request("POST", "http://x")
    answers = [httpx.ConnectError("down"), httpx.Response(409, request=request)]

    def post(*args, **kwargs):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(worker.httpx, "post", post)
    monkeypatch.setattr(worker.httpx, "get", lambda *a, **k: httpx.Response(200, json={"status": "completed"}, request=request))
    monkeypatch.setattr(worker.time, "sleep", lambda s: None)
    assert worker.update_job_status("j", "complete")["status"] == "completed"


@pytest.mark.skipif(not shutil.which("chisel"), reason="chisel nie je nainštalovaný")
def test_backend_reaches_the_notebook_and_reconnects(monkeypatch):
    class Backend(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"backend")

        def log_message(self, *args):
            pass

    def free_port():
        with ThreadingHTTPServer(("127.0.0.1", 0), Backend) as s:
            return s.server_address[1]

    backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
    threading.Thread(target=backend.serve_forever, daemon=True).start()
    relay = tunnel.BackendRelay(free_port(), free_port())
    clients = []

    def connect(auth, port):
        command, env = tunnel.client_command(f"http://127.0.0.1:{relay.port}#{auth}", backend.server_address[1], port)
        clients.append(subprocess.Popen(command, env=env, stderr=subprocess.DEVNULL))
        return clients[-1]

    def wait_connected(expected):
        deadline = time.monotonic() + 15
        while relay.connected() != expected and time.monotonic() < deadline:
            time.sleep(0.1)
        assert relay.connected() == expected

    try:
        relay.start_server()
        connect("worker:wrong", relay.backend_port)
        other = free_port()
        # správne heslo, ale nepovolený port / correct password, but a port that is not allowed
        connect(relay.auth, other)
        time.sleep(2)
        assert not relay.connected() and not tunnel._reachable(f"http://127.0.0.1:{other}")
        client = connect(relay.auth, relay.backend_port)
        wait_connected(True)
        assert urlopen(relay.backend_url + "/openapi.json").read() == b"backend"
        client.kill()
        wait_connected(False)
        connect(relay.auth, relay.backend_port)
        wait_connected(True)
    finally:
        for c in clients:
            c.kill()
        relay.stop()
        backend.shutdown()
    assert not os.path.exists(relay.authfile)
