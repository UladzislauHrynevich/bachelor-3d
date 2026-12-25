"""SK: Pripojenie GPU notebooku zo stránky; chisel nahrádza skript, ktorý vypisuje rovnaké riadky.

EN: Connecting the GPU notebook from the page; a script that prints the same lines replaces chisel.
"""
import shutil
import socket
import threading
import time

import pytest
import uvicorn
from fastapi.testclient import TestClient

from backend.main import app
from backend.services import gpu_service
from gpu import tunnel

LINK = "https://good-name-here.trycloudflare.com#worker:secret"


@pytest.fixture
def client(tmp_path, monkeypatch):
    def chisel(script):
        binary = tmp_path / "chisel"
        binary.write_text(f"#!/bin/sh\necho \"$AUTH $*\" > {tmp_path}/call\n{script}\n")
        binary.chmod(0o755)
        monkeypatch.setattr(tunnel, "chisel_binary", lambda: str(binary))
    with TestClient(app) as test_client:
        test_client.chisel, test_client.call = chisel, tmp_path / "call"
        yield test_client
    assert gpu_service.connection.state == "disconnected"


def wait_for(client, state):
    deadline = time.monotonic() + 5
    while (status := client.get("/gpu/connection").json())["state"] != state and time.monotonic() < deadline:
        time.sleep(0.02)
    assert status["state"] == state
    return status


def test_connect_lose_and_disconnect(client, tmp_path):
    lost = tmp_path / "lost"
    client.chisel(f'echo "t client: Connected (Latency 9ms)" >&2; while [ ! -e {lost} ]; do sleep 0.02; done\n'
                  'echo "t client: Disconnected" >&2; echo "t client: Connection error: no route" >&2; exec sleep 30')
    assert client.post("/gpu/connection", json={"link": LINK}).status_code == 200
    wait_for(client, "connected")
    call = client.call.read_text()
    assert call.startswith("worker:secret client") and "R:127.0.0.1:8791:127.0.0.1:" in call
    process = gpu_service.connection._process
    lost.touch()
    wait_for(client, "connecting")
    assert client.delete("/gpu/connection").json() == {"state": "disconnected", "error": None}
    assert process.poll() is not None


def test_ended_program_shows_its_last_line(client):
    client.chisel('echo "t client: Authentication failed" >&2; exit 1')
    client.post("/gpu/connection", json={"link": LINK})
    assert "Authentication failed" in wait_for(client, "disconnected")["error"]


def test_new_link_replaces_the_old_connection(client):
    client.chisel('echo "t client: Connected" >&2; exec sleep 30')
    client.post("/gpu/connection", json={"link": LINK})
    wait_for(client, "connected")
    old = gpu_service.connection._process
    client.post("/gpu/connection", json={"link": LINK})
    wait_for(client, "connected")
    assert old.poll() is not None and gpu_service.connection._process is not old


def test_wrong_link_and_foreign_page(client):
    assert client.post("/gpu/connection", json={"link": "https://example.com"}).status_code == 422
    # SK: cudzia stránka vie bez povolenia poslať iba text/plain, ten sa nesmie prijať
    # EN: a foreign page can send only text/plain without permission, and that must not be accepted
    body = f'{{"link": "{LINK}"}}'
    assert client.post("/gpu/connection", content=body, headers={"Content-Type": "text/plain"}).status_code == 422
    assert client.get("/gpu/connection").json()["state"] == "disconnected"


@pytest.mark.skipif(not shutil.which("chisel"), reason="chisel nie je nainštalovaný")
def test_page_connects_a_real_relay():
    def free_port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    server = uvicorn.Server(uvicorn.Config(app, port=free_port(), log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    relay = tunnel.BackendRelay(free_port(), free_port())
    relay.start_server()
    try:
        command_port = relay.backend_port
        original = gpu_service.client_command
        gpu_service.client_command = lambda link, port: original(link, port, command_port)
        deadline = time.monotonic() + 15
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        gpu_service.connection.connect(f"http://127.0.0.1:{relay.port}#{relay.auth}", server.config.port)
        while not (gpu_service.connection.state == "connected" and relay.connected()) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert gpu_service.connection.state == "connected" and relay.connected()
    finally:
        gpu_service.client_command = original
        gpu_service.connection.disconnect()
        relay.stop()
        server.should_exit = True
        thread.join(10)


def test_root_opens_the_page(client):
    assert client.get("/", follow_redirects=False).headers["location"] == "/ui/"
