"""SK: Zoznam modelov 3DGS na disku. / EN: List of the 3DGS models on the disk."""
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from backend import project_manager
from backend.main import app
from backend.services import model_service

PROPERTIES = "x y z f_dc_0 opacity scale_0 rot_0".split()


def ply(names=PROPERTIES, count=7):
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {count}",
             *(f"property float {name}" for name in names), "end_header\n"]
    return "\n".join(lines).encode() + bytes(4 * len(names) * count)


@pytest.fixture
def disk(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELS_DIRS", str(tmp_path / "disk"))
    model_service._found.clear()
    (tmp_path / "disk" / "old models").mkdir(parents=True)
    return tmp_path / "disk"


client = TestClient(app)


def test_lists_and_sends_a_file_and_a_zip_member(disk):
    (disk / "old models" / "izba č. 1.ply").write_bytes(ply())
    with ZipFile(disk / "kaggle.zip", "w") as archive:
        archive.writestr("run/point_cloud.ply", ply(count=9))
        archive.writestr("run/notes.txt", "x")
    models = {m["name"]: m for m in client.get("/models").json()["models"]}
    assert {name: m["gaussians"] for name, m in models.items()} == {"izba č. 1.ply": 7, "point_cloud.ply": 9}
    model_service._found.clear()  # reštart backendu / restart of the backend
    for name, count in (("izba č. 1.ply", 7), ("point_cloud.ply", 9)):
        response = client.get(f"/models/{models[name]['id']}/{name}")
        assert response.content == ply(count=count)
        assert int(response.headers["content-length"]) == len(response.content)


def test_other_files_are_left_out(disk, monkeypatch):
    (disk / "points.ply").write_bytes(ply(["x", "y", "z"]))
    (disk / "broken.zip").write_bytes(b"PK not a zip")
    (disk / "text.ply").write_text("hello")
    (disk / "gone.ply").symlink_to(disk / "nowhere")
    for folder in (".cache", "node_modules", "projects"):
        (disk / folder).mkdir()
        (disk / folder / "scene.ply").write_bytes(ply())
    monkeypatch.setattr(project_manager, "PROJECTS_DIR", disk / "projects")
    assert client.get("/models").json()["models"] == []


def test_only_listed_files_can_be_read(disk):
    (disk / "secret.txt").write_text("secret")
    model = disk / "a.ply"
    model.write_bytes(ply())
    model_id = client.get("/models").json()["models"][0]["id"]
    assert client.get("/models/0123456789abcdef/secret.txt").status_code == 404
    # názov v adrese nevyberá súbor / the name in the address does not choose the file
    assert client.get(f"/models/{model_id}/secret.txt").content == ply()
    model.unlink()
    assert client.get(f"/models/{model_id}/a.ply").status_code == 404


def test_browser_checks_for_a_new_version_of_the_pages():
    first = client.get("/ui/models.html")
    assert first.headers["cache-control"] == "no-cache"
    again = client.get("/ui/models.html", headers={"If-None-Match": first.headers["etag"]})
    assert again.status_code == 304 and again.headers["cache-control"] == "no-cache"
