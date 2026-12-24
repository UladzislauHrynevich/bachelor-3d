from io import BytesIO
from types import SimpleNamespace

import backend.project_manager as project_manager
from gpu.splits import make_splits


def upload(name):
    return SimpleNamespace(filename=name, file=BytesIO(b"x"))


def test_stored_names_keep_capture_order(tmp_path, monkeypatch):
    monkeypatch.setattr(project_manager, "get_project_directory", lambda _: tmp_path)
    (tmp_path / "input").mkdir()
    names = [f"P{1180141 + i}.JPG" for i in range(40)]
    stored = [project_manager.add_image("p", upload(n)).name for n in names]
    assert stored == sorted(stored)
    # SK: každá 8. snímka v poradí snímania je stále testovací pohľad
    # EN: every 8th image of the capture sequence is still the test view
    assert make_splits(stored)["test"] == stored[::8]


def test_stored_name_is_safe_and_unique(tmp_path, monkeypatch):
    monkeypatch.setattr(project_manager, "get_project_directory", lambda _: tmp_path)
    (tmp_path / "input").mkdir()
    first = project_manager.add_image("p", upload("../../a b.jpg"))
    second = project_manager.add_image("p", upload("../../a b.jpg"))
    assert first.parent == second.parent == tmp_path / "input"
    assert first != second
    assert " " not in first.name

