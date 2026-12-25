"""SK: scripts/start.py: kedy sa smie aktualizovať a čo zapíše --install. Skutočný git, bez systemd.

EN: scripts/start.py: when an update is allowed and what --install writes. Real git, no systemd.
"""
import subprocess

import pytest

from scripts import start


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for key in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{key}_NAME", "t")
        monkeypatch.setenv(f"GIT_{key}_EMAIL", "t@example.com")

    def git(folder, *args):
        subprocess.run(["git", "-C", str(tmp_path / folder), *args], check=True, capture_output=True)

    def commit(folder, text):
        (tmp_path / folder / "file").write_text(text)
        git(folder, "add", "file")
        git(folder, "commit", "-qm", text)

    (tmp_path / "github").mkdir()
    git("github", "init", "-q", "-b", "main")
    commit("github", "one")
    git(".", "clone", "-q", str(tmp_path / "github"), "home")
    monkeypatch.setattr(start, "ROOT", tmp_path / "home")
    return git, commit, tmp_path / "home"


def test_only_a_clean_main_is_updated(repo):
    git, commit, home = repo
    assert not start.new_version()
    commit("github", "two")
    assert start.new_version()
    (home / "file").write_text("own change")
    assert not start.new_version()
    git("home", "checkout", "-q", "file")
    git("home", "checkout", "-q", "-b", "work")
    assert not start.new_version()
    git("home", "checkout", "-q", "main")
    commit("home", "own commit")
    assert not start.new_version()


def test_rewritten_history_with_the_same_files_is_updated(repo, monkeypatch):
    git, commit, home = repo
    # SK: na GitHube má ten istý obsah iný commit, potom pribudla zmena
    # EN: on GitHub the same contents have a different commit, then a change was added
    git("github", "commit", "-q", "--amend", "-m", "rewritten")
    commit("github", "two")
    assert start.new_version()
    monkeypatch.setattr(start.os, "execv", lambda program, args: None)
    start.update()
    assert (home / "file").read_text() == "two"


@pytest.mark.parametrize("address", ["git@github.com:me/r.git", "ssh://git@github.com/me/r.git", "https://github.com/me/r.git"])
def test_service_does_not_need_an_ssh_key(monkeypatch, address):
    commands = []
    monkeypatch.setattr(start, "output", lambda *command: address)
    monkeypatch.setattr(start.subprocess, "run", lambda command, **options: commands.append(command))
    start.fetch()
    assert "https://github.com/me/r.git" in commands[0]


def test_update_takes_the_new_version_and_restarts_the_script(repo, monkeypatch):
    git, commit, home = repo
    commit("github", "two")
    restarted = []
    monkeypatch.setattr(start.os, "execv", lambda program, args: restarted.append(args))
    start.update()
    assert (home / "file").read_text() == "two" and restarted[0][-1] == "--no-update"


def test_without_a_network_the_current_version_starts(repo, tmp_path):
    (tmp_path / "github").rename(tmp_path / "gone")
    assert not start.new_version()


def test_install_writes_the_service_and_the_icon(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(start, "ROOT", tmp_path / "my 100% folder")
    commands = []
    monkeypatch.setattr(start, "run", lambda *command, **options: commands.append(command))
    start.install()
    unit, desktop = (path.read_text() for path in start.user_files())
    script = f'"{tmp_path}/my 100%% folder/scripts/start.py"'
    assert f"{script} --service\n" in unit and f"{script} --open\n" in desktop
    assert commands[-1] == ("systemctl", "--user", "enable", "--now", "bachelor3d")


def test_icon_does_not_interrupt_a_connected_notebook(monkeypatch):
    commands = []
    monkeypatch.setattr(start, "run", lambda *command, **options: commands.append(command))
    monkeypatch.setattr(start, "is_running", lambda: True)
    monkeypatch.setattr(start, "new_version", lambda: True)
    monkeypatch.setattr(start, "open_page", lambda: None)
    monkeypatch.setattr(start.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(start, "get_json", lambda path: {"state": "connected"})
    start.update_and_open()
    assert commands == []
    monkeypatch.setattr(start, "get_json", lambda path: {"state": "disconnected"})
    start.update_and_open()
    assert commands == [("systemctl", "--user", "restart", "bachelor3d")]
