"""SK: Spustí celý systém jedným príkazom: aktualizácia, závislosti, databáza, viewer, backend.

    python scripts/start.py              pripraví všetko, spustí backend a otvorí stránku
    python scripts/start.py --install    raz: odteraz sa spúšťa sám po prihlásení (systemd) a pribudne ikona v ponuke
    python scripts/start.py --uninstall  zruší automatické spúšťanie a ikonu, dáta nechá

Po --install stačí odkaz http://localhost:8000/. Ikona „Bachelor 3D“ pred otvorením stiahne novú verziu z GitHubu.
Aktualizuje sa iba čistá vetva main; vlastné zmeny a iné vetvy sa nedotknú. Iba štandardná knižnica.

EN: Starts the whole system with one command: update, dependencies, database, viewer, backend.

    python scripts/start.py              prepares everything, starts the backend and opens the page
    python scripts/start.py --install    once: from now on it starts by itself after login (systemd) and gets a menu icon
    python scripts/start.py --uninstall  removes the automatic start and the icon, keeps the data

After --install the link http://localhost:8000/ is enough. The icon "Bachelor 3D" first gets a new version from GitHub.
Only a clean branch main is updated; own changes and other branches are left alone. Standard library only.
"""
import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv" / "bin" / "python"
# SK: systémový Python, nie ten z .venv: adresa /usr/bin/python3 platí aj po prechode systému na nový Python
# EN: the system Python, not the one in .venv: the path /usr/bin/python3 stays valid after the system moves to a new Python
SYSTEM_PYTHON = Path(sys.base_prefix) / "bin" / "python3"
PORT = 8000
URL = f"http://localhost:{PORT}/"
SERVICE = "bachelor3d"
MIN_PYTHON = (3, 13)


def say(text):
    print(f"[bachelor-3d] {text}", flush=True)


def run(*command, cwd=None, **options):
    return subprocess.run([str(part) for part in command], cwd=cwd or ROOT, check=True, **options)


def output(*command, timeout=60):
    return subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True, timeout=timeout).stdout.strip()


def digest(paths, extra=""):
    result = hashlib.sha256(extra.encode())
    for path in sorted(paths):
        result.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes() + b"\0")
    return result.hexdigest()


def is_done(marker, value):
    return marker.is_file() and marker.read_text() == value


# ---------- kroky prípravy / preparation steps ----------

def check_programs():
    if sys.version_info < MIN_PYTHON:
        sys.exit("Python 3.13 or newer is needed.")
    missing = [name for name in ("git", "ffmpeg", "ffprobe") if not shutil.which(name)]
    if missing:
        sys.exit(f"Missing programs: {', '.join(missing)}. Arch Linux: sudo pacman -S git ffmpeg")


def fetch():
    """SK: Stiahne main cez HTTPS aj pri adrese git@github.com: služba nemá prístup k SSH kľúču s heslom.

    EN: Gets main over HTTPS even with a git@github.com address: the service cannot use an SSH key with a passphrase.
    """
    address = re.sub(r"^(ssh://)?git@github\.com[:/]", "https://github.com/", output("git", "remote", "get-url", "origin"))
    # SK: bez terminálu sa git nesmie pýtať na heslo
    # EN: without a terminal git must not ask for a password
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    subprocess.run(["git", "fetch", "-q", address, "+main:refs/remotes/origin/main"],
                   cwd=ROOT, check=True, timeout=60, env=env)


def own_commits():
    """SK: Má miestny main obsah, ktorý na GitHube nikdy nebol? Prepísaná história s rovnakými súbormi sa nepočíta.

    EN: Does the local main have contents that were never on GitHub? A rewritten history with the same files does not
    count.
    """
    if output("git", "rev-list", "--count", "origin/main..HEAD") == "0":
        return False
    return output("git", "rev-parse", "HEAD^{tree}") not in output("git", "log", "--format=%T", "origin/main").split()


def new_version():
    """SK: Je na GitHube novšia verzia, ktorú možno bezpečne prevziať?

    EN: Is there a newer version on GitHub that can be taken safely?
    """
    try:
        if output("git", "branch", "--show-current") != "main":
            say("Not updated: the current branch is not main.")
            return False
        fetch()
        if output("git", "rev-list", "--count", "HEAD..origin/main") == "0":
            return False
        if output("git", "status", "--porcelain", "--untracked-files=no"):
            say("Not updated: there are uncommitted changes.")
            return False
        if own_commits():
            say("Not updated: main has own commits that are not on GitHub.")
            return False
        return True
    except (subprocess.SubprocessError, OSError) as error:
        say(f"Not updated, starting the current version ({error}).")
        return False


def update():
    if not new_version():
        return
    try:
        # SK: --keep odmietne prepísať necommitnuté zmeny; vlastné commity vylúčil new_version()
        # EN: --keep refuses to overwrite uncommitted changes; new_version() has ruled out own commits
        run("git", "reset", "-q", "--keep", "origin/main")
    except subprocess.CalledProcessError as error:
        say(f"Not updated, starting the current version ({error}).")
        return
    say(f"Updated to {output('git', 'log', '-1', '--format=%h %s')}")
    # SK: zvyšok už má urobiť nová verzia tohto skriptu
    # EN: the rest is done by the new version of this script
    os.execv(sys.executable, [sys.executable, *sys.argv, "--no-update"])


def install_packages():
    if not PYTHON.exists():
        say("Creating .venv")
        run(SYSTEM_PYTHON, "-m", "venv", "--clear", ROOT / ".venv")
    # SK: po prechode systému na nový Python je .venv prázdne, preto je v odtlačku aj verzia
    # EN: after the system moves to a new Python, .venv is empty, so the version is part of the digest
    version = output(str(PYTHON), "-c", "import sys; print(sys.version_info[:2])")
    marker, value = ROOT / ".venv" / "bachelor3d-installed", digest([ROOT / "requirements.txt"], version)
    if not is_done(marker, value):
        say("Installing Python packages")
        run(PYTHON, "-m", "pip", "install", "-q", "-r", "requirements.txt")
        marker.write_text(value)


def create_database():
    env_file = ROOT / ".env"
    if env_file.exists() or os.getenv("DATABASE_URL"):
        return
    if not sys.stdin.isatty():
        sys.exit("There is no .env file. Run once in a terminal: python scripts/start.py")
    say("Creating the PostgreSQL user and database bachelor3d (sudo may ask for your password)")
    password = secrets.token_hex(16)
    exists = subprocess.run(
        ["sudo", "-u", "postgres", "psql", "-tAc",
         "SELECT 1 FROM pg_roles WHERE rolname = 'bachelor3d' UNION SELECT 1 FROM pg_database WHERE datname = 'bachelor3d'"],
        cwd="/", capture_output=True, text=True)
    if exists.returncode:
        sys.exit(f"{exists.stderr.strip()}\nPostgreSQL does not answer. How to install and start it: README.md")
    if exists.stdout.strip():
        sys.exit("The user or database bachelor3d already exists. Copy .env.example to .env and enter its password there.")
    # SK: heslo ide cez vstup, aby ho nebolo vidieť v zozname procesov
    # EN: the password goes through the input so that the process list does not show it
    sql = f"CREATE ROLE bachelor3d LOGIN PASSWORD '{password}';\nCREATE DATABASE bachelor3d OWNER bachelor3d;\n"
    run("sudo", "-u", "postgres", "psql", "-q", "-v", "ON_ERROR_STOP=1", cwd="/", input=sql, text=True)
    env_file.touch(mode=0o600)
    env_file.write_text(f"DATABASE_URL=postgresql+psycopg2://bachelor3d:{password}@localhost:5432/bachelor3d\n")


def build_viewer():
    viewer = ROOT / "viewer"
    if not shutil.which("npm"):
        say("Node.js is missing, the button “Open in viewer” will not work. Arch Linux: sudo pacman -S nodejs npm")
        return
    sources = [path for path in viewer.rglob("*")
               if path.is_file() and path.relative_to(viewer).parts[0] not in {"node_modules", "dist"}]
    # SK: značka je v node_modules, lebo build vyprázdni dist
    # EN: the marker is in node_modules because the build empties dist
    marker, value = viewer / "node_modules" / ".bachelor3d-built", digest(sources)
    if is_done(marker, value) and (viewer / "dist" / "index.html").is_file():
        return
    say("Building the viewer")
    try:
        run("npm", "ci", "--no-audit", "--no-fund", "--loglevel=error", cwd=viewer)
        run("npm", "run", "--silent", "build", cwd=viewer)
        marker.write_text(value)
    except subprocess.CalledProcessError as error:
        say(f"The viewer was not built ({error}), the rest works.")


def migrate():
    try:
        run(PYTHON, "-m", "alembic", "upgrade", "head")
    except subprocess.CalledProcessError:
        sys.exit("The database does not answer or .env is wrong. Is PostgreSQL running? sudo systemctl start postgresql")


# ---------- beh / running ----------

def get_json(path):
    try:
        with urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=3) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


def is_running():
    return "/processing-jobs/claim" in (get_json("/openapi.json") or {}).get("paths", {})


def open_page(wait_s=600):
    deadline = time.monotonic() + wait_s
    while not is_running():
        if time.monotonic() > deadline:
            text = f"The backend did not start. Reason: journalctl --user -u {SERVICE} -n 50"
            # po kliknutí na ikonu terminál nevidno / after a click on the icon there is no terminal
            if shutil.which("notify-send"):
                subprocess.run(["notify-send", "Bachelor 3D", text], check=False)
            sys.exit(text)
        time.sleep(0.5)
    if shutil.which("xdg-open"):
        subprocess.run(["xdg-open", URL], check=False)
    say(f"Open {URL}")


def update_and_open():
    """SK: Ikona v ponuke. Kým je pripojený GPU notebook, nereštartuje: prerušila by úlohu.

    EN: The menu icon. While a GPU notebook is connected it does not restart: that would interrupt the job.
    """
    gpu = (get_json("/gpu/connection") or {}).get("state", "disconnected")
    if not is_running() or (gpu == "disconnected" and new_version()):
        run("systemctl", "--user", "restart", SERVICE)
        time.sleep(1)
    open_page()


def user_files():
    config = Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config")
    data = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return config / "systemd" / "user" / f"{SERVICE}.service", data / "applications" / f"{SERVICE}.desktop"


def quote(value):
    # SK: úvodzovky a % majú v súboroch systemd a .desktop zvláštny význam
    # EN: quotes and % have a special meaning in systemd and .desktop files
    if re.search(r'["\\`$\n]', str(value)):
        sys.exit(f"Move the repository to a folder without special characters: {value}")
    return '"' + str(value).replace("%", "%%") + '"'


def install():
    unit, desktop = user_files()
    script = quote(ROOT / "scripts" / "start.py")
    for path in (unit, desktop):
        path.parent.mkdir(parents=True, exist_ok=True)
    # SK: PATH z terminálu, aby služba našla aj npm nainštalované cez nvm
    # EN: PATH of the terminal, so that the service also finds npm installed through nvm
    unit.write_text(f"""[Unit]
Description=Bachelor 3D
StartLimitIntervalSec=0

[Service]
ExecStart={quote(SYSTEM_PYTHON)} {script} --service
Environment={quote("PATH=" + os.environ["PATH"])}
Restart=on-failure
RestartSec=10

[Install]
WantedBy=default.target
""")
    desktop.write_text(f"""[Desktop Entry]
Type=Application
Name=Bachelor 3D
Comment=3D reconstruction from images and video
Exec={quote(SYSTEM_PYTHON)} {script} --open
Icon=applications-graphics
Terminal=false
Categories=Graphics;
""")
    run("systemctl", "--user", "daemon-reload")
    run("systemctl", "--user", "enable", "--now", SERVICE)
    say(f"Installed. From now on just open {URL} or the icon “Bachelor 3D” in the menu.")


def uninstall():
    subprocess.run(["systemctl", "--user", "disable", "--now", SERVICE], check=False)
    for path in user_files():
        path.unlink(missing_ok=True)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    say("The automatic start and the icon are removed. Projects and the database stay.")


def main():
    parser = argparse.ArgumentParser(description="Starts bachelor-3d with everything it needs.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--install", action="store_true", help="start automatically after login, add a menu icon")
    mode.add_argument("--uninstall", action="store_true", help="remove the automatic start and the icon")
    mode.add_argument("--open", action="store_true", help="used by the icon: update, then open the page")
    mode.add_argument("--service", action="store_true", help="used by systemd: do not open the page")
    parser.add_argument("--no-update", action="store_true", help="do not look for a new version on GitHub")
    args = parser.parse_args()

    if args.uninstall:
        return uninstall()
    if args.open:
        return update_and_open()
    if is_running():
        if args.install:
            sys.exit("The backend is already running. Stop it first (Ctrl+C in its terminal), then repeat --install.")
        say("Already running.")
        return open_page()

    check_programs()
    if not args.no_update:
        update()
    install_packages()
    create_database()
    build_viewer()
    migrate()
    if args.install:
        install()
        return open_page()
    if not args.service:
        # SK: stránku otvorí druhý proces, tento sa zmení na backend
        # EN: a second process opens the page, this one becomes the backend
        if os.fork() == 0:
            open_page(wait_s=60)
            os._exit(0)
    # SK: /tmp je na Arch Linuxe v pamäti RAM; nahrávané video (do 2 GB) a vstupný ZIP patria na disk
    # EN: /tmp on Arch Linux is in RAM; an uploaded video (up to 2 GB) and the input ZIP belong on the disk
    if os.access("/var/tmp", os.W_OK):
        os.environ.setdefault("TMPDIR", "/var/tmp")
    os.chdir(ROOT)
    os.execv(PYTHON, [str(PYTHON), "-m", "uvicorn", "backend.main:app", "--port", str(PORT)])


if __name__ == "__main__":
    main()
