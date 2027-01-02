"""SK: Celý systém jedným behom na jednom stroji s GPU (Kaggle "GPU T4 x2"), bez zásahu človeka.

video -> nahratie cez API -> výber snímok -> úloha -> worker (3dgs: COLMAP, tréning) -> výsledok -> stránka -> viewer

Backend beží v notebooku cez scripts/start.py s PostgreSQL, teda nie na počítači autora a bez tunela. Video sa poskladá
zo snímok skutočnej nahrávky (FRAMES_GLOB, prvých 60, jedna za sekundu originálu), lebo samotné video na Kaggli nie je.
Systém sa berie z čistého klonu (SYSTEM_DIR), tento skript ho nemení. Výstup: OUT_DIR/cyklus.json (časy, verzie, výsledok
alebo dôvod zlyhania), logy, result.zip a snímky obrazovky.

    SYSTEM_DIR=/kaggle/temp/system OUT_DIR=/kaggle/working python gpu/full_cycle.py

DRY=1 skúša to isté bez GPU: COLMAP je skutočný, tréning nahradí krátka náhrada. Nie je to dôkaz behu na GPU.

EN: The whole system in one run on one machine with a GPU (Kaggle "GPU T4 x2"), nobody steps in.

video -> upload through the API -> choice of frames -> job -> worker (3dgs: COLMAP, training) -> result -> page -> viewer

The backend runs in the notebook through scripts/start.py with PostgreSQL, so not on the author's computer and without a
tunnel. The video is put together from the frames of a real recording (FRAMES_GLOB, the first 60, one per second of the
original), because the video itself is not on Kaggle. The system comes from a clean clone (SYSTEM_DIR) that this script
does not change. Output: OUT_DIR/cyklus.json (times, versions, the result or the reason of a failure), logs, result.zip
and screenshots.

DRY=1 tries the same without a GPU: COLMAP is real, a short stand-in replaces the training. It proves no GPU run.
"""
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import httpx

SYSTEM = Path(os.environ["SYSTEM_DIR"]).resolve()
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working")).resolve()
FRAMES_GLOB = os.environ.get("FRAMES_GLOB", "/kaggle/input/**/vid_35ff98e6_f*.jpg")
DRY = os.environ.get("DRY") == "1"
WORK = Path(os.environ.get("WORK_DIR", "/kaggle/temp/cyklus"))
URL = "http://localhost:8000"
VIDEO_FRAMES, FRAME_COUNT = 60, 50
DB = "postgresql+psycopg2://bachelor3d:bachelor3d@localhost:5432/bachelor3d"
NODE = "https://nodejs.org/dist/v22.12.0/node-v22.12.0-linux-x64.tar.xz"
report = {"dry": DRY, "stages_s": {}, "started_at": datetime.now(timezone.utc).isoformat()}

# SK: iba pre DRY: worker zo systému, tréning nahradia body COLMAP zapísané ako gaussiány
# EN: only for DRY: the worker of the system, the training is replaced by COLMAP points written as gaussians
STAND_IN = '''
import json, numpy as np, pycolmap
from backend.worker import pipeline, worker
def run_training(sparse, input_directory, job_directory, densify):
    out = job_directory / "gaussian"; out.mkdir()
    points = np.array([p.xyz for p in pycolmap.Reconstruction(str(sparse)).points3D.values()], "<f4")
    names = ["x","y","z","nx","ny","nz","f_dc_0","f_dc_1","f_dc_2","opacity","scale_0","scale_1","scale_2","rot_0","rot_1","rot_2","rot_3"]
    data = np.zeros((len(points), len(names)), "<f4")
    data[:, :3], data[:, 6], data[:, 9], data[:, 10:13], data[:, 13] = points, 1, 5, -4, 1
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(points)}"] + [f"property float {n}" for n in names]
    (out / "point_cloud.ply").write_bytes(("\\n".join(head + ["end_header"]) + "\\n").encode() + data.tobytes())
    (out / "metrics.json").write_text(json.dumps({"final_gaussians": len(points), "stand_in": True}))
    return out
pipeline.run_training = run_training
worker.process_next_job()
'''


def say(text):
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {text}", flush=True)


def save():
    (OUT / "cyklus.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


class stage:
    """SK: Zmeria krok a zapíše ho aj pri chybe. EN: Times a step and records it on an error too."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        say(f"STAGE {self.name}")
        report["running"], self.start = self.name, time.monotonic()
        save()

    def __exit__(self, kind, error, trace):
        report["stages_s"][self.name] = round(time.monotonic() - self.start, 1)
        say(f"{'FAILED' if kind else 'DONE'} {self.name} {report['stages_s'][self.name]} s")
        save()


def run(command, log, **options):
    """SK: Príkaz s výstupom v logu; pri chybe vypíše jeho koniec. EN: A command with its output in a log file."""
    path = OUT / "logs" / log
    with path.open("a") as file:
        code = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT, **options).returncode
    if code:
        print(path.read_text(errors="replace")[-4000:], flush=True)
        raise RuntimeError(f"{command if isinstance(command, str) else ' '.join(map(str, command))} -> {code}")


def prepare_programs():
    missing = [name for name, program in (("postgresql", "psql"), ("ffmpeg", "ffmpeg")) if not shutil.which(program)]
    if missing:
        run(["apt-get", "update", "-q"], "apt.log")
        run(["apt-get", "install", "-yq", *missing], "apt.log", env={**os.environ, "DEBIAN_FRONTEND": "noninteractive"})
    version = subprocess.run(["node", "--version"], capture_output=True, text=True).stdout if shutil.which("node") else "v0"
    if int(version[1:].split(".")[0]) < 22 or not shutil.which("npm"):
        run(f"mkdir -p {WORK}/node && curl -fsSL {NODE} | tar xJ -C {WORK}/node --strip-components=1", "node.log", shell=True)
        os.environ["PATH"] = f"{WORK}/node/bin:{os.environ['PATH']}"
    run(["service", "postgresql", "start"], "postgres.log")
    sql = "CREATE ROLE bachelor3d LOGIN PASSWORD 'bachelor3d'; "
    run(["su", "postgres", "-c", f'psql -v ON_ERROR_STOP=1 -c "{sql}" -c "CREATE DATABASE bachelor3d OWNER bachelor3d"'],
        "postgres.log", cwd="/")


def start_system():
    # SK: Debian bez balíka python3-venv nevie vytvoriť .venv, vtedy ho pripraví virtualenv
    # EN: Debian without the package python3-venv cannot create .venv, then virtualenv prepares it
    if subprocess.run([sys.executable, "-c", "import ensurepip"], capture_output=True).returncode:
        run([sys.executable, "-m", "pip", "install", "-q", "virtualenv"], "start.log")
        run([sys.executable, "-m", "virtualenv", "-q", SYSTEM / ".venv"], "start.log")
    with (OUT / "logs" / "backend.log").open("w") as log:
        process = subprocess.Popen([sys.executable, "scripts/start.py", "--no-update", "--service"], cwd=SYSTEM,
                                   stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "DATABASE_URL": DB})
    deadline = time.monotonic() + 900
    while True:
        try:
            if httpx.get(f"{URL}/openapi.json", timeout=5).is_success:
                return process
        except httpx.HTTPError:
            pass
        if process.poll() is not None or time.monotonic() > deadline:
            raise RuntimeError("backend: " + (OUT / "logs" / "backend.log").read_text()[-3000:])
        time.sleep(1)


def make_video():
    frames = sorted(glob.glob(FRAMES_GLOB, recursive=True))[:VIDEO_FRAMES]
    assert len(frames) == VIDEO_FRAMES, f"{len(frames)} frames for {FRAMES_GLOB}"
    folder = WORK / "frames"
    folder.mkdir()
    for i, path in enumerate(frames):
        (folder / f"{i:04d}.jpg").symlink_to(path)
    video = WORK / "video.mp4"
    run(["ffmpeg", "-y", "-framerate", "10", "-i", folder / "%04d.jpg", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
         "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", video], "ffmpeg.log")
    report["video"] = {"frames": [Path(f).name for f in frames][::VIDEO_FRAMES - 1], "count": len(frames), "fps": 10,
                       "bytes": video.stat().st_size}
    return video


def call(method, path, **options):
    response = httpx.request(method, URL + path, timeout=600, **options)
    if response.is_error:
        raise RuntimeError(f"{method} {path}: {response.status_code} {response.text[:500]}")
    return response.json()


def upload(video):
    project = call("POST", "/projects")
    project = project.get("id") or project["project_id"]
    with video.open("rb") as file:
        answer = call("POST", f"/projects/{project}/video", files={"video": ("video.mp4", file, "video/mp4")},
                      data={"frame_count": str(FRAME_COUNT)})
    while True:
        state = call("GET", f"/projects/{project}/videos/{answer['video_id']}")
        if state["status"] not in {"uploaded", "extracting"}:
            break
        time.sleep(1)
    frames = call("GET", f"/projects/{project}/videos/{answer['video_id']}/frames")
    report.update(project_id=project, extraction=state["status"], extracted_frames=len(frames))
    assert len(frames) == FRAME_COUNT, state
    return project


def work(job):
    env = {**os.environ, "BACKEND_URL": URL, "WORKER_PIPELINE": "3dgs", "WORKER_WORKSPACE": str(WORK / "worker"),
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"), "PYTHONUNBUFFERED": "1"}
    command = [sys.executable, "-c", STAND_IN] if DRY else [sys.executable, "-m", "backend.worker.worker"]
    log = OUT / "logs" / "worker.log"
    with log.open("w") as file:
        process = subprocess.Popen(command, cwd=SYSTEM, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            file.write(f"{datetime.now(timezone.utc):%H:%M:%S} {line}")
            file.flush()
            print(line, end="", flush=True)
        code = process.wait()
    report["job"] = call("GET", f"/processing-jobs/{job}")
    assert code == 0 and report["job"]["status"] == "completed", report["job"]


def check_result(job):
    archive = OUT / "result.zip"
    archive.write_bytes(httpx.get(f"{URL}/processing-jobs/{job}/result", timeout=600).raise_for_status().content)
    with zipfile.ZipFile(archive) as files:
        report["result_files"] = [n for n in files.namelist() if not n.startswith("renders/")]
        metrics = json.loads(files.read("metrics.json"))
        report["colmap"] = json.loads(files.read("colmap_run.json"))
        report["levelled"] = json.loads(files.read("scene_transform.json")).get("levelled")
    report["metrics"] = {k: v for k, v in metrics.items() if k not in {"per_view", "train_images", "test_images", "eval_images"}}
    head = httpx.get(f"{URL}/processing-jobs/{job}/scene.ply", timeout=600).raise_for_status().content[:4000]
    report["scene_gaussians"] = int(head.split(b"element vertex ")[1].split()[0])
    assert report["scene_gaussians"] == metrics["final_gaussians"]
    report["page_report"] = call("GET", f"/processing-jobs/{job}/report")


def open_viewer(project, job):
    """SK: Stránka systému ponúkne odkaz „Open in viewer“, ten sa otvorí a počká sa na načítanú scénu.

    EN: The page of the system offers the link "Open in viewer"; it is opened and the scene has to load."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        run([sys.executable, "-m", "pip", "install", "-q", "playwright"], "playwright.log")
        run([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], "playwright.log")
        from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM") or None, args=[
            "--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{URL}/ui/")
        page.evaluate("([p, j]) => { localStorage.setItem('projectId', p); localStorage.setItem(`lastJob:${p}`, j); }",
                      [project, job])
        page.reload()
        link = page.locator("#job-viewer-link")
        link.wait_for(state="visible", timeout=60_000)
        page.screenshot(path=OUT / "stranka.png", full_page=True)
        address = link.get_attribute("href")
        page.goto(URL + address)
        page.wait_for_function("document.getElementById('status').textContent.includes('splats')", timeout=600_000)
        time.sleep(5 if DRY else 60)
        page.screenshot(path=OUT / "viewer.png", timeout=300_000)
        report["viewer"] = {"link": address, "status": page.locator("#status").text_content(), "errors": errors}
        browser.close()


def versions():
    import importlib.metadata as meta
    report["versions"] = {"python": platform.python_version(),
                          "system_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SYSTEM, text=True).strip(),
                          **{n: meta.version(n) for n in ("torch", "gsplat", "pycolmap", "httpx")}}
    if not DRY:
        report["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                                text=True).splitlines()


def main():
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    backend = None
    begin = time.monotonic()
    try:
        versions()
        with stage("programs"):
            prepare_programs()
        with stage("start_system"):
            backend = start_system()
        if not DRY:
            with stage("gsplat_build"):
                run([sys.executable, "gpu/smoke_test.py"], "gpu_check.log", cwd=SYSTEM, env={**os.environ, "MAX_JOBS": "4"})
        with stage("video"):
            video = make_video()
        cycle = time.monotonic()
        with stage("upload_and_frames"):
            project = upload(video)
        with stage("job"):
            job = call("POST", f"/projects/{project}/process")["job_id"]
            work(job)
        with stage("result"):
            check_result(job)
        with stage("viewer"):
            open_viewer(project, job)
        report["cycle_s"] = round(time.monotonic() - cycle, 1)
        report["ok"] = True
    except Exception as error:
        report["ok"], report["failed_stage"] = False, report.get("running")
        report["error"] = f"{type(error).__name__}: {error}"[:4000]
        traceback.print_exc()
    finally:
        report.pop("running", None)
        report["total_s"] = round(time.monotonic() - begin, 1)
        save()
        if backend:
            backend.terminate()
    print("CYCLE|" + json.dumps({k: v for k, v in report.items() if k not in {"page_report", "extraction"}}), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
