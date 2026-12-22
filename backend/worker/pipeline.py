"""Skutočný spracovateľský reťazec workera: COLMAP -> tréning 3DGS -> result.zip.

Obidva kroky sa spúšťajú ako samostatné procesy z rovnakých skriptov, aké sa použili
v experimentoch (gpu/colmap_reference.py, gpu/train_3dgs.py). Výhody: rovnaký kód ako
pri meraniach, pamäť GPU sa po tréningu uvoľní a výstup každého kroku ide do logu.

Obsah result.zip:
    point_cloud.ply        natrénovaná scéna (formát INRIA) -> GET /processing-jobs/{id}/scene.ply
    metrics.json           parametre, PSNR/SSIM po testovacích pohľadoch, časy, VRAM, verzie
    renders/*.png          dvojice „fotka | render“ testovacích pohľadov
    colmap_run.json        štatistiky rekonštrukcie COLMAP (registrované snímky, body, chyba reprojekcie)
    logs/colmap.log, logs/train.log

Nastavenia (premenné prostredia): TRAIN_STEPS (predvolene 30000), TRAIN_DOWNSCALE (4).
"""
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
COLMAP_SCRIPT = REPO_ROOT / "gpu" / "colmap_reference.py"
TRAIN_SCRIPT = REPO_ROOT / "gpu" / "train_3dgs.py"


def run_command(command: list[str], log_path: Path, env: dict | None = None) -> None:
    """Spustí príkaz, výstup zapisuje do logu aj na konzolu; pri chybe vyhodí CalledProcessError."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("Running:", " ".join(map(str, command)), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, env=env)
        for line in process.stdout:
            log.write(line)
            print(line, end="", flush=True)
        code = process.wait()
    if code != 0:
        raise subprocess.CalledProcessError(code, command)


def gpu_option(command: str, old: str, new: str) -> str:
    """COLMAP 3.13 renamed SiftExtraction/SiftMatching.use_gpu to
    FeatureExtraction/FeatureMatching.use_gpu and rejects the old names."""
    # the pipeline itself uses pycolmap (gpu/colmap_reference.py); this is for COLMAP CLI calls
    result = subprocess.run(["colmap", command, "-h"], capture_output=True, text=True)
    return new if new in result.stdout + result.stderr else old


def best_model(colmap_directory: Path) -> Path:
    """Model COLMAP s najviac registrovanými snímkami (pri rozpade scény ich môže byť viac)."""
    run = json.loads((colmap_directory / "colmap_run.json").read_text())
    if not run.get("models"):
        raise RuntimeError("COLMAP nevytvoril žiadny model")
    best = max(run["models"], key=lambda m: (m["registered_images"], m["points3D"]))
    return colmap_directory / "sparse" / str(best["model"])


def run_colmap(input_directory: Path, job_directory: Path) -> Path:
    colmap_directory = job_directory / "colmap"
    run_command([sys.executable, str(COLMAP_SCRIPT), str(input_directory), str(colmap_directory)],
                job_directory / "logs" / "colmap.log")
    return colmap_directory


def run_training(sparse: Path, input_directory: Path, job_directory: Path) -> Path:
    output = job_directory / "gaussian"
    env = dict(os.environ)
    # vlastný priečinok pre narovnané snímky: train_3dgs.py ich cachuje podľa súboru DONE,
    # spoločný priečinok by pri ďalšej úlohe na tom istom stroji použil snímky z predošlej
    env["UNDISTORT_DIR"] = str(job_directory / "undistorted")
    steps = os.getenv("TRAIN_STEPS", "30000")
    downscale = os.getenv("TRAIN_DOWNSCALE", "4")
    run_command([sys.executable, str(TRAIN_SCRIPT), str(sparse), str(input_directory), str(output),
                 steps, downscale, "1"],
                job_directory / "logs" / "train.log", env=env)
    return output


def package_result(job_directory: Path, colmap_directory: Path, output: Path) -> Path:
    archive_path = job_directory / "result.zip"
    if not (output / "point_cloud.ply").is_file():
        raise RuntimeError("tréning nevytvoril point_cloud.ply")
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(output / "point_cloud.ply", "point_cloud.ply")
        archive.write(output / "metrics.json", "metrics.json")
        for render in sorted((output / "renders").glob("*.png")):
            archive.write(render, f"renders/{render.name}")
        archive.write(colmap_directory / "colmap_run.json", "colmap_run.json")
        for log in sorted((job_directory / "logs").glob("*.log")):
            archive.write(log, f"logs/{log.name}")
    return archive_path


def run_pipeline(input_directory: Path, job_directory: Path) -> Path:
    """Celý reťazec pre jednu úlohu; vráti cestu k result.zip."""
    colmap_directory = run_colmap(input_directory, job_directory)
    output = run_training(best_model(colmap_directory), input_directory, job_directory)
    return package_result(job_directory, colmap_directory, output)
