"""SK: Skutočný spracovateľský reťazec workera: COLMAP -> tréning 3DGS -> result.zip.

Obidva kroky sa spúšťajú ako samostatné procesy z rovnakých skriptov, aké sa použili
v experimentoch (gpu/colmap_reference.py, gpu/train_3dgs.py). Výhody: rovnaký kód ako
pri meraniach, pamäť GPU sa po tréningu uvoľní a výstup každého kroku ide do logu.

Obsah result.zip:
    point_cloud.ply        natrénovaná scéna (formát INRIA) -> GET /processing-jobs/{id}/scene.ply
    metrics.json           parametre, PSNR/SSIM po testovacích pohľadoch, časy, VRAM, verzie
    renders/*.png          dvojice „fotka | render“ testovacích pohľadov
    colmap_run.json        štatistiky rekonštrukcie COLMAP (registrované snímky, body, chyba reprojekcie)
    scene_transform.json   otočenie scény oproti pózam COLMAP a či sa podarilo
    logs/colmap.log, logs/train.log

Nastavenia (premenné prostredia):
    TRAIN_STEPS       predvolene 30000
    TRAIN_DOWNSCALE   predvolene „auto“: dlhšia strana snímky okolo 1000 px (1080p -> 2, 4K -> 4)
    STRATEGY          predvolene {"grow_grad2d": 0.0004}: na izbe +1,18 dB oproti nastaveniam gsplat a model menší
                      2,4-krát (séria X, jeden seed), na South Building bez významného rozdielu kvality (séria G)
    LEVEL_SCENE       predvolene 1: scéna sa otočí tak, aby zvislica smerovala nahor (COLMAP volí osi ľubovoľne).
                      Metriky sa počítajú pred otočením; otočenie je v scene_transform.json
FEATURES, DENSIFY, OPACITY_REG a ďalšie voľby skriptov v gpu/ sa odovzdajú bez zmeny.

Používateľ môže pri spustení úlohy vybrať MCMC (densify="mcmc"), najviac 1,5 milióna gaussiánov. Na izbe malo PSNR
o 0,8 až 2,6 dB vyššie než prah 0.0004 pri 228 až 50 snímkach (séria U, dva seedy). Na South Building sa PSNR významne
nezmenilo (séria S), preto to nie je predvolené nastavenie.

EN: The real processing pipeline of the worker: COLMAP -> 3DGS training -> result.zip.

Both steps run as separate processes from the same scripts that were used in the experiments. Advantages: the same
code as in the measurements, GPU memory is freed after training and the output of each step goes to a log.

Contents of result.zip:
    point_cloud.ply        trained scene (INRIA format) -> GET /processing-jobs/{id}/scene.ply
    metrics.json           parameters, PSNR/SSIM per test view, times, VRAM, versions
    renders/*.png          "photo | render" pairs of the test views
    colmap_run.json        COLMAP reconstruction statistics (registered images, points, reprojection error)
    scene_transform.json   rotation of the scene relative to the COLMAP poses and whether it succeeded
    logs/*.log             output of COLMAP and of the training

Settings (environment variables):
    TRAIN_STEPS       30000 by default
    TRAIN_DOWNSCALE   "auto" by default: long side of an image around 1000 px (1080p -> 2, 4K -> 4)
    STRATEGY          {"grow_grad2d": 0.0004} by default: in the room +1.18 dB over the gsplat settings and a model
                      2.4 times smaller (series X, one seed), no significant quality difference on South Building
                      (series G)
    LEVEL_SCENE       1 by default: the scene is rotated so that the vertical points up (COLMAP picks its axes
                      arbitrarily). Metrics are computed before the rotation, which is stored in scene_transform.json

FEATURES, DENSIFY, OPACITY_REG and the other options of the gpu/ scripts are passed on unchanged.

The user can choose MCMC when starting a job (densify="mcmc"), at most 1.5 million gaussians. In the room its PSNR was
0.8 to 2.6 dB higher than with the threshold 0.0004 at 228 to 50 images (series U, two seeds). On South Building PSNR
did not change significantly (series S), so it is not the default.
"""
import json
import os
import subprocess
import sys
import zipfile
from collections import deque
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
COLMAP_SCRIPT = REPO_ROOT / "gpu" / "colmap_reference.py"
TRAIN_SCRIPT = REPO_ROOT / "gpu" / "train_3dgs.py"
LEVEL_SCRIPT = REPO_ROOT / "gpu" / "room_level.py"
STRATEGY = '{"grow_grad2d": 0.0004}'
MCMC_STRATEGY = '{"cap_max": 1500000}'
LONG_SIDE = 1000


def run_command(command: list[str], log_path: Path, env: dict | None = None) -> None:
    """SK: Spustí príkaz, výstup zapisuje do logu aj na konzolu; pri chybe vyhodí CalledProcessError s koncom výstupu.

    EN: Runs a command, writes the output to a log and the console; raises CalledProcessError with the end of the output
    on failure.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("Running:", " ".join(map(str, command)), flush=True)
    tail = deque(maxlen=40)
    # SK: log aj výstup skriptu po riadkoch, aby bol postup viditeľný počas behu, nielen po ňom
    # EN: the log and the script's output line by line, so that the progress is visible during the run, not only after it
    env = {**(os.environ if env is None else env), "PYTHONUNBUFFERED": "1"}
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, env=env)
        for line in process.stdout:
            log.write(line)
            tail.append(line)
            print(line, end="", flush=True)
        code = process.wait()
    if code != 0:
        raise subprocess.CalledProcessError(code, command, output="".join(tail))


def best_model(colmap_directory: Path) -> Path:
    """SK: Model COLMAP s najviac registrovanými snímkami (pri rozpade scény ich môže byť viac).

    EN: The COLMAP model with the most registered images (there can be several if the scene falls apart).
    """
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


def downscale_for(input_directory: Path) -> int:
    """SK: Celočíselné zmenšenie, po ktorom má dlhšia strana prvej snímky približne LONG_SIDE px.

    EN: Integer downscale after which the long side of the first image is about LONG_SIDE px."""
    first = min(p for p in input_directory.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    with Image.open(first) as image:
        return max(1, int(max(image.size) / LONG_SIDE + 0.5))


def run_training(sparse: Path, input_directory: Path, job_directory: Path, densify: str = "default") -> Path:
    output = job_directory / "gaussian"
    env = dict(os.environ)
    # SK: vlastný priečinok pre narovnané snímky: train_3dgs.py ich cachuje podľa súboru DONE,
    # spoločný priečinok by pri ďalšej úlohe na tom istom stroji použil snímky z predošlej
    # EN: own folder for the undistorted images: train_3dgs.py caches them by the file DONE; with a shared folder the
    # next job on the same machine would use the images of the previous one
    env["UNDISTORT_DIR"] = str(job_directory / "undistorted")
    steps = os.getenv("TRAIN_STEPS", "30000")
    downscale = os.getenv("TRAIN_DOWNSCALE", "auto")
    if downscale == "auto":
        downscale = str(downscale_for(input_directory))
    if densify == "mcmc":
        # SK: STRATEGY nastavené na workeri pre inú metódu MCMC nepozná
        # EN: MCMC does not know a STRATEGY that was set on the worker for another method
        if env.get("DENSIFY") != "mcmc":
            env.pop("STRATEGY", None)
        env["DENSIFY"] = "mcmc"
        env.setdefault("STRATEGY", MCMC_STRATEGY)
    # grow_grad2d pozná len predvolená stratégia / only the default strategy knows grow_grad2d
    elif (env.get("DENSIFY") or "default") == "default":
        env.setdefault("STRATEGY", STRATEGY)
    run_command([sys.executable, str(TRAIN_SCRIPT), str(sparse), str(input_directory), str(output),
                 steps, downscale, "1"],
                job_directory / "logs" / "train.log", env=env)
    return output


def level_scene(sparse: Path, output: Path, job_directory: Path) -> None:
    """SK: Otočí scénu do zvislej polohy. Je to len pomoc pri prezeraní, preto chyba nezruší hotový tréning.

    EN: Rotates the scene upright. It only helps viewing, so an error does not discard the finished training."""
    scene, levelled = output / "point_cloud.ply", output / "levelled.ply"
    transform = output / "scene_transform.json"
    try:
        run_command([sys.executable, str(LEVEL_SCRIPT), str(sparse), str(scene), str(levelled), str(transform)],
                    job_directory / "logs" / "level.log")
        levelled.replace(scene)
    except (subprocess.CalledProcessError, OSError) as error:
        levelled.unlink(missing_ok=True)
        transform.write_text(json.dumps({"levelled": False, "error": str(error)}))
        print("Scene not levelled:", error, flush=True)


def package_result(job_directory: Path, colmap_directory: Path, output: Path) -> Path:
    archive_path = job_directory / "result.zip"
    if not (output / "point_cloud.ply").is_file():
        raise RuntimeError("tréning nevytvoril point_cloud.ply")
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(output / "point_cloud.ply", "point_cloud.ply")
        archive.write(output / "metrics.json", "metrics.json")
        for render in sorted((output / "renders").glob("*.png")):
            archive.write(render, f"renders/{render.name}")
        if (output / "scene_transform.json").is_file():
            archive.write(output / "scene_transform.json", "scene_transform.json")
        archive.write(colmap_directory / "colmap_run.json", "colmap_run.json")
        for log in sorted((job_directory / "logs").glob("*.log")):
            archive.write(log, f"logs/{log.name}")
    return archive_path


def run_pipeline(input_directory: Path, job_directory: Path, densify: str = "default") -> Path:
    """SK: Celý reťazec pre jednu úlohu; vráti cestu k result.zip.

    EN: The whole pipeline for one job; returns the path to result.zip.
    """
    colmap_directory = run_colmap(input_directory, job_directory)
    sparse = best_model(colmap_directory)
    output = run_training(sparse, input_directory, job_directory, densify)
    if os.getenv("LEVEL_SCENE", "1") == "1" and (output / "point_cloud.ply").is_file():
        level_scene(sparse, output, job_directory)
    return package_result(job_directory, colmap_directory, output)
