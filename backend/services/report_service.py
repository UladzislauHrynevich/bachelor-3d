"""SK: Krátka správa o hotovej rekonštrukcii načítaná z jej result.zip.

Používateľovi povie, ktoré časti natáčania COLMAP nezaradil (tieto miesta v scéne chýbajú alebo sú rozmazané a oplatí
sa ich natočiť znova), a dá čísla potrebné na porovnanie rekonštrukcií.

EN: Short report about a finished reconstruction, read from its result.zip.

Tells the user which parts of the filming COLMAP could not place (these places
are missing or blurred in the scene and are worth filming again) and gives the
numbers needed to compare reconstructions.
"""

import json
from pathlib import Path
from zipfile import ZipFile

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def read_json(archive: ZipFile, name: str) -> dict:
    return json.loads(archive.read(name)) if name in archive.namelist() else {}


def frame_times(project_directory: Path) -> dict[str, float]:
    times = {}
    for path in project_directory.glob("videos/*/frames.json"):
        for frame in json.loads(path.read_text(encoding="utf-8")):
            if frame.get("timestamp_s") is not None:
                times[frame["filename"]] = frame["timestamp_s"]
    return times


def find_gaps(names: list[str], missing: set[str],
              times: dict[str, float]) -> list[dict]:
    """Úseky susedných snímok, ktoré sa nezaregistrovali. / Runs of neighbouring images that were not registered."""
    gaps, run = [], []
    for name in [*sorted(names), None]:
        if name in missing:
            run.append(name)
        elif run:
            gaps.append({
                "first": run[0], "last": run[-1], "images": len(run),
                "start_s": times.get(run[0]), "end_s": times.get(run[-1]),
            })
            run = []
    return gaps


def build_report(project_directory: Path, archive_path: Path,
                 added_later: set[str] = frozenset()) -> dict:
    """SK: added_later sú snímky pridané do projektu až po prevzatí úlohy; rekonštrukcia ich nikdy nedostala.

    EN: added_later are images added to the project after the job was claimed; the reconstruction never got them."""
    with ZipFile(archive_path) as archive:
        colmap = read_json(archive, "colmap_run.json")
        metrics = read_json(archive, "metrics.json")
        transform = read_json(archive, "scene_transform.json")

    input_directory = project_directory / "input"
    names = [p.name for p in input_directory.glob("*")
             if p.suffix.lower() in IMAGE_SUFFIXES and p.name not in added_later]
    # SK: tréning používa len najväčší model; snímky menších modelov sú pre COLMAP registrované, ale v scéne chýbajú
    # EN: training uses the largest model only; images of the smaller models are registered for COLMAP but missing in
    # the scene
    used = {*metrics.get("train_images", []), *metrics.get("test_images", [])}
    missing = (set(names) - used if used
               else set(colmap.get("unregistered_images", [])))
    models = colmap.get("models") or []
    best = max(models, key=lambda m: m["registered_images"], default={})

    return {
        "input_images": colmap.get("input_images"),
        "registered_images": best.get("registered_images"),
        "gaps": find_gaps(names, missing, frame_times(project_directory)),
        "reprojection_error_px": best.get("mean_reprojection_error_px"),
        "train_images": metrics.get("num_train"),
        "test_images": metrics.get("num_test"),
        "resolution": metrics.get("resolution"),
        "psnr": metrics.get("psnr_test"),
        "ssim": metrics.get("ssim_test"),
        "fog_share": metrics.get("fog_share"),
        "gaussians": metrics.get("final_gaussians"),
        "colmap_time_s": (colmap.get("time_s") or {}).get("total"),
        "train_time_s": metrics.get("time_train_s"),
        "peak_vram_mb": metrics.get("peak_vram_mb"),
        "strategy": metrics.get("strategy"),
        "levelled": transform.get("levelled", False),
        "start_pose": transform.get("start_pose"),
    }
