"""SK: Referenčná rekonštrukcia COLMAP (pycolmap): SIFT -> exhaustive matching -> incremental mapping.

Parametre: jedna spoločná kamera pre všetky snímky (CameraMode.SINGLE), ostatné predvolené.
Výstup v <out_dir>: database.db, sparse/<i>/ (modely), colmap_run.json (verzie, časy, štatistiky).

FEATURES (premenná prostredia): „sift“ (predvolené, všetky doterajšie série) alebo „aliked“, naučené príznaky ALIKED
s párovaním LightGlue. Dokumentácia COLMAP ich odporúča pri málo textúrovaných scénach. Balíky pycolmap z PyPI sú
zostavené bez ONNX a ALIKED nevedia, preto príznaky a párovanie robí program colmap 4.2.1 z conda-forge (premenná
COLMAP_BIN, predvolene „colmap“) a rekonštrukciu pycolmap. Modely sa stiahnu pri prvom spustení, treba internet;
s databázou SIFT sa nedajú kombinovať.

MATCH_TRIALS (premenná prostredia): najviac pokusov RANSAC pri overení jedného páru snímok, predvolene 10000 ako
v COLMAP. Páry, ktoré nevidia to isté miesto, minú všetky pokusy, a overenie beží na procesore. Menej pokusov skráti
párovanie, ale stratí niekoľko párov na hranici prijatia. Série v práci bežali s predvolenou hodnotou.

Použitie:
    pip install pycolmap
    python gpu/colmap_reference.py <images_dir> <out_dir> [num_threads]

    # aliked, NVIDIA GPU
    CONDA_OVERRIDE_CUDA=12.9 micromamba create -p <env> -c conda-forge "colmap=4.2.1=cuda_129lgpl*" "onnxruntime-cpp=*=*cuda*"
    FEATURES=aliked COLMAP_BIN=<env>/bin/colmap python gpu/colmap_reference.py <images_dir> <out_dir>

EN: Reference COLMAP reconstruction (pycolmap): SIFT -> exhaustive matching -> incremental mapping.

Parameters: one shared camera for all images (CameraMode.SINGLE), everything else at the defaults. Output in
<out_dir>: database.db, sparse/<i>/ (models), colmap_run.json (versions, times, statistics).

FEATURES (environment variable): "sift" (default, all series so far) or "aliked", the learned ALIKED features matched
with LightGlue. The COLMAP documentation recommends them for scenes with little texture. The pycolmap packages on
PyPI are built without ONNX and cannot run ALIKED, so the colmap 4.2.1 program from conda-forge (variable COLMAP_BIN,
"colmap" by default) does the features and matching, and pycolmap does the reconstruction. The models are downloaded
on the first run, which needs internet access; they cannot be combined with a SIFT database.

MATCH_TRIALS (environment variable): the most RANSAC trials for the check of one image pair, 10000 by default as in
COLMAP. Pairs that do not see the same place use up all trials, and the check runs on the processor. Fewer trials
shorten the matching but lose a few pairs at the edge of acceptance. The series in the thesis used the default.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pycolmap

MIN_SHARED = 30  # ako v coverage.py / as in coverage.py


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, round(time.perf_counter() - t0, 1)


def colmap_program():
    """Program colmap s ALIKED: cesta a riadok s verziou. / The colmap program with ALIKED: path and version line."""
    name = os.environ.get("COLMAP_BIN") or "colmap"
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"FEATURES=aliked potrebuje colmap 4.2.1 z conda-forge, program „{name}“ sa nenašiel (COLMAP_BIN)")
    text = subprocess.run([path, "help"], capture_output=True, text=True).stdout
    return path, next((line for line in text.splitlines() if line.startswith("COLMAP ")), "")


def aliked_commands(program, database, image_dir, mask_dir=None, num_threads=-1, use_gpu=True):
    """Príkazy pre príznaky a párovanie. / Commands for the features and the matching."""
    gpu = str(int(use_gpu))
    extract = [program, "feature_extractor", "--database_path", str(database), "--image_path", str(image_dir),
               "--ImageReader.single_camera", "1", "--FeatureExtraction.type", "ALIKED_N16ROT",
               "--FeatureExtraction.use_gpu", gpu, "--FeatureExtraction.num_threads", str(num_threads)]
    if mask_dir:
        extract += ["--ImageReader.mask_path", str(mask_dir)]
    match = [program, "exhaustive_matcher", "--database_path", str(database),
             "--FeatureMatching.type", "ALIKED_LIGHTGLUE", "--FeatureMatching.use_gpu", gpu]
    return extract, match


def extract_and_match(features, database, image_dir, mask_dir=None, num_threads=-1):
    """SK: Zapíše príznaky a páry do databázy, vráti časy a použité nastavenia.

    EN: Writes the features and matches to the database, returns the times and the settings used."""
    if features == "aliked":
        program, version = colmap_program()
        commands = aliked_commands(program, database, image_dir, mask_dir, num_threads, "without GPU" not in version)
        times = [timed(subprocess.run, command, check=True)[1] for command in commands]
        return *times, {"program": version, "commands": [command[1:] for command in commands]}
    if features != "sift":
        raise ValueError(f"FEATURES: sift alebo aliked, nie {features}")
    extraction, reader = pycolmap.FeatureExtractionOptions(num_threads=num_threads), pycolmap.ImageReaderOptions()
    if mask_dir:
        reader.mask_path = str(mask_dir)
    _, t_extract = timed(pycolmap.extract_features, database, image_dir, camera_mode=pycolmap.CameraMode.SINGLE,
                         reader_options=reader, extraction_options=extraction)
    verification = pycolmap.TwoViewGeometryOptions()
    if os.environ.get("MATCH_TRIALS"):
        verification.ransac.max_num_trials = int(os.environ["MATCH_TRIALS"])
    _, t_match = timed(pycolmap.match_exhaustive, database, matching_options=pycolmap.FeatureMatchingOptions(),
                       verification_options=verification)
    return t_extract, t_match, {**extraction.todict(), "match_trials": verification.ransac.max_num_trials}


def scene_neighbours(rec):
    """SK: Koľko iných snímok vidí to isté miesto (aspoň MIN_SHARED spoločných bodov): názov snímky -> počet.

    EN: How many other images see the same place (at least MIN_SHARED points in common): image name -> count."""
    shared = {image_id: Counter() for image_id in rec.images}
    for point in rec.points3D.values():
        seen_by = {element.image_id for element in point.track.elements}
        for image_id in seen_by:
            shared[image_id].update(seen_by)
    return {rec.images[i].name: sum(count >= MIN_SHARED for other, count in c.items() if other != i)
            for i, c in sorted(shared.items(), key=lambda item: rec.images[item[0]].name)}


def main(image_dir: Path, out_dir: Path, num_threads: int = -1):
    out_dir.mkdir(parents=True, exist_ok=True)
    database = out_dir / "database.db"
    sparse = out_dir / "sparse"
    sparse.mkdir(exist_ok=True)
    assert not database.exists(), f"{database} už existuje, použi prázdny výstupný priečinok"
    images = sorted(p.name for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    # SK: počet vlákien neovplyvňuje výsledok, iba rýchlosť a RAM (12 vlákien x plné rozlíšenie ~10 GB)
    # EN: the number of threads does not affect the result, only speed and RAM (12 threads x full resolution ~10 GB)
    features = os.environ.get("FEATURES") or "sift"
    t_extract, t_match, extraction = extract_and_match(features, database, image_dir, num_threads=num_threads)
    models, t_map = timed(pycolmap.incremental_mapping, database, image_dir, sparse)

    stats = []
    registered = set()
    for idx, rec in models.items():
        rec.write(sparse / str(idx))
        names = {img.name for img in rec.images.values()}
        registered |= names
        stats.append({
            "model": idx,
            "registered_images": len(names),
            "points3D": rec.num_points3D(),
            "mean_reprojection_error_px": round(rec.compute_mean_reprojection_error(), 4),
            "cameras": len(rec.cameras),
            "neighbours": scene_neighbours(rec),
        })
        print(rec.summary())

    result = {
        "python": platform.python_version(),
        "pycolmap": pycolmap.__version__,
        "colmap": getattr(pycolmap, "COLMAP_version", "unknown"),
        "image_dir": str(image_dir),
        "input_images": len(images),
        "camera_mode": "SINGLE",
        "features": features,
        "other_parameters": "defaults",
        "match_trials": extraction.pop("match_trials", None),
        "extraction_options": extraction,
        "time_s": {"extract": t_extract, "match": t_match, "map": t_map,
                   "total": round(t_extract + t_match + t_map, 1)},
        "num_models": len(models),
        "models": stats,
        "unregistered_images": sorted(set(images) - registered),
    }
    (out_dir / "colmap_run.json").write_text(json.dumps(result, indent=2, default=str))
    # SK: počty susedov sú len v súbore, v logu by mali stovky riadkov
    # EN: the neighbour counts are only in the file, they would take hundreds of lines in the log
    models_log = [{key: value for key, value in model.items() if key != "neighbours"} for model in stats]
    print(json.dumps({**result, "models": models_log}, indent=2, default=str))
    assert models, "COLMAP nevytvoril žiadny model"


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else -1)
