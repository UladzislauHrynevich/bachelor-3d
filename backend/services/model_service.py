"""SK: Modely 3DGS, ktoré už sú na disku tohto počítača (napr. stiahnuté z Kagglu), aj vnútri ZIP archívov.

Prehľadáva sa domovský priečinok alebo priečinky z premennej MODELS_DIRS (oddelené dvojbodkou). Súbor PLY sa uzná
iba podľa hlavičky, preto sa v zozname neobjavia obyčajné mračná bodov. Poslať sa dá len súbor z posledného zoznamu.

EN: 3DGS models that are already on the disk of this computer (e.g. downloaded from Kaggle), also inside ZIP archives.

The home folder is searched, or the folders in the variable MODELS_DIRS (separated by a colon). A PLY file is accepted
only by its header, so ordinary point clouds are not listed. Only a file from the last list can be sent.
"""
import hashlib
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from backend import project_manager

HEADER_BYTES = 64 * 1024
MAX_DEPTH = 8
SKIPPED = {"node_modules", "__pycache__", "site-packages", "venv"}
_lock = threading.Lock()
_found: dict[str, "Model"] = {}


@dataclass(frozen=True)
class Model:
    path: Path
    member: str | None  # názov v ZIP archíve / name inside the ZIP archive
    gaussians: int
    size_bytes: int
    modified: float

    @property
    def id(self) -> str:
        return hashlib.sha256(f"{self.path}\0{self.member or ''}".encode(errors="surrogateescape")).hexdigest()[:16]

    @property
    def name(self) -> str:
        return Path(self.member or self.path).name


def count_gaussians(header: bytes) -> int | None:
    """SK: Počet splatov, ak je to binárne PLY s vlastnosťami 3DGS, inak None.

    EN: Number of splats if this is a binary PLY with 3DGS properties, otherwise None."""
    head, end, _ = header.partition(b"end_header")
    vertices = re.search(rb"^element vertex (\d+)\s*$", head, re.MULTILINE)
    needed = (b"format binary_little_endian", b" f_dc_0", b" opacity", b" scale_0", b" rot_0")
    if not (header.startswith(b"ply") and end and vertices and all(text in head for text in needed)):
        return None
    return int(vertices[1])


def _read_ply(path: Path) -> list[Model]:
    with path.open("rb") as file:
        count = count_gaussians(file.read(HEADER_BYTES))
    stat = path.stat()
    return [] if count is None else [Model(path, None, count, stat.st_size, stat.st_mtime)]


def _read_zip(path: Path) -> list[Model]:
    models = []
    with ZipFile(path) as archive:
        for info in archive.infolist():
            if not info.filename.lower().endswith(".ply") or info.flag_bits & 1:  # 1 = zašifrované / encrypted
                continue
            with archive.open(info) as file:
                count = count_gaussians(file.read(HEADER_BYTES))
            if count is not None:
                models.append(Model(path, info.filename, count, info.file_size, path.stat().st_mtime))
    return models


def search_directories() -> list[Path]:
    configured = os.getenv("MODELS_DIRS")
    if configured:
        return [Path(part).expanduser().resolve() for part in configured.split(":") if part]
    return [Path.home().resolve()]


def find_models() -> list[Model]:
    # SK: výsledky vlastných úloh majú stránku „Compare reconstructions“
    # EN: results of own jobs have the page "Compare reconstructions"
    projects = project_manager.PROJECTS_DIR.resolve()
    models = {}
    for root in search_directories():
        for folder, directories, files in os.walk(root):
            here = Path(folder)
            deep = len(here.relative_to(root).parts) >= MAX_DEPTH
            directories[:] = [] if deep else [
                name for name in directories
                if not name.startswith(".") and name not in SKIPPED and here / name != projects]
            for name in files:
                reader = {".ply": _read_ply, ".zip": _read_zip}.get(Path(name).suffix.lower())
                if reader is None or not (here / name).is_file():
                    continue
                try:
                    models.update((model.id, model) for model in reader(here / name))
                except (OSError, BadZipFile, NotImplementedError, RuntimeError, ValueError, EOFError):
                    continue  # nečitateľný alebo poškodený súbor / unreadable or damaged file
    with _lock:
        _found.clear()
        _found.update(models)
    return sorted(models.values(), key=lambda model: model.modified, reverse=True)


def get_model(model_id: str) -> Model | None:
    with _lock:
        model = _found.get(model_id)
    if model is None:
        # po reštarte backendu je zoznam prázdny / after a restart of the backend the list is empty
        model = next((m for m in find_models() if m.id == model_id), None)
    return model if model and model.path.is_file() else None


def read_member(model: Model):
    with ZipFile(model.path) as archive, archive.open(model.member) as file:
        while chunk := file.read(1024 * 1024):
            yield chunk
