"""SK: Nahratie videa a extrakcia snímok.

Metadáta sú iba v súboroch (bez tabuliek v databáze), cesty sú uvedené nižšie.

Vybrané snímky idú do vstupného priečinka projektu a zapíšu sa ako riadky ProjectImage,
preto ich zvyšok systému (vstupný ZIP, worker) vidí rovnako ako nahrané fotky.

extract_frames() nezávisí od HTTP a dá sa volať aj z workera.

EN: Video upload and frame extraction.

Metadata is stored in files only (no DB tables):
    storage/projects/<project_id>/videos/<video_id>/source.<ext>
    storage/projects/<project_id>/videos/<video_id>/video.json
    storage/projects/<project_id>/videos/<video_id>/frames.json

Extracted frames go to the project's existing input directory and are
registered as ProjectImage rows, so the rest of the pipeline (input ZIP,
worker) sees them like uploaded images.

extract_frames() does not depend on HTTP and can be called from the worker.
"""

import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from uuid import UUID

from backend.database.database import SessionLocal
from backend.database.models import ProjectImage
from backend import project_manager
from backend.project_manager import get_project_directory
from backend.services import frame_selection


MIN_FRAME_COUNT = 10
MAX_FRAME_COUNT = 2000
MAX_VIDEO_SIZE = 2 * 1024 ** 3  # 2 GB

# SK: Odporúčaný počet snímok je orientačné pravidlo, nie vypočítané optimum. Obe videá izby boli spracované s jednou
# snímkou za sekundu. Z 200 snímok ostane na tréning asi 150: COLMAP zaradil 87 % snímok izby a každá ôsma z nich je
# testovací pohľad. V izbe bolo 150 trénovacích snímok o 1,1 dB horších než všetkých 228 a 100 snímok o 3,1 dB (séria
# Y); na South Building sa do 100 snímok významná strata nenašla. Nad 300 snímok sa nič nemeralo a čas úplného párovania
# rastie so štvorcom ich počtu.
# EN: Recommended number of frames: a rule of thumb, not a computed optimum. One frame per second is how both room
# videos were processed. About 200 extracted frames leave 150 for training: COLMAP placed 87 % of the room frames and
# every 8th of them is a test view. In the room 150 training images were 1.1 dB worse than all 228, and 100 images 3.1
# dB worse (series Y); on South Building no significant loss was found down to 100. Above 300 frames nothing was
# measured and the time of exhaustive matching grows with the square.
RECOMMENDED_FRAMES_PER_SECOND = 1
RECOMMENDED_MIN = 200
RECOMMENDED_MAX = 300
# SK: hustejší výber z krátkeho videa dá takmer rovnaké susedné snímky (odhad)
# EN: denser sampling of a short video gives nearly identical neighbours (estimate)
MAX_FRAMES_PER_SECOND = 3

CHUNK_SIZE = 1024 * 1024  # 1 MB


class VideoTooLargeError(Exception):
    pass


class InvalidVideoError(Exception):
    pass


# ---------------------------------------------------------------- cesty / paths

def get_video_directory(project_id, video_id) -> Path:
    return get_project_directory(project_id) / "videos" / str(video_id)


def frame_filename(video_id, frame_index: int) -> str:
    return f"vid_{str(video_id)[:8]}_f{frame_index:06d}.jpg"


# ---------------------------------------------------------------- metadáta / metadata

def write_json_atomic(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, ensure_ascii=False)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def read_video_metadata(project_id, video_id) -> dict | None:
    path = get_video_directory(project_id, video_id) / "video.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_frames(project_id, video_id) -> list[dict]:
    """SK: Obsah frames.json, alebo [], ak snímky ešte nie sú vybrané.

    EN: Contents of frames.json, or [] if frames are not extracted yet.
    """
    path = get_video_directory(project_id, video_id) / "frames.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def videos_in_progress(project_id) -> list[str]:
    """SK: ID videí projektu, z ktorých snímky ešte nie sú vybrané (stav uploaded/extracting).

    EN: IDs of the project's videos whose frames are not extracted yet (status uploaded/extracting).
    """
    videos_directory = get_project_directory(project_id) / "videos"
    if not videos_directory.is_dir():
        return []
    busy = []
    for path in sorted(videos_directory.glob("*/video.json")):
        status = json.loads(path.read_text(encoding="utf-8")).get("status")
        if status in {"uploaded", "extracting"}:
            busy.append(path.parent.name)
    return busy


def update_video_metadata(project_id, video_id, **fields) -> dict:
    metadata = read_video_metadata(project_id, video_id) or {}
    metadata.update(fields)
    write_json_atomic(
        get_video_directory(project_id, video_id) / "video.json", metadata
    )
    return metadata


# ---------------------------------------------------------------- odporúčanie / recommendation

def recommend_frame_count(duration_s: float | None) -> dict:
    """SK: Odporúčaný počet snímok pre video danej dĺžky.

    basis hovorí, ktorá časť pravidla rozhodla: standard (jedna snímka za sekundu), raised (krátke video, hustejší
    výber), too_short (aj tak menej než RECOMMENDED_MIN), capped (dlhé video), unknown_duration (použije sa
    RECOMMENDED_MAX).

    EN: Recommended number of frames for a video of the given length.

    basis says which part of the rule decided:
    standard (one frame per second), raised (short video, sampled more densely),
    too_short (even so fewer than RECOMMENDED_MIN), capped (long video),
    unknown_duration (RECOMMENDED_MAX is used)."""
    if not duration_s or duration_s <= 0:
        return {"frame_count": RECOMMENDED_MAX, "basis": "unknown_duration",
                "seconds_per_frame": None}

    count = int(duration_s * RECOMMENDED_FRAMES_PER_SECOND + 0.5)
    basis = "standard"
    if count > RECOMMENDED_MAX:
        count, basis = RECOMMENDED_MAX, "capped"
    elif count < RECOMMENDED_MIN:
        densest = max(MIN_FRAME_COUNT, int(duration_s * MAX_FRAMES_PER_SECOND))
        count = min(RECOMMENDED_MIN, densest)
        basis = "raised" if count == RECOMMENDED_MIN else "too_short"
    return {"frame_count": count, "basis": basis,
            "seconds_per_frame": round(duration_s / count, 2)}


def frame_count_for_interval(duration_s: float | None, interval_s: float) -> int:
    """SK: Počet snímok pri jednej snímke za interval_s sekúnd, zaokrúhlený na celé číslo. Snímky sa aj potom rozložia
    rovnomerne po celom videu, takže skutočný rozostup sa od interval_s môže mierne líšiť. Počet mimo povolených hraníc
    je chyba: potichu upravený interval by nebol ten, ktorý používateľ zadal.

    EN: Number of frames for one frame every interval_s seconds, rounded to an integer. The frames are still spread
    evenly over the whole video, so the real spacing may differ slightly from interval_s. A number outside the allowed
    limits is an error: a silently changed interval would not be the one the user asked for."""
    if not duration_s or duration_s <= 0:
        raise InvalidVideoError(
            "The video length is unknown, set the number of frames instead"
        )
    # SK: hranice sa kontrolujú pred int(): pri veľmi malom intervale je podiel nekonečný
    # EN: the limits are checked before int(): for a tiny interval the quotient is infinite
    count = duration_s / interval_s + 0.5
    if not MIN_FRAME_COUNT <= count < MAX_FRAME_COUNT + 1:
        problem = "few" if count < MIN_FRAME_COUNT else "many"
        raise InvalidVideoError(
            f"One frame every {interval_s:g} s gives too {problem} frames for a "
            f"video of {duration_s:.1f} s, allowed are {MIN_FRAME_COUNT} to "
            f"{MAX_FRAME_COUNT}"
        )
    return int(count)


# ---------------------------------------------------------------- nahratie / upload

def save_upload_stream(source_file, destination: Path,
                       max_size: int | None = None) -> int:
    """SK: Skopíruje nahraný súbor po častiach. Pri prekročení max_size
    zmaže nedokončený súbor a vyhodí VideoTooLargeError.

    EN: Copy an uploaded file in chunks. Deletes the partial file and raises
    VideoTooLargeError when max_size is exceeded.
    """
    if max_size is None:
        max_size = MAX_VIDEO_SIZE

    destination.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with open(destination, "wb") as out:
            while True:
                chunk = source_file.read(CHUNK_SIZE)
                if not chunk:
                    break
                written += len(chunk)
                if written > max_size:
                    raise VideoTooLargeError(
                        f"Video exceeds maximum size of {max_size} bytes"
                    )
                out.write(chunk)
    except Exception:
        if destination.exists():
            destination.unlink()
        raise
    return written


def _parse_rate(value: str | None) -> float | None:
    if not value or value in {"0/0", "N/A"}:
        return None
    try:
        rate = Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None
    return float(rate) if rate > 0 else None


def probe_video(path: Path) -> dict:
    """SK: Vráti duration_s, fps, width, height a total_frames prvého
    videoprúdu. Ak súbor videoprúd nemá, vyhodí InvalidVideoError.

    EN: Return duration_s, fps, width, height, total_frames of the first
    video stream. Raises InvalidVideoError if there is no video stream.
    """
    command = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=codec_type,width,height,r_frame_rate,avg_frame_rate,duration"
        ":stream_side_data=rotation:packet=flags:format=duration",
        "-of", "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        stderr = result.stderr.replace(str(path), path.name).strip()
        raise InvalidVideoError(
            f"ffprobe could not read file: {stderr[-500:]}"
        )

    info = json.loads(result.stdout or "{}")
    streams = [
        s for s in info.get("streams", []) if s.get("codec_type") == "video"
    ]
    if not streams:
        raise InvalidVideoError("File contains no video stream")
    stream = streams[0]

    # SK: Video orezané v telefóne obsahuje aj snímky pred začiatkom strihu. Majú príznak D (discard) a ffmpeg ich
    # nevypíše, preto sa nesmú počítať.
    # EN: A video trimmed on a phone still holds the frames before the cut. They carry the flag D (discard) and ffmpeg
    # does not output them, so they must not be counted.
    total_frames = sum(
        "D" not in packet.get("flags", "") for packet in info.get("packets", [])
    )
    if total_frames <= 0:
        raise InvalidVideoError("Video stream contains no frames")

    fps = _parse_rate(stream.get("avg_frame_rate")) or _parse_rate(
        stream.get("r_frame_rate")
    )

    duration = None
    for value in (info.get("format", {}).get("duration"), stream.get("duration")):
        try:
            duration = float(value)
            break
        except (TypeError, ValueError):
            continue
    if fps is None and duration:
        fps = total_frames / duration

    width, height = stream.get("width"), stream.get("height")
    # SK: video natočené na výšku je uložené na šírku s otočením, snímky z neho ffmpeg otočí
    # EN: a portrait video is stored as landscape with a rotation, ffmpeg turns the extracted frames
    rotation = next(
        (d["rotation"] for d in stream.get("side_data_list", []) if "rotation" in d), 0
    )
    if round(rotation) % 180 == 90:
        width, height = height, width

    return {
        "duration_s": duration,
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": total_frames,
    }


def register_video(project_id, video_id, upload_file,
                   requested_frame_count: int | None = None,
                   selection: str = "uniform",
                   interval_s: float | None = None) -> dict:
    """SK: Uloží nahrané video, zistí jeho vlastnosti a zapíše video.json (stav 'uploaded'). Počet snímok určí
    requested_frame_count alebo interval_s (jedna snímka za toľko sekúnd), inak sa použije odporúčaný počet. Pri chybe
    sa priečinok videa odstráni.

    EN: Save the uploaded video, probe it and write video.json (status
    'uploaded'). The number of frames comes from requested_frame_count or
    interval_s (one frame per that many seconds), else the recommended one is used.
    On any error the video directory is removed."""
    video_directory = get_video_directory(project_id, video_id)
    original_filename = upload_file.filename or ""
    suffix = Path(original_filename).suffix.lower()
    if not suffix[1:].isalnum():
        suffix = ".bin"
    source_path = video_directory / f"source{suffix}"

    try:
        size_bytes = save_upload_stream(upload_file.file, source_path)
        probe = probe_video(source_path)
        recommendation = recommend_frame_count(probe["duration_s"])
        if requested_frame_count:
            frame_count, source = requested_frame_count, "user"
        elif interval_s:
            frame_count = frame_count_for_interval(probe["duration_s"], interval_s)
            source = "interval"
        else:
            frame_count, source = recommendation["frame_count"], "recommended"

        metadata = {
            "video_id": str(video_id),
            "project_id": str(project_id),
            "original_filename": original_filename,
            "source_file": source_path.name,
            "size_bytes": size_bytes,
            **probe,
            "requested_frame_count": frame_count,
            "frame_count_source": source,
            "requested_interval_s": interval_s,
            "recommendation": recommendation,
            "frame_selection": selection,
            "extracted_frame_count": 0,
            "status": "uploaded",
            "error": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        write_json_atomic(video_directory / "video.json", metadata)
    except Exception:
        shutil.rmtree(video_directory, ignore_errors=True)
        raise

    return metadata


# ---------------------------------------------------------------- extrakcia / extraction

def select_frame_indices(total_frames: int, frame_count: int) -> list[int]:
    """SK: Presne min(frame_count, total_frames) rôznych indexov rozložených rovnomerne
    po celom videu (stred každého z n rovnakých úsekov).

    EN: Exactly min(frame_count, total_frames) unique indices spread evenly
    over the whole video (centre of each of n equal segments).
    """
    n = min(frame_count, total_frames)
    if n <= 0:
        return []
    # index_i = floor((i + 0.5) * T / n), in exact integer arithmetic.
    # SK: Krok T/n >= 1, preto sú indexy ostro rastúce (bez opakovania).
    # EN: Step T/n >= 1, so indices are strictly increasing (unique).
    return [((2 * i + 1) * total_frames) // (2 * n) for i in range(n)]


def build_select_expression(total_frames: int, count: int) -> str:
    """ffmpeg select expression that picks exactly the frames returned by
    select_frame_indices(total_frames, count).

    C(k) = floor((2*k*N + T - 1) / (2*T)) is the number of selected indices
    smaller than k, so frame k is selected iff C(k+1) > C(k).
    A constant-size formula is used because listing indices as
    eq(n,a)+eq(n,b)+... exceeds ffmpeg's expression parser depth limit
    (fails already at ~100 terms)."""
    n_sel = min(count, total_frames)
    t2 = 2 * total_frames
    c = total_frames - 1
    return (
        f"lt(n\\,{total_frames})*"
        f"gt(floor((2*(n+1)*{n_sel}+{c})/{t2})\\,"
        f"floor((2*n*{n_sel}+{c})/{t2}))"
    )


def _run_ffmpeg_select(source: Path, select_expr: str,
                       output_directory: Path) -> None:
    command = [
        "ffmpeg", "-v", "error", "-nostdin", "-y",
        "-i", str(source),
        "-map", "0:v:0",
        "-vf", f"select='{select_expr}'",
        "-fps_mode", "passthrough",
        "-q:v", "2",
        str(output_directory / "%06d.jpg"),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)


def extract_frames(project_id, video_id, session_factory=None) -> dict:
    """SK: Extrahuje vybrané snímky do <project>/input, zapíše frames.json a v jednej transakcii vytvorí riadky
    ProjectImage. Pri chybe sa všetko vráti späť, vytvorené snímky sa zmažú a stav bude 'failed'. Vracia konečné
    metadáta videa.

    EN: Extract the selected frames into <project>/input, write frames.json,
    create ProjectImage rows in one transaction. On failure everything is
    rolled back, created frames are deleted and status becomes 'failed'.
    Returns the final video metadata."""
    if session_factory is None:
        session_factory = SessionLocal

    project_id = UUID(str(project_id))
    video_directory = get_video_directory(project_id, video_id)
    input_directory = get_project_directory(project_id) / "input"
    tmp_directory = video_directory / "_frames_tmp"
    moved_frames: list[Path] = []

    metadata = update_video_metadata(
        project_id, video_id, status="extracting", error=None
    )

    try:
        source = video_directory / metadata["source_file"]
        fps = metadata.get("fps")
        indices = select_frame_indices(
            metadata["total_frames"], metadata["requested_frame_count"]
        )

        # SK: videá nahrané pred pridaním tejto voľby nemajú frame_selection
        # EN: videos uploaded before the option existed have no frame_selection
        scores, dropped = None, 0
        if metadata.get("frame_selection") == "sharp":
            scores, thumbnails = frame_selection.measure_video(source)
            indices, dropped = frame_selection.choose_frames(
                indices, scores, thumbnails
            )
            select_expr = frame_selection.list_expression(indices)
        else:
            select_expr = build_select_expression(
                metadata["total_frames"], len(indices)
            )

        shutil.rmtree(tmp_directory, ignore_errors=True)
        tmp_directory.mkdir(parents=True)
        _run_ffmpeg_select(source, select_expr, tmp_directory)

        produced = sorted(tmp_directory.glob("*.jpg"))
        if len(produced) != len(indices):
            raise RuntimeError(
                f"ffmpeg produced {len(produced)} frames, "
                f"expected {len(indices)}"
            )

        input_directory.mkdir(parents=True, exist_ok=True)
        frames = []
        for path, frame_index in zip(produced, indices):
            destination = input_directory / frame_filename(video_id, frame_index)
            shutil.move(path, destination)
            moved_frames.append(destination)
            frame = {
                "filename": destination.name,
                "frame_index": frame_index,
                "timestamp_s": round(frame_index / fps, 6) if fps else None,
            }
            if scores is not None:
                frame["sharpness"] = round(float(scores[frame_index]), 1)
            frames.append(frame)

        # SK: frames.json pred potvrdením: neúspešný zápis nesmie nechať v databáze riadky na snímky, ktoré obsluha
        # chyby zmaže
        # EN: frames.json before the commit: a failed write must not leave DB rows
        # pointing to frames that the error handler deletes
        write_json_atomic(video_directory / "frames.json", frames)

        with session_factory() as db:
            try:
                for path in moved_frames:
                    db.add(ProjectImage(
                        project_id=project_id,
                        original_name=path.name,
                        storage_path=str(path),
                        size_bytes=path.stat().st_size,
                    ))
                db.commit()
            except Exception:
                db.rollback()
                raise
        moved_frames = []  # potvrdené: snímky odteraz patria projektu / committed: the frames now belong to the project

        return update_video_metadata(
            project_id, video_id,
            status="done", extracted_frame_count=len(frames),
            dropped_duplicates=dropped, error=None,
        )

    except Exception as error:
        for path in moved_frames:
            if path.exists():
                path.unlink()
        if moved_frames:
            (video_directory / "frames.json").unlink(missing_ok=True)
        if isinstance(error, subprocess.CalledProcessError):
            message = (error.stderr or "").strip()[-2000:] or str(error)
        else:
            message = str(error)
        return update_video_metadata(
            project_id, video_id,
            status="failed", extracted_frame_count=0, error=message,
        )

    finally:
        shutil.rmtree(tmp_directory, ignore_errors=True)


# ---------------------------------------------------------------- prerušená extrakcia / interrupted extraction

def close_interrupted_videos(session_factory=None) -> list[str]:
    """SK: Uzavrie videá, ktorých extrakciu prerušil koniec backendu; volá sa pri jeho štarte.

    Extrakcia beží v procese backendu, takže po reštarte už nepokračuje. Video by zostalo v stave extracting navždy
    a projekt by sa nedal spracovať (409). Snímky bez riadkov v databáze sa zmažú, lebo vstupný ZIP obsahuje celý
    priečinok input. Ak sa riadky stihli uložiť, extrakcia bola hotová a chýbal len zápis stavu.

    EN: Closes the videos whose extraction was cut off by the end of the backend; called when it starts.

    The extraction runs in the backend process, so it does not go on after a restart. The video would stay in the state
    extracting forever and the project could not be processed (409). Frames without database rows are deleted, because
    the input ZIP holds the whole input folder. If the rows were stored, the extraction was finished and only the
    status was not written.
    """
    closed = []
    for path in sorted(project_manager.PROJECTS_DIR.glob("*/videos/*/video.json")):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if metadata.get("status") not in {"uploaded", "extracting"}:
            continue
        video_directory, project_directory = path.parent, path.parents[2]
        prefix = frame_filename(video_directory.name, 0).removesuffix("000000.jpg")

        with (session_factory or SessionLocal)() as db:
            stored = db.query(ProjectImage).filter(
                ProjectImage.project_id == UUID(project_directory.name),
                ProjectImage.original_name.startswith(prefix, autoescape=True),
            ).count()

        if stored:
            metadata.update(status="done", extracted_frame_count=stored, error=None)
        else:
            for frame in (project_directory / "input").glob(f"{prefix}*.jpg"):
                frame.unlink()
            (video_directory / "frames.json").unlink(missing_ok=True)
            metadata.update(
                status="failed", extracted_frame_count=0,
                error="The backend stopped during the frame extraction. Upload the video again.",
            )
        shutil.rmtree(video_directory / "_frames_tmp", ignore_errors=True)
        write_json_atomic(path, metadata)
        closed.append(video_directory.name)
    return closed
