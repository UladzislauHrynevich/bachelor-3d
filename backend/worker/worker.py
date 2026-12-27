from pathlib import Path
import json
import os
import shutil
import subprocess
import time
import zipfile

import httpx


# SK: Na Kaggli/Colabe nastav BACKEND_URL na verejnú adresu backendu (napr. tunel).
# EN: On Kaggle/Colab set BACKEND_URL to the public address of the backend (e.g. a tunnel).
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
WORKSPACE = Path(os.getenv("WORKER_WORKSPACE", "worker_data"))
# SK: Vstupný ZIP so stovkami snímok sa cez tunel sťahuje aj minúty; predvolený timeout httpx je 5 s.
# EN: Downloading the input ZIP with hundreds of images through a tunnel takes minutes; the default httpx timeout is 5
# s.
TRANSFER_TIMEOUT = httpx.Timeout(30.0, read=600.0, write=600.0)
# SK: "test" = len metadata.json (bez GPU, na skúšku celej cesty), "3dgs" = COLMAP + tréning (pipeline.py)
# EN: "test" = only metadata.json (no GPU, to try the whole path), "3dgs" = COLMAP + training (pipeline.py)
PIPELINE = os.getenv("WORKER_PIPELINE", "test")
# SK: Rovnaký token ako WORKER_TOKEN na backende (ak je tam nastavený).
# EN: The same token as WORKER_TOKEN on the backend (if it is set there).
HEADERS = {"Authorization": f"Bearer {os.environ['WORKER_TOKEN']}"} if os.getenv("WORKER_TOKEN") else {}


# SK: Cloudflare (aj quick tunnel) odmietne telo požiadavky nad 100 MB chybou 413; scéna 3DGS má bežne 200+ MB.
# EN: Cloudflare (quick tunnel too) refuses request bodies over 100 MB with error 413; a 3DGS scene often has 200+ MB.
PART_SIZE = 50 * 1024 * 1024


def with_retry(action, what: str, attempts: int = 8):
    """SK: Opakuje pri výpadku spojenia alebo 5xx (spolu asi 5 minút, tunel sa medzitým obnoví). 4xx vyhodí hneď.

    EN: Retries after a lost connection or 5xx (about 5 minutes in total, the tunnel recovers meanwhile). Raises 4xx at
    once.
    """
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except httpx.HTTPError as error:
            status = getattr(getattr(error, "response", None), "status_code", 500)
            if attempt == attempts or status < 500:
                raise
            print(f"{what}: {error!r}; retry {attempt}", flush=True)
            time.sleep(min(60, 5 * 2 ** (attempt - 1)))


def claim_job():
    response = httpx.post(
        f"{BACKEND_URL}/processing-jobs/claim",
        headers=HEADERS,
        timeout=30.0,
    )

    response.raise_for_status()

    print("CLAIM RESPONSE:", response.text)

    return response.json()["job"]


def download_input(project_id: str, destination: Path):
    with_retry(lambda: _download_input(project_id, destination), "input")


def _download_input(project_id: str, destination: Path):
    # streamovanie na disk: celý ZIP sa nedrží v pamäti / streaming to disk: the whole ZIP is not kept in memory
    with httpx.stream(
        "GET",
        f"{BACKEND_URL}/projects/{project_id}/input",
        headers=HEADERS,
        timeout=TRANSFER_TIMEOUT,
    ) as response:
        response.raise_for_status()
        with destination.open("wb") as file:
            for chunk in response.iter_bytes():
                file.write(chunk)


def extract_input(archive: Path, destination: Path):
    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    with zipfile.ZipFile(archive, "r") as zip_file:
        zip_file.extractall(destination)


def upload_result(job_id: str, archive_path: Path):
    """SK: result.zip po častiach; pri výpadku tunela sa opakuje len jedna časť (aj malý archív: opakovanie je bezpečné).

    EN: result.zip in parts; when the tunnel drops, only one part is repeated (small archives too: repeating is safe).
    """
    total = -(-archive_path.stat().st_size // PART_SIZE)

    def send(index: int, chunk: bytes):
        response = httpx.post(
            f"{BACKEND_URL}/processing-jobs/{job_id}/result/parts",
            params={"index": index, "total": total},
            files={"part": (f"{index:05d}", chunk, "application/octet-stream")},
            headers=HEADERS,
            timeout=TRANSFER_TIMEOUT,
        )
        response.raise_for_status()
        return response.json()

    with archive_path.open("rb") as archive:
        for index in range(total):
            chunk = archive.read(PART_SIZE)
            result = with_retry(lambda: send(index, chunk), f"part {index + 1}/{total}")
            print(f"part {index + 1}/{total} uploaded", flush=True)
    return result


def process_next_job():
    job = claim_job()

    if job is None:
        print("No pending jobs")
        return

    job_id = job["id"]
    project_id = job["project_id"]

    job_directory = WORKSPACE / job_id
    archive_path = job_directory / "input.zip"
    input_directory = job_directory / "input"

    try:
        # SK: opakovaná úloha na tom istom stroji začne načisto; colmap_reference.py odmietne priečinok s databázou
        # EN: a job repeated on the same machine starts clean; colmap_reference.py refuses a folder with a database
        shutil.rmtree(job_directory, ignore_errors=True)
        job_directory.mkdir(parents=True)

        print(f"Claimed job: {job_id}")
        print(f"Project: {project_id}")

        download_input(project_id, archive_path)
        extract_input(archive_path, input_directory)

        print("Input downloaded and extracted")

        if PIPELINE == "3dgs":
            from backend.worker.pipeline import run_pipeline
            # SK: predvolený spôsob sa neposiela, aby fungovali aj staršie kópie notebooku, ktoré run_pipeline obaľujú
            # EN: the default method is not passed, so that older notebook copies that wrap run_pipeline still work
            densify = job.get("densify", "default")
            options = {} if densify == "default" else {"densify": densify}
            result_archive = run_pipeline(input_directory, job_directory, **options)
        elif PIPELINE == "test":
            result_archive = create_test_result(input_directory, job_directory)
        else:
            raise ValueError(f"Unknown WORKER_PIPELINE: {PIPELINE}")

        print(f"Result created ({PIPELINE}): {result_archive}")

        upload_response = upload_result(job_id, result_archive)
        print(f"Result uploaded: {upload_response}")

        update_job_status(job_id, "complete")
        print(f"Job {job_id} completed successfully")

    except Exception as error:
        print(f"Job {job_id} failed")

        try:
            update_job_status(job_id, "fail", describe_error(error))
        except Exception as status_error:
            print(f"Could not report failure: {status_error}")

        raise


def create_test_result(input_directory: Path, job_directory: Path) -> Path:
    """SK: Dočasná pipeline na skúšku celého priebehu práce workera.

    EN: Temporary pipeline for testing the complete worker workflow.
    """
    images = sorted(
        p.name for p in input_directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not images:
        raise ValueError("No images found in input directory")

    result_directory = job_directory / "output"
    result_directory.mkdir(parents=True, exist_ok=True)

    metadata = {
        "pipeline": "test",
        "image_count": len(images),
        "images": images,
        "note": "Test result; no 3D reconstruction performed",
    }

    metadata_path = result_directory / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    archive_path = job_directory / "result.zip"

    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(metadata_path, arcname="metadata.json")

    return archive_path


def describe_error(error: Exception) -> str:
    """SK: Dôvod zlyhania pre používateľa; pri zlyhanom kroku (COLMAP, tréning) aj koniec jeho výstupu.

    EN: Reason of the failure for the user; for a failed step (COLMAP, training) also the end of its output.
    """
    if isinstance(error, subprocess.CalledProcessError):
        script = Path(error.cmd[1]).name
        return f"{script} ended with code {error.returncode}\n\n{error.output or ''}".strip()
    return f"{type(error).__name__}: {error}"


def update_job_status(job_id: str, status: str, error: str | None = None):
    if status not in {"complete", "fail"}:
        raise ValueError(f"Unsupported status action: {status}")

    def send():
        response = httpx.post(
            f"{BACKEND_URL}/processing-jobs/{job_id}/{status}",
            headers=HEADERS,
            timeout=30.0,
            **({"json": {"error": error}} if error else {}),
        )
        response.raise_for_status()
        return response.json()

    try:
        return with_retry(send, status)
    except httpx.HTTPStatusError as http_error:
        # SK: odpoveď na prvý pokus sa mohla stratiť: ak je stav už zapísaný, 409 nie je chyba
        # EN: the response to the first attempt may have been lost: if the state is already stored, 409 is not an error
        if http_error.response.status_code != 409:
            raise
        current = httpx.get(f"{BACKEND_URL}/processing-jobs/{job_id}", headers=HEADERS, timeout=30.0)
        current.raise_for_status()
        if current.json()["status"] != {"complete": "completed", "fail": "failed"}[status]:
            raise
        return current.json()


if __name__ == "__main__":
    process_next_job()
