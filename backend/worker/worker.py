from pathlib import Path
import json
import os
import time
import zipfile

import httpx


# Na Kaggli/Colabe nastav BACKEND_URL na verejnú adresu backendu (napr. tunel).
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
WORKSPACE = Path(os.getenv("WORKER_WORKSPACE", "worker_data"))
# Vstupný ZIP so stovkami snímok sa cez tunel sťahuje aj minúty; predvolený timeout httpx je 5 s.
TRANSFER_TIMEOUT = httpx.Timeout(30.0, read=600.0, write=600.0)
# "test" = len metadata.json (bez GPU, na skúšku celej cesty), "3dgs" = COLMAP + tréning (pipeline.py)
PIPELINE = os.getenv("WORKER_PIPELINE", "test")
# Rovnaký token ako WORKER_TOKEN na backende (ak je tam nastavený).
HEADERS = {"Authorization": f"Bearer {os.environ['WORKER_TOKEN']}"} if os.getenv("WORKER_TOKEN") else {}


# Cloudflare (aj quick tunnel) odmietne telo požiadavky nad 100 MB chybou 413; scéna 3DGS má bežne 200+ MB.
PART_SIZE = 50 * 1024 * 1024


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
    # streamovanie na disk: celý ZIP sa nedrží v pamäti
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
    if archive_path.stat().st_size > PART_SIZE:
        return upload_result_in_parts(job_id, archive_path)

    with archive_path.open("rb") as archive:
        response = httpx.post(
            f"{BACKEND_URL}/processing-jobs/{job_id}/result",
            files={
                "archive": (
                    archive_path.name,
                    archive,
                    "application/zip"
                )
            },
            headers=HEADERS,
            timeout=TRANSFER_TIMEOUT
        )

    response.raise_for_status()
    return response.json()


def upload_result_in_parts(job_id: str, archive_path: Path, attempts: int = 5):
    """Veľký result.zip po častiach; pri výpadku tunela sa opakuje len jedna časť."""
    total = -(-archive_path.stat().st_size // PART_SIZE)
    with archive_path.open("rb") as archive:
        for index in range(total):
            chunk = archive.read(PART_SIZE)
            for attempt in range(1, attempts + 1):
                try:
                    response = httpx.post(
                        f"{BACKEND_URL}/processing-jobs/{job_id}/result/parts",
                        params={"index": index, "total": total},
                        files={"part": (f"{index:05d}", chunk, "application/octet-stream")},
                        headers=HEADERS,
                        timeout=TRANSFER_TIMEOUT,
                    )
                    response.raise_for_status()
                    break
                except httpx.HTTPError as error:
                    # 4xx sa opakovaním nezmení (zlý token, úloha nie je v processing)
                    status = getattr(getattr(error, "response", None), "status_code", 500)
                    if attempt == attempts or status < 500:
                        raise
                    print(f"part {index + 1}/{total}: {error}; retry {attempt}")
                    time.sleep(5 * attempt)
            print(f"part {index + 1}/{total} uploaded", flush=True)
    return response.json()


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
        job_directory.mkdir(parents=True, exist_ok=True)

        print(f"Claimed job: {job_id}")
        print(f"Project: {project_id}")

        download_input(project_id, archive_path)
        extract_input(archive_path, input_directory)

        print("Input downloaded and extracted")

        if PIPELINE == "3dgs":
            from backend.worker.pipeline import run_pipeline
            result_archive = run_pipeline(input_directory, job_directory)
        elif PIPELINE == "test":
            result_archive = create_test_result(input_directory, job_directory)
        else:
            raise ValueError(f"Unknown WORKER_PIPELINE: {PIPELINE}")

        print(f"Result created ({PIPELINE}): {result_archive}")

        upload_response = upload_result(job_id, result_archive)
        print(f"Result uploaded: {upload_response}")

        update_job_status(job_id, "complete")
        print(f"Job {job_id} completed successfully")

    except Exception:
        print(f"Job {job_id} failed")

        try:
            update_job_status(job_id, "fail")
        except Exception as status_error:
            print(f"Could not report failure: {status_error}")

        raise


def create_test_result(input_directory: Path, job_directory: Path) -> Path:
    """Temporary pipeline for testing the complete worker workflow."""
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


def update_job_status(job_id: str, status: str):
    if status not in {"complete", "fail"}:
        raise ValueError(f"Unsupported status action: {status}")

    response = httpx.post(
        f"{BACKEND_URL}/processing-jobs/{job_id}/{status}",
        headers=HEADERS,
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    process_next_job()
