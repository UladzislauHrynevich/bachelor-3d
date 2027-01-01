# Tests: what is checked and how it works

## Running

```bash
.venv/bin/python -m pytest -q
```

In a fresh environment from `requirements.txt` five tests or whole test files are skipped. All but the training test run after

```bash
.venv/bin/pip install pycolmap==4.2.1 scipy opencv-python-headless
```

and with the program `chisel` in `PATH` (what GitHub does). `tests/test_train_options.py` also needs torch and gsplat.

The system `python` has no pytest, so the tests run only from `.venv`. The video tests need `ffmpeg` and `ffprobe` in `PATH`; otherwise they are skipped (`skipif`).

`tests/conftest.py` sets `DATABASE_URL=sqlite://` if the variable is not set: the tests replace the database with SQLite in memory, so they do not need `.env`, PostgreSQL or `psycopg2`. Dependencies: `requirements.txt`.

`pytest.ini` limits collection to the `tests/` folder (otherwise pytest tries to import `gpu/smoke_test.py`, which needs torch).

### On GitHub

`.github/workflows/tests.yml` runs on every pull request and after every change of `main`:

- the Python tests (Python 3.13, ffmpeg, pycolmap, OpenCV, chisel);
- `alembic upgrade head` and `alembic check` on an empty PostgreSQL 16: the migrations run and match the models;
- the viewer: `npm test` and the build.

Not covered there: the training (no GPU), `test_train_options.py` (needs torch and gsplat), systemd and the real Cloudflare tunnel.

Last run: **244 passed, 3 skipped** (2027-01-01; new: training method chosen for a job, empty `DENSIFY` on the worker). Before: **239 passed, 3 skipped** (2026-12-26; new: queue before a waiting job, log readable during a run, `MATCH_TRIALS`). Before: **220 passed, 3 skipped** (2026-12-25; new: page at the server address, depth under a marker). Before: **213 passed, 3 skipped** (2026-12-25; new: models on this computer, pages after an update). Before: **209 passed, 3 skipped** (2026-12-25; new: job of a stopped notebook, update after a rewritten history, syntax of the notebooks). Before: **201 passed, 3 skipped** (2026-12-25; new: GPU connection from the page, `scripts/start.py`). Before: **191 passed, 2 skipped** (2026-12-25; new: reason of a failed job, retry on the same machine). Before: **188 passed, 2 skipped** (2026-12-25; new: comparison of reconstructions). Before: **186 passed, 2 skipped** (2026-12-25; new: first view of the viewer). Before: **183 passed, 2 skipped** (2026-12-25; new: trimmed and portrait videos, extraction interrupted by a restart, images added after a job, start during the first extraction). Before: **177 passed, 2 skipped** (2026-12-25, after merging frame selection, report and quality tools; skipped: no torch and no chisel on that machine). Before: **104 passed** (2026-12-24, new `test_room.py`: scripts of the room, series V–Y). Before: **98 passed** (2026-12-24, with `test_result_parts.py`: upload of the archive in parts, `test_splits_expf.py`: image sets of series F, `test_bench_render.py`: rendering benchmark). Before: **89 passed** (2026-12-22; new: `test_image_storage.py`: file name with the original photo name, the `frames.json` test in `test_video_upload.py`). Before: **86 passed** (2026-12-16; new: `test_review_fixes.py`: fixes from the review, `test_eval_seeds.py`, `test_worker_pipeline.py`, plus tests of `scene.ply`/CORS and of downloading the scene). Before: **64 passed** (2026-12-15, clean venv from `requirements.txt`, without `.env`; Python 3.13, fastapi 0.168.1, sqlalchemy 2.0.59). Before: **64 passed** (2026-12-04, after adding `test_render_server.py`). Before: **52 passed** (2026-11-25, after `test_splits.py`). Before: **47 passed** (2026-11-25, Python 3.14, fastapi 0.141.1, sqlalchemy 2.0.54, pytest 9.1.1, Arch Linux).

## How the test environment is built

The tests do not touch the real PostgreSQL, the `storage/` folder or the network.

| In the application | Replaced in the tests by | Where |
|---|---|---|
| PostgreSQL | SQLite in memory (`sqlite+pysqlite:///:memory:` + `StaticPool`, so that all sessions see one database); tables through `Base.metadata.create_all`, **without Alembic** | fixtures `db` / `api` |
| FastAPI dependency `get_db` | `app.dependency_overrides[get_db]` returns a session of the test database | fixture `api` |
| `storage/projects/<id>` | temporary pytest folder `tmp_path` (`get_project_directory` replaced through `monkeypatch`) | fixture `api` |
| HTTP server | `fastapi.testclient.TestClient` calls the application in the process | fixture `api` |
| Real video | synthetic: `ffmpeg -f lavfi -i testsrc=duration=4:size=320x240:rate=30` → 120 frames | fixture `test_video` |
| Request of the worker to the backend | `httpx.post` replaced by a function that checks the URL and the file | `test_result_upload.py` |

Consequence: the tests do not check what is specific to PostgreSQL (UUID types, locks in `claim`, Alembic migrations).

## Files

### `tests/test_processing_service.py`: job queue at the service level (without HTTP)
Calls the functions of `backend/services/processing_service.py` directly.
- `test_processing_job_failure_and_retry`: pending → claim → failed → retry → pending again.
- `test_cannot_retry_completed_job`: a completed job cannot be restarted.
- `test_cannot_fail_pending_job`: a job that nobody claimed cannot be marked as failed.
- `test_retry_nonexistent_job`: retry of a job that does not exist → error.

### `tests/test_processing_api.py`: HTTP API of the job status and result
- `GET /processing-jobs/{id}`: an existing completed job and one that does not exist (404); a waiting job reports the queue before it (`queue`).
- `GET /processing-jobs/{id}/result`: download after completion; before completion → 409; the job is completed but the file is missing → 404 "Result archive not found"; a job that does not exist → 404.

### `tests/test_result_upload.py`: the worker sends the result
- `test_upload_result`: `upload_result()` sends the ZIP to `/processing-jobs/{id}/result` in the field `archive` and checks the response (`raise_for_status`).

### `tests/test_video_upload.py`: video upload and frame extraction
- `select_frame_indices` (choice of frame numbers): the numbers are unique and evenly spaced (parametrized: 120/10, 120/120, 1000/300, 2001/2000, 37/10); never more than the video has frames.
- `POST /projects/{id}/video`:
  - exactly `frame_count` frames are extracted; if more are requested than exist, all are taken; without `frame_count` the recommended number is used (1 frame per second, from 200 to 300, at most 3 frames per second for a short video); the maximum is 2000;
  - `frame_interval_s` gives length / interval frames, rounded; too few or too many frames, or an unknown length → 400 and nothing is stored; both fields together, zero, a negative or a non-finite value → 422;
  - the extracted frames match the chosen numbers: for 3 frames the reference is decoded by a separate `ffmpeg -vf select=eq(n,…)` call and the pixels are compared byte by byte;
  - not a video / a picture without a video stream → 400; `frame_count` out of range (0, 9, 2001, 5000) → 422; the file is too large (the limit is lowered to 1000 bytes in the test) → 413 and the file is deleted;
  - unknown project → 404;
  - rollback (`test_ffmpeg_failure_rolls_back`, despite its name, breaks the **database** after the extraction): status `failed`, the error text is stored, `input/` is empty, there are no `ProjectImage` records;
  - the frames are in the ZIP of `GET /projects/{id}/input`.
- Phone videos: a video trimmed without re-encoding (hidden frames before the cut are not counted), a portrait video (the reported size matches the frames).
- Restart of the backend during the extraction: the video ends as `failed` and its loose frames are deleted, or as `done` if the database rows were already stored.
- `GET /projects/{id}/videos/{vid}` and `/frames`: status and list of frames, 404 for an unknown video or project.
- `GET .../frames/{filename}`: the file is returned; **protection against leaving the folder** (path traversal): `../`, URL encoding `%2E%2E`, `\`, an absolute path, names that are not in the list of frames → refused.
- `GET /ui/`: the page is returned (HTML, with the button that starts processing). The logic of the page is not tested.

### `tests/test_splits.py`: test views and training subsets (`gpu/splits.py`)
- `drop_every` removes the k-th, 2k-th, … element.
- Test views = every 8th of the sorted names (16 of 128), the order of the input does not matter.
- Subset sizes: 112, 101, 90, 79, 68, 57, 46, 35.
- The subsets are nested and contain no test views; the result is deterministic.

### `tests/test_render_server.py`: server-side rendering without a GPU (`gpu/render_server.py`)
- Pose → view matrix: for 3 poses × 3 points it matches three.js 0.187 (`matrixWorldInverse` + rotation of the scene by 180° around X, as in the viewer) with a precision of 1e-5; the reference numbers were computed by a three.js script and written into the test.
- The viewer's `lookAt` formula places the target on the optical axis (x = y = 0, z > 0).
- Matrix K: vertical field of view as in `PerspectiveCamera.fov`.
- PLY header: parsing, and refusal of non-PLY, ASCII, non-float properties and a missing x.
- Request parameters: default values; refusal of a missing parameter, NaN, pitch > 90, width > 1920, not a number.
- HTTP handler with a fake renderer: /health → 200, without a token or with a wrong one → 403, bad parameters → 400, unknown path → 404, JPEG + CORS + timing headers.

### `tests/test_session.py`: shared viewing (`gpu/session.py`)
State exchange, late requests, leaving and timeout, participant limit, invalid input, HTTP, scene point under the cursor (`/pick` with fake depth).

### `tests/test_room.py`: scripts of the own room, series V–Y (`gpu/run_room.py`, `gpu/room_*.py`)
Needs `numpy` and `opencv-python-headless`; without numpy the whole file is skipped, without OpenCV only the mask check.
- List of runs of each series: X and Y together give seeds 0 and 1 for every N and setting.
- With a fake training script: the parameters and environment variables reach the training, a `ROW|` line is printed for each run, the time limit stops new runs.
- The vertical of a tilted synthetic room is found with a precision of 1°.
- Rotating the model does not change the colour of the Gaussians (SH) and agrees with their orientation.
- The mask finds a blue screen and does not cover the rest.

### `tests/test_frame_selection.py`: choosing sharp video frames (`backend/services/frame_selection.py`)
- In a video where only every tenth frame is sharp, the sharp ones are chosen; a static part keeps a single frame.
- Through the API: files on disk match the frame numbers in `frames.json`; an unknown mode → 422.
- A chosen frame is at most a quarter of a step from the uniform position; noise on a white wall does not count as a duplicate.

### `tests/test_report.py`: reconstruction report (`GET /processing-jobs/{id}/report`)
- Unregistered frames are grouped into video segments with times; the test worker's archive does not break the report; images added after the job started are not reported as missing.
- Images whose place is seen by fewer than 5 other images are reported separately; an older archive without these counts gives `null`.
- `GET /reports`: order, test worker left out, damaged archive, the same `evaluation_id` only for the same test images and resolution.

### `tests/test_geometry.py`, `tests/test_train_options.py`, `tests/test_colmap_options.py`: the `gpu/` scripts
- Fog, holes and correct depth are told apart on simple depth maps.
- The whole `train_3dgs.py` on a CPU with the real gsplat strategies and a simplified renderer: MCMC, absgrad, reset, validation views. Needs torch, gsplat and pycolmap, otherwise skipped. This does not check quality.
- The whole `colmap_reference.py` on a synthetic scene, with the default number of RANSAC trials and with `MATCH_TRIALS=1000` (needs pycolmap and OpenCV).

### `tests/test_worker_pipeline.py`, `tests/test_review_fixes.py`: worker pipeline and the training method
- COLMAP and the training are replaced: order of the steps, settings passed to the training, contents of `result.zip`, failures.
- The method chosen with `?densify=` is stored in the job and reaches the worker; an unknown one → 422. MCMC gets `cap_max`, the standard method `grow_grad2d`.
- The choice on the page itself was checked by hand in headless Chromium (2027-01-01): MCMC, a failed training, retry, then a standard job; real COLMAP on 8 synthetic images, the training replaced.

### `tests/test_gpu_connection.py`, `tests/test_tunnel.py`: connection to the GPU notebook
The link from the notebook, start and end of the connection from the page, only allowed addresses; restart of a dead tunnel. With `chisel` installed also a real connection on one machine.

### `tests/test_start.py`: launcher `scripts/start.py`
Update of a clean `main` only, own changes stay, start without a network, autostart files. Preparing the database is not tested.

### `tests/test_models.py`, `tests/test_notebooks.py`
- Trained scenes on the disk and inside `.zip` are found and served, ordinary point clouds are left out.
- The code cells of the notebooks have valid syntax.

## What the tests do NOT cover (known gaps)

| Part | Why it matters |
|---|---|
| `backend/worker/worker.py` except `upload_result` (claim, download, extract, main loop) | the worker was checked only by a manual end-to-end run |
| `backend/worker/pipeline.py` (`run_colmap`) | COLMAP is not installed locally; checked by a manual run outside this machine |
| `backend/project_manager.py`, `scripts/upload_dataset.py` | — |
| Alembic migrations, work with a real PostgreSQL | the tests use SQLite and `create_all`; on GitHub the migrations run on PostgreSQL separately |
| `frontend/index.html` (JS) | only a check that the page is returned |
| `gpu/render_server.py`: `load_gaussians`, `Renderer.render`, tunnel | need CUDA, torch and gsplat; checked only by a run on Kaggle |
| `gpu/room_poses.py`: features and matching with masks, training in `gpu/run_room.py` | need images and a GPU; the mapping was checked by hand on synthetic pycolmap data |
| `viewer/` (TypeScript) | own tests: `cd viewer && npm test` for the modules without a browser; `main.ts` is checked by hand |
