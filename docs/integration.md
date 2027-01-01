# Integration: backend → scene → viewer / rendering server

```
POST /projects/{id}/process        create a job; ?densify=mcmc trains with MCMC instead of the standard method
worker / Kaggle → POST /processing-jobs/{job_id}/result   result.zip (with …/point_cloud.ply inside)
POST /processing-jobs/{job_id}/complete
GET  /processing-jobs/{job_id}/scene.ply                  3DGS scene from result.zip
        ├─► viewer (client-side rendering):  http://localhost:5173/?scene=<url scene.ply>
        └─► gpu/render_server.py (server-side rendering):  --job <job_id> --backend <url>
```

## Backend

`GET /processing-jobs/{job_id}/scene.ply` returns `point_cloud.ply` from the `result.zip` of a completed job.
On the first request the file is unpacked next to the archive (`storage/<project>/result/<job>/scene.ply`),
after that it is served from the disk. If the archive has several `point_cloud.ply` files, the least nested one is used.

| Code | When |
| --- | --- |
| 200 | the scene is returned |
| 404 | no such job / no `result.zip` / no `point_cloud.ply` in the archive |
| 409 | the job is not `completed` yet |
| 422 | `result.zip` is damaged |

CORS: the origins from the variable `VIEWER_ORIGINS` are allowed (comma separated, by default
`http://localhost:5173`, the Vite dev server), GET only.

## Viewer

The upload page (`/ui/`) shows **Open in viewer** for a finished reconstruction. The backend serves the built viewer at `/viewer/`; build it once and again after each change of the viewer:

```bash
cd viewer && npm ci && npm run build
```

The scene opens at one of the filming cameras: `room_level.py` picks the camera that sees the most COLMAP points among those looking within 30° of the horizon and stores its pose as `start_pose` in `scene_transform.json`; `GET /processing-jobs/{job_id}/report` passes it on. Results without it (older jobs, `LEVEL_SCENE=0`) open with a view of the whole scene.

For work on the viewer itself, use the Vite dev server:

```bash
uvicorn backend.main:app --reload            # backend on :8000
cd viewer && npm run dev                     # viewer on :5173
# in the browser:
http://localhost:5173/?scene=http://127.0.0.1:8000/processing-jobs/<job_id>/scene.ply
```

The scene is downloaded with `fetch` and then takes the same path as a file from the disk (PLY parsing, cropping, measurements).

## Models on this computer

`/ui/models.html` lists trained 3DGS scenes that are already on the disk, for example downloaded from Kaggle, and opens them in the viewer. It searches the home folder (up to 8 levels, without hidden folders) for `.ply` files and for `.ply` files inside `.zip` archives; ordinary point clouds are recognised by the header and left out. Other folders: `MODELS_DIRS=/data/models:/mnt/disk` in `.env` (instead of the home folder). Results of jobs are opened from `/ui/compare.html`.

## Waiting jobs

A worker takes the oldest waiting job. For a waiting job `GET /processing-jobs/{job_id}` returns `queue`: `older_pending` (waiting jobs created earlier) and `processing` (jobs a worker has taken); for other states it is `null`. The upload page shows both next to "Waiting for a worker". A job of a stopped notebook stays among the processed ones, but it does not block the queue.

The worker writes the output of COLMAP and of the training to `logs/` in the folder of the job line by line, so the progress can be followed during the run.

## Failed jobs

The worker sends the reason of a failure: the exception, or for a failed step (COLMAP, training) the exit code and the last 40 lines of its output. The backend keeps the last 4000 characters in `storage/projects/<project>/logs/<job>.error.txt` and returns them as `error` in `GET /processing-jobs/{job_id}`. The upload page shows them with a **Retry** button; a retry deletes the reason and the old result. A repeated job starts in an empty folder on the worker, so COLMAP and the training run again.

A worker that ends without a word (closed notebook, session limit) sends nothing: its job returns to the queue after `JOB_STALE_HOURS` (12 by default), when a worker asks for work. **The notebook has stopped** on the upload page returns it at once (`POST /processing-jobs/{job_id}/retry?abandoned=true`).

## Comparing reconstructions

`/ui/compare.html` shows all finished reconstructions in one table (`GET /reports`): images, quality, size, time, GPU memory and settings, with sorting and a CSV download. Jobs of the test worker are left out.

The column Test views has the same letter for rows measured on the same images at the same resolution (`evaluation_id`). Only their PSNR and SSIM can be compared directly. Two jobs of one project usually share the letter. A different frame count or a new upload of the same video gives different test views, so the effect of the number of images has to be measured with fixed test views (`train_count` or `SPLITS_FILE` of `gpu/train_3dgs.py`), as in the experiment series.

## Rendering server

```bash
python gpu/render_server.py point_cloud.ply                                   # as before, a local file
python gpu/render_server.py --job <job_id> --backend http://<backend>:8000     # download the scene from the backend
```

A backend on `localhost` cannot be reached from Kaggle: it needs a public backend address (tunnel), or
the `.ply` has to be uploaded as a dataset as before.

## What is verified and what is not

- pytest: the `scene.ply` endpoint (unpacking, cache, 404/409), CORS, download of the scene by the
  rendering server from a local HTTP server.
- viewer: `tsc --noEmit`, `npm test`.
- **Not verified:** rendering on a GPU after `--job`.
- Server mode in the viewer (`?render=`) exists since 16.12, see [viewer.md](viewer.md).

## Worker on Kaggle/Colab (16.12.2026)

```bash
# 1. on the machine with the backend (or nothing at all after python scripts/start.py --install)
python scripts/start.py

# 2. in Colab: gpu/colab_worker.ipynb, Runtime → Run all; cell 3 prints a link
# 3. on the machine with the backend: click the link and press Connect on the page
```

The page starts the connection program as a subprocess of the backend (`POST /gpu/connection`, state in `GET /gpu/connection`, end with `DELETE`). The link never connects by itself: a connected notebook sees the whole backend, so press Connect only for your own notebook. After a restart of the backend, click the link again. Without the page, the same is done by `python scripts/connect_gpu.py 'https://….trycloudflare.com#worker:…'` in a second terminal.

The home computer opens the connection: HTTPS to port 443 (WebSocket, the program chisel, downloaded automatically to `~/.cache/bachelor3d`). The Cloudflare quick tunnel runs on the notebook side. Before, cloudflared was started at home, and it needs the outgoing port 7844: on 22.12 the network blocked it, and after repeated attempts Cloudflare answered 429. The backend is no longer visible from the internet: only processes inside the notebook can reach it. After an interruption the connection restores itself, and the worker repeats its requests for about 5 minutes. If the notebook printed a new command, stop the old one and start the new one. Code: `gpu/tunnel.py`.

Without a notebook, if the backend address can be reached directly:

```bash
pip install gsplat==1.5.3 pycolmap-cuda12==4.2.1 httpx
BACKEND_URL=<address> WORKER_TOKEN=<string> WORKER_PIPELINE=3dgs python -m backend.worker.worker
```

| Variable | Where | Meaning |
| --- | --- | --- |
| `WORKER_TOKEN` | backend and worker | if set, `claim`, `result`, `complete`, `fail` and `GET /projects/{id}/input` require `Authorization: Bearer <token>`; without it everything is open (locally, tests) |
| `JOB_STALE_HOURS` | backend | a job that is `processing` for longer than this (12 h by default, the limit of a Kaggle session) goes back to the queue at the next `claim`, and the old result is deleted |
| `BACKEND_URL`, `WORKER_WORKSPACE` | worker | backend address, working folder |
| `WORKER_PIPELINE` | worker | `test` (default): only `metadata.json`; `3dgs`: `backend/worker/pipeline.py`: `gpu/colmap_reference.py` → the largest model → `gpu/train_3dgs.py` |
| `TRAIN_STEPS`, `TRAIN_DOWNSCALE` | worker | 30000 and `auto` (long side about 1000 px: 1080p → 2, 4K → 4) |
| `STRATEGY` | worker | default `{"grow_grad2d": 0.0004}` for the standard method (series G and X), `{"cap_max": 1500000}` for MCMC |
| `DENSIFY`, `OPACITY_REG`, `SCALE_REG` | worker | densification method `default` / `mcmc` and regularizers, described in `gpu/train_3dgs.py`. MCMC is better chosen per job, see below: with `DENSIFY=mcmc` on the worker also the jobs started as Standard train with MCMC |
| `FEATURES` | worker | `sift` (default) or `aliked` for low-texture scenes; `aliked` needs the `colmap` 4.2.1 program from conda-forge, because the PyPI packages are built without ONNX (see `gpu/colmap_reference.py`); checked on a CPU only |
| `COLMAP_BIN` | worker | path to that program, `colmap` by default; used only with `FEATURES=aliked` |
| `MATCH_TRIALS` | worker | empty: 10000 RANSAC trials for the check of an image pair, as in COLMAP and in all series; `1000` made the check 4.4 times faster on South Building with the same 128 cameras (`docs/experiments.md`), not tested on the room |
| `LEVEL_SCENE` | worker | `1`: the finished scene is rotated upright, the rotation is stored in `scene_transform.json` |

The training method is chosen when a job is started, on the upload page or with `?densify=mcmc`. The standard method is the default. MCMC keeps at most 1.5 million gaussians. In the room its PSNR was 0.8 to 2.6 dB higher than with the threshold 0.0004 at 228 to 50 images (series U, two seeds); on South Building PSNR did not change significantly and LPIPS was better (series S). Two scenes do not show that it helps everywhere, so it is an option. The worker needs the code of this version or newer: an older one ignores the choice and trains with the standard method, and the report shows the method that was really used.

The ready notebook for Colab is `gpu/colab_worker.ipynb`. The worker sends the archive in parts of 50 MB (`POST /processing-jobs/{id}/result/parts`): after an interruption only one part is repeated.

`result.zip` for `3dgs`: `point_cloud.ply`, `metrics.json`, `renders/*.png`, `colmap_run.json`, `scene_transform.json`, `logs/colmap.log`, `logs/train.log`, `logs/level.log`.

Verified: the whole path with `WORKER_PIPELINE=test` and a token (backend on SQLite, worker over HTTP: 401 without a token, claim → input.zip → result → completed). The `3dgs` pipeline is checked by tests with both GPU steps replaced (`tests/test_worker_pipeline.py`); **a whole job has not run on a real GPU yet.** On 22.12 the functions of `pipeline.py` ran on a Colab T4 without the backend (268 video frames, COLMAP and 30 000 training steps). With MCMC the pipeline has run only with the training replaced; the training script itself ran with the same MCMC setting on Kaggle (series T, U and S).

The connection was checked on 24.12 on one machine without Cloudflare: real chisel, backend and worker, a 120 MB archive, the connection cut before sending and restored after 12 s, the file arrived unchanged. On the same day the connection also ran through a real Cloudflare tunnel from a Colab CPU runtime, with a fake renderer. **Not verified:** a whole `3dgs` job through it.
