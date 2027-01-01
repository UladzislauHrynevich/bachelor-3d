# Bachelor 3D — System Architecture

## 1. Project Overview

The project implements an interactive Novel View Synthesis (NVS) system
for telepresence based on 3D Gaussian Splatting (3DGS).

The system receives photographs or a video of a real environment,
estimates camera poses with COLMAP, trains a 3DGS scene representation
on a GPU worker and lets the user explore the reconstructed scene from
novel virtual viewpoints. Rendering of novel views is performed on a
separate rendering server; the client only sends the camera pose and
receives rendered frames.

Computationally expensive tasks (pose estimation, 3DGS training,
evaluation, rendering) are separated from the main application server.

The system also records processing logs, configuration parameters,
performance metrics and reconstruction results. These data are used for
the experimental part of the thesis.


## 2. Main Goal and Research Question

The main goal is to design and implement an NVS system based on 3DGS and
use it as an experimental platform to answer the research question:

> Can the same reconstruction quality be achieved with fewer input
> images if the training configuration is adjusted?

Example: with N input images the baseline configuration reaches quality
X. The question is whether quality X can be reached with, for example,
0.7N images, and which training settings are required for that.

The thesis therefore studies the influence of two factors on the final
result:

- the number of input images,
- the 3DGS training settings (and the frame selection method).

The result is evaluated in terms of:

- visual quality on held-out test views (PSNR, SSIM, LPIPS),
- computational cost (training time, peak GPU memory),
- success of camera registration (number of registered cameras).

A negative result (quality X cannot be reached with fewer images) is
also a valid outcome and will be documented.


## 3. Project Scope

### 3.1 Engineering Part

Development of an end-to-end system for:

1. creating reconstruction projects,
2. uploading images or an MP4 video,
3. extracting a configurable number of frames from video,
4. storing project metadata and files,
5. starting processing jobs,
6. executing COLMAP and 3DGS training on a GPU worker,
7. collecting logs, configuration and metrics,
8. storing reconstruction results,
9. rendering novel views on a rendering server,
10. controlling a virtual camera interactively from the client.

### 3.2 Experimental Part

The implemented system is used to run reproducible experiments that
compare:

- the baseline (N images, default settings),
- reduced image counts (0.9N, 0.8N, 0.7N, 0.6N, 0.5N) with default
  settings,
- reduced image counts with adjusted training settings.

See section 13 for the experimental design.


## 4. High-Level Architecture

```text
                          USER
                           │
                           ▼
                 ┌───────────────────┐
                 │      CLIENT       │
                 │                   │
                 │ Swagger UI, /ui   │
                 │ Upload / status   │
                 │ Viewer: browser   │
                 │ or server render  │
                 └─────────┬─────────┘
                           │ HTTP/API
                           ▼
                 ┌───────────────────┐
                 │  FASTAPI BACKEND  │
                 │ FFmpeg frames     │
                 │ (video upload)    │
                 └─────────┬─────────┘
                           │
        ┌──────────────────┼──────────────────┐
        ▼                  ▼                  ▼
  ┌────────────┐    ┌────────────┐    ┌──────────────┐
  │ PostgreSQL │    │  Storage   │    │ Job queue    │
  │ metadata   │    │  files     │    │ (DB-based)   │
  └────────────┘    └────────────┘    └──────┬───────┘
                                             │ claim (pull)
                                             ▼
                                   ┌──────────────────┐
                                   │ GPU WORKER       │
                                   │ (Kaggle / Colab) │
                                   │                  │
                                   │ COLMAP poses     │
                                   │ 3DGS (gsplat)    │
                                   │ Evaluation       │
                                   └────────┬─────────┘
                                            │ result archive,
                                            │ metrics, logs
                                            ▼
                                         BACKEND
                                            │
                                            ▼
                                   ┌──────────────────┐
                                   │ RENDERING SERVER │
                                   │ (optional mode)  │
                                   │ camera pose →    │
                                   │ JPEG frame       │
                                   └────────┬─────────┘
                                            │ frames
                                            ▼
                                          CLIENT
```

The GPU worker pulls jobs from the backend. Because of this, the GPU
environment (Kaggle, Google Colab, a university server) can be changed
without changing the backend.

The viewer has two rendering modes: in the default mode it downloads the
trained scene (`GET /processing-jobs/{job_id}/scene.ply`) and renders it
in the browser; in server mode (`?render=<url>`) it sends camera poses to
`gpu/render_server.py` and displays the returned JPEG frames.


## 5. Main Components

### 5.1 Client

Responsibilities:

* create projects,
* upload images or video,
* display processing status and errors,
* display experiment results,
* render the 3DGS scene in the browser (client mode, three.js + Spark),
  or send virtual camera poses to the rendering server and display the
  returned frames (server mode).

The client does not communicate with GPU workers.

Clients: Swagger UI, a simple web UI served by the backend at `/ui`
(`frontend/`) and the 3DGS viewer (`viewer/`, see `docs/viewer.md`).

### 5.2 FastAPI Backend

Responsibilities:

* expose the HTTP API,
* validate requests,
* manage projects, images and videos,
* extract frames from uploaded videos (FFmpeg, background task in the
  API process, `backend/services/video_service.py`),
* manage processing jobs,
* communicate with the persistence layer,
* receive and store processing results,
* provide metadata and results to the client and the rendering server.

The backend does not contain COLMAP, 3DGS or rendering logic.

### 5.3 GPU Worker

Responsibilities:

* claim pending jobs (`backend/worker/worker.py`),
* download input data (ZIP; images and already extracted video frames),
* with `WORKER_PIPELINE=3dgs` (`backend/worker/pipeline.py`): estimate
  camera poses (`gpu/colmap_reference.py`, pycolmap), train 3DGS
  (`gpu/train_3dgs.py`, gsplat) and evaluate on held-out test views;
  the default `WORKER_PIPELINE=test` only produces a metadata archive,
* upload the result archive and report completion or failure.

Training subsets for the experiments are built by `gpu/splits.py` and
`gpu/splits_uniform_nested.py`, not by the worker.

### 5.4 Rendering Server

`gpu/render_server.py` (runs on Kaggle GPU, optionally behind a tunnel).

Responsibilities:

* load a trained 3DGS scene (`point_cloud.ply`, or `--job <id>` from the
  backend),
* receive a camera pose from the client
  (`GET /render?token=..&x=..&y=..&z=..&yaw=..&pitch=..&w=..&h=..&fov=..&q=..`),
* render the corresponding novel view with gsplat,
* return it as a single JPEG frame with server-side timing headers
  (`X-Render-Ms`, `X-Readback-Ms`, `X-Encode-Ms`, `X-Server-Ms`).

Every request must carry the random token printed at server start.


## 6. Backend Layering

```text
HTTP Request
     │
     ▼
┌──────────────┐
│ API (router) │
└──────┬───────┘
       ▼
┌──────────────┐
│   Service    │
│    Layer     │
└──────┬───────┘
       ├─────────────────┐
       ▼                 ▼
┌──────────────┐   ┌──────────────┐
│  Database    │   │   Storage    │
│  / ORM       │   │   Manager    │
└──────────────┘   └──────────────┘
```

* **API layer** — request parsing, dependency injection, HTTP status
  codes, response serialization.
* **Service layer** — business operations (create project, register
  image, create job, update job state, register result). A service may
  coordinate PostgreSQL and file storage and rolls back both on failure.
* **Persistence layer** — PostgreSQL via SQLAlchemy, migrations via
  Alembic.
* **Storage layer** (`project_manager`) — large files: images, frames,
  COLMAP output, 3DGS models, evaluation output, logs.


## 7. Data Model

```text
Project
   │
   ├──────────< Image
   │
   ├──────────< ProcessingJob
   │
   └──────────< Experiment
                    │
                    └──────────< Metric
```

### 7.1 Project

One reconstructed real-world scene.

```text
id (UUID)
status
created_at
updated_at
```

### 7.2 Image (`images`)

Metadata of an uploaded image or an extracted video frame. The file
itself is stored in project storage.

```text
id
project_id
original_name
storage_path
size_bytes
created_at
```

### 7.3 ProcessingJob

One processing run on a GPU worker.

```text
id
project_id
status        (pending / processing / completed / failed)
provider      (default "Google_colab")
densify       (training method: default / mcmc)
created_at
started_at
finished_at
```

The error message and the result archive are not stored in the table:
the result is a file in project storage (`POST /processing-jobs/{job_id}/result`).

States:

```text
pending ──claim──▶ processing ──result + complete──▶ completed
   ▲  ▲                 │  │
   │  └── stale (JOB_STALE_HOURS, default 12) ──┘  │
   └──────retry─── failed ◀──fail──────────────────┘
```

A job left in `processing` longer than `JOB_STALE_HOURS` is returned to
`pending`. The claim is an atomic conditional `UPDATE ... WHERE status = 'pending'`.

### 7.4 Experiment (planned)

One reproducible configuration. A project may have many experiments.

```text
id
project_id
image_count        (e.g. N, 0.7N)
frame_selection    (uniform, sharpness-based, ...)
training_config    (JSON: iterations, densification, regularization, ...)
pose_source        (full reconstruction / per-subset COLMAP)
seed
software_versions  (PyTorch, CUDA, gsplat, COLMAP)
gpu_model
created_at
```

### 7.5 Metric (planned)

```text
experiment_id
name   (PSNR, SSIM, LPIPS, training_time, peak_gpu_memory,
        registered_cameras, num_gaussians, model_size, ...)
value
```


## 8. Storage Architecture

```text
storage/
└── projects/
    └── <project_uuid>/
        ├── input/      uploaded images / extracted frames
        ├── analysis/
        ├── colmap/
        ├── gaussian/
        ├── result/
        ├── metrics/
        └── logs/
```

```text
PostgreSQL                  File Storage

Project                     input/*
Image metadata              colmap/*
Job state                   gaussian/*
Experiment config           result/*
Metrics                     metrics/*
                            logs/*
```

PostgreSQL answers: *what exists and in which state?*
Storage answers: *where is the actual data?*


## 9. Processing Pipeline

```text
Upload (images or video)
     │
     ▼
Frame extraction (backend, FFmpeg, frame_count or frame_interval_s)
     │
     ▼
Train / test split: every 8th image (sorted by name) is a test view
(planned: gap around test frames to avoid leakage between
 neighbouring video frames)
     │
     ▼
Training subsets (experiments: gpu/splits*.py)
     │
     ▼
COLMAP (pycolmap): feature extraction → matching → sparse reconstruction
     │
     ▼
3DGS training (gsplat)
     │
     ▼
Evaluation on test views (PSNR, SSIM in train_3dgs.py; LPIPS in eval_expA.py)
     │
     ▼
Result archive: point_cloud.ply, metrics.json, renders, colmap_run.json, logs
     │
     ▼
Backend → viewer (scene.ply) or rendering server (--job)
```

Video upload (implemented, `backend/routers/videos.py`,
`backend/services/video_service.py`):

```text
POST /projects/{project_id}/video
  video        video file, at most 2 GB
  frame_count  number of frames to extract: 10–2000; without it the
               recommended number is used
  frame_interval_s  one frame every so many seconds, instead of frame_count
  frame_selection  uniform (default) or sharp

GET /videos/recommended-frame-count?duration_s=<seconds>
```

`frame_interval_s` sets how often frames are taken. The server computes the
number of frames as video length / interval, rounded to an integer
(`frame_count_for_interval`), and spreads them evenly over the whole video as
with `frame_count`. The real spacing therefore equals length / number of frames
and may differ slightly from the interval: a 268 s video with one frame every
5 s gives 54 frames, 4.96 s apart. An interval that gives fewer than 10 or more
than 2000 frames is refused (400), and so are both fields together (422).
`video.json` stores `requested_interval_s`, `requested_frame_count` and
`frame_count_source` (`recommended`, `user` or `interval`).

The upload page starts with one frame per second (`frame_interval_s` = 1). The API
without either field uses the recommended number.

Recommended number (`recommend_frame_count`): one frame per second, at least
200 and at most 300. A video shorter than 200 s is sampled more densely, but at
most 3 frames per second. This is a rule of thumb, not a computed optimum:

- one frame per second is how both room videos were processed;
- 200 frames leave about 150 for training (87 % of the room frames were placed
  by COLMAP, every 8th of them is a test view). In the room (series Y, best
  setting, two seeds) 150 training images were 1.1 dB worse than all 228 and 100
  images 3.1 dB worse. On South Building no significant loss was found between
  112 and 100 images, 50 were significantly worse;
- series Y took the poses from the full reconstruction, so COLMAP on fewer
  frames was not tested;
- more than 300 frames were not tested, and the time of exhaustive matching
  grows with the square of the number of frames;
- 3 frames per second is an estimate, not a measurement.

`sharp` (`backend/services/frame_selection.py`) keeps the even spacing: in
the middle half of each segment it takes the sharpest frame, then drops
frames that hardly differ from the previous kept one. Its effect on the
reconstruction has not been measured yet, so `uniform` stays the default.

Frames are extracted by the backend in a FastAPI background task (not
inside the HTTP request and not on the GPU worker). The selected frames
are written to `<project>/input` and registered as images; `frames.json`
is written before the database commit, so a failed write leaves no image
rows.


## 10. API (current)

```text
POST /projects
POST /projects/{project_id}/images
GET  /projects/{project_id}/input                           [W]

POST /projects/{project_id}/video
GET  /videos/recommended-frame-count?duration_s=<seconds>
GET  /projects/{project_id}/videos/{video_id}
GET  /projects/{project_id}/videos/{video_id}/frames
GET  /projects/{project_id}/videos/{video_id}/frames/{filename}

POST /projects/{project_id}/process          ?densify=mcmc for MCMC densification, "default" otherwise

POST /processing-jobs/claim                                 [W]
POST /processing-jobs/{job_id}/complete                     [W]
POST /processing-jobs/{job_id}/fail                         [W]  optional JSON {"error": "reason"}
POST /processing-jobs/{job_id}/retry            ?abandoned=true also for a processing job whose notebook has stopped
POST /processing-jobs/{job_id}/result                       [W]
POST /processing-jobs/{job_id}/result/parts                 [W]
GET  /models                                    3DGS scenes on the disk of this computer
GET  /models/{model_id}/{filename}              one of them
GET  /gpu/connection   POST {"link"}   DELETE     connection to the GPU notebook, see integration.md
GET  /processing-jobs/{job_id}              status; "error" with the reason of a failed job
GET  /processing-jobs/{job_id}/result
GET  /processing-jobs/{job_id}/report       places not registered by COLMAP or seen by few images, quality, cost
GET  /processing-jobs/{job_id}/scene.ply
GET  /reports                               reports of all finished reconstructions
```

`[W]` — called by the GPU worker. If the environment variable
`WORKER_TOKEN` is set, these endpoints require the header
`Authorization: Bearer <WORKER_TOKEN>` (`backend/security.py`); without
it (local development, tests) they are open.


## 11. Logging and Metrics

Raw logs are stored as files:

```text
logs/
├── colmap.log
└── train.log
```

Structured metrics are stored per experiment (`metrics.json` in the
result archive, later the Metric table) so they can be queried and
exported for analysis.


## 12. Interactive Rendering

The viewer (`viewer/`) supports two modes:

* **client mode** (default) — the scene (`?scene=<url>`, e.g.
  `GET /processing-jobs/{job_id}/scene.ply`) is downloaded and rendered
  in the browser (three.js + Spark);
* **server mode** (`?render=<url>&token=<token>`) — rendering runs on
  `gpu/render_server.py` on a GPU:

```text
Client                       Rendering server (gsplat)
  │   GET /render: camera pose    │
  │   (x, y, z, yaw, pitch),      │
  │   size, fov, JPEG quality     │
  ├──────────────────────────────▶│
  │                               │ render trained 3DGS scene
  │   JPEG frame + timing headers │
  │◀──────────────────────────────┤
```

Transport: individual JPEG frames over HTTP, not a stream. The viewer
keeps several requests in flight (chosen from the measured round trip, at most
10) and always asks for the latest pose.
Both modes record frame rate and latency (CSV export, orbit benchmark);
details in `docs/viewer.md`.


## 13. Experimental Design

Main scene: South Building (128 images). Every 8th image (sorted by name) is a
fixed test view (16 views), the remaining 112 are the training pool.
Camera poses of all series come from one full COLMAP reconstruction
(`colmap_reference_20261203-1427`, pycolmap 4.2.1), so only the effect of
3DGS training is measured. All runs: Kaggle Tesla T4, 30 000 steps,
downscale 4, undistorted PINHOLE images.

| Series | Training images | What changes | Status |
|--------|-----------------|--------------|--------|
| A | 112 / 100 / 75 / 50 | number of images; subsets by `np.linspace`, not nested (`docs/expA.md`) | done |
| B | 101 / 79 / 57 / 35 | nested subsets 0.9 / 0.7 / 0.5 / 0.3 (`gpu/splits/south-building.json`, `run_expB.sh`) | done |
| C | 112 / 100 / 75 / 50 | nested uniform subsets (`gpu/splits/south-building-uniform.json`, `run_expC.sh`); 112 = full pool, shared with A | done |
| C seeds | 100 / 75 / 50 | repeats of C with seed 0 / 1 / 2 (`run_expSeeds.sh`, summary `eval_seeds.py`); 112 has only seed 0 | done |
| D | 50 | densification settings of `DefaultStrategy` (env `STRATEGY`); G `grow_grad2d` 0.0004, R `refine_stop_iter` 7500, GR both; seeds 0 / 1 / 2 (`run_expD.sh`) | done |
| E | 112 / 100 / 75 / 50 | as C with working opacity reset (`OPACITY_RESET=1`), two GPUs in parallel (`run_expE.sh`), seeds 0 / 1 / 2 | done |
| F | 50 | how the images are chosen: grouped / random (uniform = E), `splits_expF.py`, `run_expFG.sh`; seeds 0 / 1 / 2 | done |
| G | 50 | compensation with opacity reset: `grow_grad2d` 0.0004; 15 000 steps (`run_expFG.sh`); seeds 0 / 1 / 2 | done |
| L | models of A, E, G | speed of the rendering server, no training (`bench_render.py`, `docs/expL.md`) | done |
| Z | 112 / 100 / 75 | `grow_grad2d` 0.0004 at every N, compared with E | done |

How to repeat the series: `docs/experiments.md`. Series A–D ran without opacity reset (see section 15). PSNR of every test
view for A–G is in `docs/data/psnr_per_view.csv`.

Second scene: own video of a room, 300 frames. Every 8th registered frame
is a test view. All runs: Kaggle T4 x2, 30 000 steps, downscale 2, opacity
reset on. Series V to Y ran in Kaggle notebooks, from which the scripts
below were rewritten. Series T, U and S ran on a GPU with `gpu/run_room.py`.

| Script | Purpose |
|--------|---------|
| `gpu/room_masks.py` | masks of the two screens for COLMAP |
| `gpu/room_poses.py` | camera poses with and without masks, check of the table and shelf angles |
| `gpu/run_room.py` | training runs of series V, W, X and Y on two GPUs |
| `gpu/room_level.py` | rotates a trained model so that the room is upright (used by `run_room.py` for X and Y) |

| Series | Training images | What changes | Status |
|--------|-----------------|--------------|--------|
| V | 230 / 150 / 100 / 50 | number of frames; `grow_grad2d` 0.0004 at 230 | done, superseded by X and Y (distorted poses) |
| W | 150 / 100 / 50 | `grow_grad2d` 0.0004 at fewer frames | done, superseded by Y (distorted poses) |
| X | 228 | corrected poses; default settings and `grow_grad2d` 0.0004; seed 0 | done |
| T | 200 / 50 | tuning on validation views, seed 0: `grow4` (control), `grow4reg`, `absgrad`, `mcmc` | done |
| U | 228 / 150 / 100 / 50 | winner of T on the test views, seeds 0 / 1, compared with X and Y | done |
| S | South Building 112 / 50 | winner of T, seeds 0 / 1 / 2, compared with E | done |
| Y | 228 / 150 / 100 / 50 | V and W repeated on the corrected poses, 14 runs; with X, seeds 0 / 1 for every configuration | done (24 December 2026) |

Series T, U and S (`gpu/run_room.py`, settings in `CANDIDATES`): new settings
are chosen on validation views (`EVAL_SET=val`: images 4, 12, 20, …, halfway
between the test views and excluded from training). The test views are used
only once, for the winner, so they do not influence the choice.

Two screens showing the same picture made COLMAP tilt the table by about
21° against the shelf. The reprojection error did not reveal it (0.905 px
before, 0.910 px after). Masking the screens reduced the angle to about 3°
(261 registered frames, 33 test views). Results of V and W must not be used
as final.

Candidate settings (gsplat `simple_trainer`, to be verified against the
installed version):

| Group              | Setting                                        |
|--------------------|------------------------------------------------|
| Frame selection    | uniform / drop blurred frames / pose coverage  |
| Training length    | `max_steps`                                    |
| Densification      | `grow_grad2d`, `refine_every`, `refine_stop_iter` |
| Opacity reset, pruning | `reset_every`, `prune_opa`                 |
| Regularization     | `opacity_reg`, `scale_reg`                     |
| Colour             | `sh_degree`                                    |
| Resolution         | `data_factor` (kept constant within a series)  |

Rules for methodological correctness:

- the same held-out test views are used in all experiments and are never
  used for training,
- neighbouring video frames of test views are excluded from training
  (planned, relevant for video input),
- the main series uses camera poses from the full COLMAP reconstruction,
  so only the effect of 3DGS training is measured; COLMAP on each subset
  was checked separately on South Building (CPU, without training): 50
  uniform images gave correct poses, of 57 images with gaps 12 were placed
  wrongly although all were registered,
- resolution, preprocessing, seeds, software versions and GPU model are
  recorded for every run,
- training time is compared only between runs on the same GPU type,
- improvements are claimed only with experimental evidence; failed
  attempts are documented.


## 14. Measurements

| Category        | Metric                                      |
|-----------------|---------------------------------------------|
| Visual quality  | PSNR, SSIM, LPIPS, visual inspection        |
| Geometry        | `fog_share`, `hole_share`, `depth_error`: rendered depth against COLMAP points in the evaluated views (`gpu/geometry.py`) |
| Training cost   | training time, peak GPU memory              |
| Pose estimation | registered cameras, reprojection error      |
| Representation  | number of Gaussians, model size             |
| Rendering       | frame time on the rendering server (secondary) |


## 15. GPU Environment

- Main environment: Kaggle, GPU Tesla T4 (background runs, quota about
  30 h per week); Google Colab is used for debugging (`gpu/colab.ipynb`).
- Sessions can time out and the file system is temporary → results are
  saved persistently (Kaggle datasets / Drive / upload to backend).
- Two GPUs on Kaggle ("T4 x2") do not provide combined memory to one
  process; series E runs two independent trainings, one per GPU.
- `gsplat 1.5.3` (pip). CUDA rasterization and backward pass are
  confirmed by the training runs of 30 000 steps on Kaggle T4.
- gsplat 1.5.3 never performs the opacity reset of `DefaultStrategy`
  (wrong condition `== 0 & step > 0`). `gpu/train_3dgs.py` performs it
  itself every `reset_every` steps (`OPACITY_RESET=1`, default);
  `OPACITY_RESET=0` reproduces the behaviour of series A–D.


## 16. MVP Definition

```text
Create project
   ↓
Upload images or video
   ↓
Extract frames, store files + metadata
   ↓
Create processing job
   ↓
GPU worker: COLMAP → 3DGS → evaluation
   ↓
Return result
   ↓
Rendering server loads the scene
   ↓
Client moves the virtual camera and receives novel views
```

The MVP is complete when a user can upload a dataset, process it and
explore the reconstructed scene interactively.


## 17. Bachelor Thesis Complete Version

```text
MVP
 ├── experiment management (Experiment, Metric)
 ├── reproducible configurations
 ├── automatic metrics collection
 ├── baseline and degradation curve
 ├── setting-by-setting analysis at reduced image count
 └── answer: can quality X be reached with ~0.7N images?
 ▼
Analysis → Conclusions
```


## 18. Out of Scope

* developing a new NVS algorithm from scratch,
* replacing COLMAP,
* a new neural rendering architecture,
* distributed GPU cluster management, Kubernetes, complex microservices,
* production authentication/authorization,
* mobile application.


## 19. Current Implementation Status

```text
[x] FastAPI application, PostgreSQL, SQLAlchemy, Alembic
[x] Project, image and video upload (FFmpeg frame extraction in the backend)
[x] ProcessingJob queue: atomic claim, complete/fail/retry, result upload,
    stale job requeue (JOB_STALE_HOURS), worker token (WORKER_TOKEN)
[x] Worker: test pipeline and 3dgs pipeline (COLMAP → 3DGS → result.zip)
[x] Automated tests (pytest; viewer self-tests), see docs/testing.md
[x] COLMAP reference reconstruction of South Building (pycolmap 4.2.1)
[x] gsplat rasterization + backward on CUDA (30 000-step runs, Kaggle T4)
[x] 3DGS training and evaluation (PSNR, SSIM, LPIPS, time, peak VRAM)
[x] Fixed test views and training subsets (uniform, nested)
[x] Rendering server (gsplat, JPEG frames over HTTP), covered by tests;
    run on Kaggle T4 (speed without network: docs/expL.md)
[x] Viewer: browser rendering and server mode, latency recording, horizon
    levelling, benchmark along the filming route
[x] Large result archives are uploaded in parts (Colab worker notebook)
[x] Experiment series A–G on South Building (50 models; PSNR per view in
    docs/data/psnr_per_view.csv)
[x] Second scene (own room video): corrected camera poses, series X
[x] Series Y: fewer frames on the corrected poses of the room

[ ] Experiment and Metric tables (results are in metrics.json files)
[ ] Worker with the 3dgs pipeline run on a GPU as a full job (claim →
    result). Its COLMAP and training steps already ran on a Colab T4,
    called directly from a notebook
[x] Rendering server over the internet together with the viewer (Colab T4,
    Cloudflare tunnel): latency measured on the filming route
[x] Shared viewing: cameras, names and markers of several people
[x] Launcher `scripts/start.py` and GPU connection from the web page
[x] Series Z: `grow_grad2d` 0.0004 at N = 112 / 100 / 75 on South Building
[ ] User testing: two of three participants done (25 December 2026)
[ ] Analysis and thesis text
```


## 20. Roadmap

```text
Phase 1  Backend foundation + job infrastructure          (done)
Phase 2  gsplat GPU test → first trained 3DGS model       (done)
Phase 3  Video upload, frame extraction, subsets          (done)
Phase 4  Evaluation pipeline and metrics                  (done)
Phase 5  Baseline and degradation curve (series A–C)      (done)
Phase 6  Settings at reduced image count (D, G, X–Z)      (in progress)
Phase 7  Rendering server + client viewer                 (implemented and measured;
                                                           user testing in progress)
Phase 8  Analysis and thesis text
```


## 21. Open Questions

1. Tolerance for "the same result": seed variance or a fixed threshold?
2. What exactly does the thesis assignment require regarding
   "AI model training for fast inference"?
