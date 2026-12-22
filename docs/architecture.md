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
                 │ Swagger UI        │
                 │ Upload / status   │
                 │ Viewer (camera    │
                 │ control, frames)  │
                 └─────────┬─────────┘
                           │ HTTP/API
                           ▼
                 ┌───────────────────┐
                 │  FASTAPI BACKEND  │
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
                                   │ (Colab / Kaggle) │
                                   │                  │
                                   │ FFmpeg frames    │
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
                                   │ trained scene    │
                                   │ camera pose →    │
                                   │ rendered frame   │
                                   └────────┬─────────┘
                                            │ frames
                                            ▼
                                          CLIENT
```

The GPU worker pulls jobs from the backend. Because of this, the GPU
environment (Google Colab, Kaggle, a university server) can be changed
without changing the backend.


## 5. Main Components

### 5.1 Client

Responsibilities:

* create projects,
* upload images or video,
* display processing status and errors,
* display experiment results,
* send virtual camera poses to the rendering server,
* display the rendered frames.

The client does not render the 3DGS scene itself and does not
communicate with GPU workers.

During early development, Swagger UI is used as the client.

### 5.2 FastAPI Backend

Responsibilities:

* expose the HTTP API,
* validate requests,
* manage projects, images and videos,
* manage processing jobs,
* communicate with the persistence layer,
* receive and store processing results,
* provide metadata and results to the client and the rendering server.

The backend does not contain COLMAP, 3DGS or rendering logic.

### 5.3 GPU Worker

Responsibilities:

* claim queued jobs,
* download input data (ZIP),
* extract frames from video (FFmpeg),
* build training subsets,
* estimate camera poses (COLMAP),
* train 3DGS (gsplat),
* evaluate on held-out test views,
* upload the result archive and report completion or failure.

### 5.4 Rendering Server

Responsibilities:

* load a trained 3DGS scene,
* receive a camera pose from the client,
* render the corresponding novel view,
* return the frame to the client.

The exact transport (single frames vs. stream) and hardware are TBD.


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
status
worker
created_at
started_at
finished_at
error
result_path
```

States:

```text
queued ──claim──▶ processing ──result + complete──▶ completed
   ▲                   │
   └──────retry─── failed ◀──fail──┘
```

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
Upload (images or MP4)
     │
     ▼
Frame extraction (FFmpeg, frame_count)
     │
     ▼
Train / test split
(fixed test views, gap around test frames
 to avoid leakage between neighbouring video frames)
     │
     ▼
Training subsets (N, 0.9N, ..., 0.5N)
     │
     ▼
COLMAP: feature extraction → matching → sparse reconstruction
     │
     ▼
3DGS training (gsplat, checkpoints)
     │
     ▼
Evaluation on test views (PSNR, SSIM, LPIPS)
     │
     ▼
Result archive: model, metrics.json, config, logs
     │
     ▼
Backend → Rendering server
```

Planned video API:

```text
POST /projects/{project_id}/video
  video        MP4 file
  frame_count  number of frames to extract
```

Proposed limits (not final): `DEFAULT_FRAME_COUNT = 300`,
`MAX_FRAME_COUNT = 2000`, maximum upload size 2 GB. Frame extraction
runs asynchronously, not inside the HTTP request.


## 10. API (current)

```text
POST /projects
POST /projects/{project_id}/images
GET  /projects/{project_id}/input

POST /projects/{project_id}/process

POST /processing-jobs/claim
POST /processing-jobs/{job_id}/complete
POST /processing-jobs/{job_id}/fail
POST /processing-jobs/{job_id}/retry
POST /processing-jobs/{job_id}/result
GET  /processing-jobs/{job_id}
GET  /processing-jobs/{job_id}/result
```


## 11. Logging and Metrics

Raw logs are stored as files:

```text
logs/
├── colmap.log
├── gaussian.log
└── evaluation.log
```

Structured metrics are stored per experiment (`metrics.json` in the
result archive, later the Metric table) so they can be queried and
exported for analysis.


## 12. Interactive Rendering

Rendering of novel views runs on a separate rendering server.

```text
Client                       Rendering server
  │   camera pose                 │
  │   (x, y, z, yaw, pitch)       │
  ├──────────────────────────────▶│
  │                               │ render trained 3DGS scene
  │        rendered frame         │
  │◀──────────────────────────────┤
```

Open points: hardware of the rendering server (GPU or not), transport
(individual frames vs. stream), target frame rate.


## 13. Experimental Design

```text
1. Baseline         N images, default settings        → quality X
2. Seed variance    baseline × 3 seeds                → tolerance for "same X"
3. Degradation      0.9N ... 0.5N, default settings   → how much quality drops
4. One-at-a-time    0.7N, change one setting at a time→ effect of each setting
5. Combination      0.7N, best settings combined      → is X reached?
                    then: smallest fraction of N that still reaches X
6. Cost             training time, peak GPU memory vs. baseline
```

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
- neighbouring video frames of test views are excluded from training,
- the main series uses camera poses from the full COLMAP reconstruction,
  so only the effect of 3DGS training is measured; a separate series
  runs COLMAP on each subset to show the real user scenario,
- resolution, preprocessing, seeds, software versions and GPU model are
  recorded for every run,
- training time is compared only between runs on the same GPU type,
- improvements are claimed only with experimental evidence; failed
  attempts are documented.


## 14. Measurements

| Category        | Metric                                      |
|-----------------|---------------------------------------------|
| Visual quality  | PSNR, SSIM, LPIPS, visual inspection        |
| Training cost   | training time, peak GPU memory              |
| Pose estimation | registered cameras, reprojection error      |
| Representation  | number of Gaussians, model size             |
| Rendering       | frame time on the rendering server (secondary) |


## 15. GPU Environment

- Main environment: Google Colab; backup: Kaggle.
- Sessions can time out and the file system is temporary → checkpoints
  and results are saved persistently (Drive / Kaggle datasets / upload
  to backend).
- Two GPUs on Kaggle do not provide combined memory to one process.
- Last verified state: `PyTorch 2.14.1+cu130`, `CUDA: True`,
  `gsplat 1.5.3` (installed via pip). CUDA rasterization and backward
  pass are not verified yet.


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
[x] Project model + project creation with storage directories
[x] Image model + image upload and validation
[x] ProcessingJob model and job API (claim/complete/fail/retry/result)   *
[x] Worker: end-to-end test job (result = metadata ZIP, not a 3DGS model) *
[x] 11 automated tests                                                    *
[x] Manual COLMAP run on South Building: 128/128 cameras,
    ~84,573 points, mean reprojection error ~0.61 px
[x] gsplat 1.5.3 installed in Colab, CUDA available

[~] COLMAP integration in worker/pipeline.py (preliminary code)
[ ] gsplat rasterization + backward test
[ ] First trained 3DGS model
[ ] Video upload + FFmpeg frame extraction
[ ] Train/test split and image subsets
[ ] Evaluation (PSNR, SSIM, LPIPS, time, GPU memory)
[ ] Experiment and Metric models
[ ] Rendering server
[ ] Client viewer
[ ] Experiments and analysis

* implemented locally, must be pushed to this repository
```


## 20. Roadmap

```text
Phase 1  Backend foundation + job infrastructure          (done)
Phase 2  gsplat GPU test → first trained 3DGS model
Phase 3  Video upload, frame extraction, subsets
Phase 4  Evaluation pipeline and metrics
Phase 5  Baseline X, degradation curve N ... 0.5N
Phase 6  Setting-by-setting search at 0.7N, combination
Phase 7  Rendering server + client viewer
Phase 8  Analysis and thesis text
```


## 21. Open Questions

1. Which scene and which N is the baseline: South Building (128 images)
   or own video?
2. Tolerance for "the same result": seed variance or a fixed threshold?
3. Camera poses for test views: one full COLMAP reconstruction, or
   per-subset COLMAP with alignment?
4. Rendering server: hardware (own GPU?) and transport to the client.
5. GPU infrastructure for final experiments (university server?).
6. What exactly does the thesis assignment require regarding
   "AI model training for fast inference"?