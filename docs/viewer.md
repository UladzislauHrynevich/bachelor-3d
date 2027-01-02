# Viewer (client-side 3DGS rendering)

Code: [`viewer/`](../viewer/). Start: `cd viewer && npm ci && npm run dev` → http://localhost:5173; `npm test` runs the self-checks of the modules without a browser.

Role in the thesis (author's decision, 2026-12-04): the client variant of the viewer (rendering in the browser), compared by latency with the server variant (gsplat rendering on a GPU in Colab/Kaggle, reached through a tunnel). Measured: motion-to-photon, frame render time / FPS, breakdown of the delay by stage.

Status: loading, camera pose control (x, y, z, yaw, pitch), recording of measurements to CSV, PLY cropping, server mode (frames from `render_server.py`) and an orbit along a fixed path for comparing the modes. Checked in headless Chromium without a GPU (SwiftShader), see section 4.

The interface is in English.

First view: without `?pose=` the camera is placed by the main part of the scene, leaving out the outermost 2 % of splats on each side of each axis. The default speed follows the same size. The crop box and the orbit still use the full bounds.

## 1. Overview

### Context

3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023) represents a scene as a set
of anisotropic 3D Gaussians: position, scale, rotation, opacity and colour in
the form of spherical harmonics coefficients. Scenes trained from photos or
video usually contain clutter: semi-transparent floaters and a distant
background that is not needed in the final scene.

### Goal

Build a browser tool that, without installation and without a CUDA GPU, can:

1. open a 3DGS scene in the common formats;
2. inspect it in real time;
3. remove unwanted Gaussians by region (bounding box) and by an opacity threshold;
4. save the result in the original format without losing attributes.

### Limits of the current version (MVP)

| Included | Not included (yet) |
|---|---|
| Viewing PLY, SPLAT, SPZ, KSPLAT, SOG | Editing formats other than PLY |
| Cropping by an axis-aligned box | Arbitrary box rotation, brush selection |
| Opacity filter | Undo/redo of single operations |
| PLY export that keeps all properties | Compression (SPZ/SOG) on export |

### Technologies

- **TypeScript + Vite**: build and dev server.
- **three.js**: scene and camera.
- **Spark** (`@sparkjsdev/spark`): Gaussian renderer for three.js, with sorting and loading of the formats.
- Own module `src/ply.ts`: reading, filtering and writing PLY.

## 2. Architecture

### Modules

| File | Purpose |
|---|---|
| `index.html` | Markup and styles: side panel, view area |
| `src/main.ts` | Scene, camera, UI, file loading, link between UI, filter and rendering |
| `src/ply.ts` | Pure functions without DOM/WebGL dependencies: `parsePly`, `filterPly`, `bounds` |
| `src/ply.test.ts` | Self-check of `ply.ts` on a synthetic file |
| `src/metrics.ts` | Per-frame measurements, CSV, mean / median / p95 |
| `src/metrics.test.ts` | Self-check of `metrics.ts`: CSV format and percentiles |
| `src/remote.ts` | Server mode: request URL, parsing of the timing headers, `RemoteView` (several requests at once, newest pose, late frames are dropped), orbit path |
| `src/inflight.ts` | How many requests to keep in flight: chosen from the measured RTT |
| `src/remote.test.ts` | Self-check of `remote.ts`: URL, headers, orbit |
| `src/route.ts`, `src/route.test.ts` | Filming route: pose by time, sideways shift, distance to the nearest filming camera; self-check |
| `src/session.ts`, `src/overlay.ts`, `src/session.test.ts` | Shared viewing: exchange of cameras and markers, drawing them over the frame; self-check |
| `src/avatar.ts`, `src/look.ts`, `src/look.test.ts` | Avatar from the name, mouse sensitivity; self-check |
| `src/download.ts`, `src/download.test.ts` | Downloading a scene with progress; self-check |
| `src/touch.ts`, `src/link.ts`, `src/touch.test.ts` | Touch control and double tap, parameters of the page address; self-check |
| `src/tilt.ts`, `src/tilt.test.ts` | Horizon levelling; self-check |
| `src/flight.ts`, `src/flight.test.ts` | Flight to a chosen place: pose by time; self-check |

`ply.ts` is kept separate from rendering on purpose: it can be tested in Node
and reused (for example in a CLI tool).

### Data flow

```
File (drag&drop / input)
  └─ ArrayBuffer
       ├─ parsePly ──► Ply { header, count, stride, offsets, body }
       │                 └─ bounds ──► slider ranges, camera framing
       └─ SplatMesh(fileBytes) ──► rendering of the original scene

Slider change
  ├─ at once: update the box (Box3Helper)
  └─ after 300 ms (debounce): filterPly(Ply, Filter) ──► new PLY bytes
                                 └─ new SplatMesh, the old one is released (dispose)

Export: filterPly ──► Blob ──► download of *_cropped.ply
```

### Key decisions

- **Non-destructive editing.** The original buffer does not change; the filter
  is always applied to the original. A reset only restores the parameters.
- **Filtering on the CPU over raw bytes.** Records are copied whole, so all
  properties are kept (including `f_rest_*`, normals and non-standard fields).
- **Coordinate system.** INRIA/COLMAP scenes have the Y axis pointing down. The
  scene and the box are in one group rotated by 180° around X, so the box is
  given in file coordinates and matches what is exported.
- **Recreating the SplatMesh** instead of Spark GPU modifiers: simpler, and what
  is seen is exactly what is exported. The price is a delay when large scenes
  are rebuilt (not measured in the browser yet).

## 3. PLY format and filtering algorithm

### Format

A 3DGS file in the INRIA format is a binary PLY (`binary_little_endian`) with one
element `vertex`. The header lists the properties in order; each Gaussian is a
record of fixed length (stride). The typical set (62 floats = 248 bytes):

| Properties | Meaning |
|---|---|
| `x y z` | centre |
| `nx ny nz` | normals (usually zeros) |
| `f_dc_0..2` | colour, SH degree 0 |
| `f_rest_0..44` | SH degrees 1–3 |
| `opacity` | opacity in logit space: α = 1 / (1 + e^(−v)) |
| `scale_0..2` | logarithm of the scale |
| `rot_0..3` | quaternion |

### Reading

1. Decode the first 64 KB as text and find `end_header\n`.
2. Go through the header lines: for each `property` of the element `vertex`
   remember the offset and add the size of the type to the stride.
3. The body is `count × stride` bytes right after the header.

Not supported (explicit error, the file opens for viewing only):
ASCII and big-endian, several elements, list properties.

### Filtering

For each record i (DataView, little-endian):

```
keep(i) = min ≤ (x,y,z) ≤ max  AND  opacity_logit ≥ logit(α_min)
```

The threshold is converted to a logit once: logit(α) = ln(α / (1 − α)).
The sigmoid then does not have to be computed for each Gaussian, and the result
is the same because the sigmoid is monotonic.

Records that pass are copied one after another into the output buffer; in the
header only `element vertex N` changes.

Complexity: O(n) in time and O(n) in memory (output buffer).

### Measurements

| Scene | Gaussians | Size | parse + bounds + filter (Node 20) | Left at α ≥ 0.1 |
|---|---|---|---|---|
| `point_cloud.ply` | 696 610 | 173 MB | ~104 ms | 409 455 (58.8 %) |

In this scene 41 % of the Gaussians have α < 0.1, so the opacity filter alone
makes the file almost half the size.

### Correctness check

`npm test` builds a synthetic PLY of 3 points and checks the count, the bounds,
cropping by the box and by α, reading the result again, and the refusal of an ASCII PLY.

## 4. Camera control and measurements

### Camera pose

Pose = position (x, y, z) in world coordinates + yaw and pitch in degrees (rotation order YXZ, yaw 0 looks along −Z, pitch is limited to ±89°). There is no roll.

| Input | Action |
|---|---|
| W / S, A / D | forward/back, left/right in the horizontal plane (by yaw) |
| Q / E | down / up |
| Shift | speed ×4 |
| + / − | base speed ×1.5 / ÷1.5 |
| speed field | base speed as a number, in scene units per second |
| mouse with the button held | yaw / pitch, 0.2° per pixel × "mouse sensitivity" (0.1 to 5, 1 by default, remembered in the browser; keep 1 when people are compared) |
| fields x, y, z, yaw, pitch | exact pose as numbers |
| double click / double tap | flight to that place of the scene |

If nothing is set, the base speed is half of the scene radius per second, and 1 in server mode without a local scene. Distant Gaussians inflate the radius and the speed becomes too high. For comparisons it must therefore be set explicitly: in the field or with the link parameter `?speed=2`. Loading a scene does not change a speed set this way.

### What is written to the CSV (one row per frame, buttons for recording and for downloading the CSV)

| Column | Meaning |
|---|---|
| `mode` | `client` or `server` |
| `t_ms` | client: `performance.now()` right after `renderer.render()`; server: the JPEG is decoded and drawn |
| `dt_ms` | interval between frames = 1000 / FPS. In server mode it is empty for the first frame and for a frame after a pause: while the camera stands still the server renders nothing, and this time counts neither in the FPS nor in the summary. Pause: the server is free and the pose does not change for 200 ms or longer |
| `cpu_render_ms` | client: duration of the `renderer.render()` call on the CPU; server: decoding + drawing the JPEG |
| `input_latency_ms` | from the earliest input event not drawn yet (`event.timeStamp`) to `t_ms`; empty if there was no input. In server mode an input that did not move the camera is not counted |
| `x … pitch_deg`, `splats` | the pose the frame was rendered for, and the number of Gaussians (0 in server mode, the scene is on the server) |
| `pose_latency_ms` | server only: the pose became current in the viewer → the frame with this pose is drawn (also works in the orbit, where there are no input events) |
| `rtt_ms`, `net_ms` | server only: request sent → response received; `net = rtt − server_ms` (network + tunnel + HTTP) |
| `server_ms`, `gpu_render_ms`, `readback_ms`, `encode_ms` | server only: headers `X-Server-Ms`, `X-Render-Ms`, `X-Readback-Ms`, `X-Encode-Ms` |
| `jpeg_bytes` | server only: frame size in bytes |
| `width`, `height` | size of the rendered frame in pixels |
| `in_flight` | server only: how many requests were allowed at once when this frame was requested (last column) |

Summary after the recording stops: mean, median (p50), p95 (nearest-rank method).

### Limits of the method (important for the methodology)

- `input_latency_ms` is input → **frame submitted to the GPU**, not input → photons on the screen. It does not include execution on the GPU, the browser compositor, vsync and monitor delay. A true motion-to-photon value needs an external measurement (for example a high-speed camera filming the hand and the screen).
- `cpu_render_ms` says almost nothing about the cost of rendering: WebGL runs asynchronously, and Spark sorts the Gaussians in a separate thread. In the trial run below `cpu_render_ms` ≈ 1 ms with a frame interval of ≈ 5 s. The main cost metric is `dt_ms`. GPU time can be measured with the extension `EXT_disjoint_timer_query_webgl2` (not implemented).
- While a key is held, only the press produces an event (repeats are ignored), so the keyboard latency is taken from the first frame after the press.

### Orbit (the same path for comparison)

The orbit button (`#orbit`) starts a recording and moves the camera along one circle around the scene centre (radius 0.8 × half of the bounding box diagonal, height 0.3 of the radius, always looking at the centre); the duration is given in seconds (20 by default). The recording stops at the end of the circle. The path is deterministic (`orbitPose` in `src/remote.ts`, covered by a test), so the client and server modes are compared on the same movement. In server mode without a local scene the centre is 3 units in front of the camera.

### Filming route (24.12.2026)

The route button (`#route`) moves the camera where the phone went (first circle, 43.6 s, filming speed) and records the same measurements. The shift field moves the camera sideways from the route, that is to novel views. The route is in `public/routes/room.json` and fits only the files `level_expX_*` and `level_expY_*`, which share the same coordinates. The HUD shows the distance to the nearest filming camera (the viewing direction is not considered); the summary contains the mean FPS, the worst 1 %, the resolution and the GPU.

### Flight to a chosen place (2.1.2027)

A double click or a double tap on the scene finds the surface under the cursor (the same way as for the markers, see "Shared viewing") and the camera flies to it in 1.5 s. It ends in 30 % of the original distance with the chosen point in the middle of the picture; another double click goes closer. The share is relative because the scale of a COLMAP scene is arbitrary. The camera moves along the ray to the point, so no other surface found by the ray lies in the way. A press of the mouse, a touch, a movement key or a typed pose stops the flight. If there is nothing under the cursor, the camera stays and the status says so. During the orbit and the filming route the double click does nothing, so that the measured path stays the same.

During shared viewing a double click still places a marker; Shift + double click flies. On a phone there is no flight during shared viewing.

It works in both modes. In server mode the start waits for the answer of `GET /pick`; if the user moves the camera or clicks elsewhere in the meantime, the answer is not used. The server did not have to change.

Checked on 2027-01-02 in headless Chromium without a GPU, on a synthetic scene (35,000 Gaussians, three cubes in front of a wall), in client mode and in server mode with the real request handler and the real `surface_depth`, but fake rendering: the chosen cube ended in the middle of the picture (within 1 px) at 30–32 % of the distance; also stopping, a click beside the scene, touch input of a Pixel 7, a levelled scene (client) and shared viewing (server). **Not verified:** a real trained scene, a real GPU server through the tunnel, a real phone.

### Horizon levelling (23.12.2026)

COLMAP axes are not tied to the vertical, so a scene can be tilted. Z / C rotate the scene around the viewing direction; the tilt is remembered for the file name. It works only in client mode. The tilt is reset before the filming route starts, because the route is recorded in file coordinates.

The filming route was used on the real model of the room in the viewing test on 2026-12-25. **Not verified:** horizon levelling on it.

### Trial run (check that it works, not a result)

Headless Chromium 1248 through playwright-core, **without a GPU** (SwiftShader, rendering on the CPU), window 1200×750, `point_cloud.ply` (696 610 Gaussians): the scene loaded and was drawn, the mouse changed the yaw, 15 frames were recorded, the CSV was downloaded (16 lines with the header). Frame interval p50 ≈ 5.5 s: this is the speed of software rendering and says nothing about a real GPU. Real measurements must be made in a normal browser with a GPU.

## 5. Server-side rendering (`gpu/render_server.py`)

Start: `gpu/kaggle.ipynb`, section 4 (Kaggle, GPU T4, Internet On, **interactive**). The server loads the `.ply` (INRIA format) to the GPU, warms up gsplat (the first call compiles the CUDA kernels), opens a Cloudflare quick tunnel, waits until the address works from outside, and prints the address, the token and a ready link to the viewer. If the tunnel goes down, it opens a new one and prints a new link.

| What | How |
|---|---|
| Request | `GET /render?token&x&y&z&yaw&pitch&w&h&fov&q`, the pose in the same coordinates as in the viewer |
| Response | JPEG + `X-Render-Ms` (rasterization, with `cuda.synchronize`), `X-Readback-Ms` (GPU → CPU), `X-Encode-Ms` (JPEG through Pillow), `X-Server-Ms` (the whole request on the server) |
| Network | computed by the client: total request time − `X-Server-Ms` = network + tunnel + TLS |
| Security | the tunnel address is public → random token for each start, parameter checks (finite numbers, w ≤ 1920, h ≤ 1080, pitch ±90) |
| Connection | HTTP/1.1 keep-alive; one GPU → requests are rendered one at a time (lock) |

Pose conversion: file point → viewer world `F = diag(1, −1, −1)` → three.js camera `Rᵀ(x − p)`, `R = Ry(yaw)·Rx(pitch)` → OpenCV for gsplat `D = diag(1, −1, −1)`. Checked by a test against three.js.

SH coefficients: `f_dc` + `f_rest` (stored by channel in INRIA files, `[N, 3, K−1]`) → `[N, K, 3]`, the SH degree follows from the number of `f_rest`.

**Verified on a GPU** 23.12.2026 (Kaggle, T4, five models): no errors, the frame was inspected. Speed without the internet: `docs/expL.md`.

### Server mode in the viewer (16.12.2026)

In the rendering panel choose the server mode (gsplat) and enter the URL and token printed by `render_server.py`, or open the link printed by the server: `#render=<url>&token=<token>` (the browser does not send the part after `#` to the host of the page; `?render=…&token=…` works too), optionally with `&pose=x,y,z,yaw,pitch`. The viewer sends the current pose, keeps several requests in flight and always asks for the newest pose (those in between are skipped). A frame that arrives after a newer one is not drawn. The frame size is a share of the window (100/75/50/25 %, 50 % by default) within 1920×1080 with the aspect ratio kept; on a phone it is a share of the physical pixels of the screen, because a phone window is only about 400 CSS pixels wide; the JPEG quality is set by a slider. After an error the next attempt comes no sooner than after 1 s. The HUD shows frames/s, RTT, network, GPU time and input → frame. Code: `src/remote.ts` (test `src/remote.test.ts`).

**How many requests at once (24.12.2026).** With one request the frame rate cannot exceed 1 / RTT. The list of requests in flight (or `?inflight=1…10|auto`) is on automatic by default. The viewer starts with one request and adds one at a time while the RTT stays near its minimum. When the RTT grows, the bottleneck is already the link or the GPU and extra requests only wait in a queue, so their number is reduced. For comparisons in the thesis the number can be fixed; it is written to the CSV (`in_flight`).

**Tunnel: HTTP/2 instead of QUIC (24.12.2026).** By default cloudflared connects to Cloudflare over QUIC. Frames from Colab then arrived at about 115 kB/s, although the link of the home computer is a hundred times faster. With `--protocol http2`, on the same machine and at the same time, a 1280×720 frame (135 kB) arrived in 0.26–0.46 s instead of 1.36–1.58 s (5 requests each, interleaved). `gpu/tunnel.py` now tries HTTP/2 first and QUIC if that fails. The reason for the slow QUIC is not known.

Measurement through a real tunnel: Colab (CPU, South Carolina, USA) → Chrome on the home computer, orbit 10 s, frame 1135×627, JPEG ≈ 106 kB, **fake rendering** of 13.5 ms instead of gsplat:

| Tunnel | Requests at once | Frames/s | Pose → frame p50, ms | RTT p50, ms |
|---|---|---|---|---|
| QUIC (before) | 1 | 0.9 · 0.9 | 2140 · 2135 | 1069 · 1067 |
| QUIC | auto | 1.0 | 2119 | 1064 |
| HTTP/2 | 1 | 4.0 | 467 | 235 |
| HTTP/2 | 4 | 14.8 | 254 | 229 |
| HTTP/2 | 8 | 30.5 | 246 | 232 |
| HTTP/2 (now) | auto (up to 10) | 28.5 · 27.8 | 242 · 244 | 231 · 231 |

The delay cannot fall below the RTT: to the USA it is about 230 ms, so the target of 100 ms cannot be reached at this distance. Colab chooses the region itself (Singapore also came up on the same day). Locally with an added delay of 65 ms (640×360): 9.2 → 52.7 frames/s, pose → frame p50 195 → 100 ms.

**How to measure:** the viewer window must be visible. Chrome slows a covered window down to one frame per second, and the CSV then contains pauses of 1–2 s with a normal RTT.

**Found during the check: Nagle delay.** The check used the same HTTP handler as the server (`make_handler`), but with fake rendering (a Pillow image, 16 ms) on localhost and the viewer in headless Chromium. The network part (`rtt − server`) was ≈ 47 ms per frame even on localhost: with keep-alive the headers and the body leave in two writes, and Nagle's algorithm waits for the client's delayed ACK (~40 ms). `disable_nagle_algorithm = True` (TCP_NODELAY) was added to the handler; after that the network part was ≈ 5–6 ms and the frame rate rose from ≈ 12 to ≈ 25 frames/s (the limit is the fake 16 ms of rendering). This matters for the thesis: without the fix the server variant would lose to the client one because of a socket setting, not because of the architecture.

**Not verified:** real gsplat on a GPU through the tunnel together with the viewer; all numbers in this section were obtained with fake rendering. HTTP/2 and QUIC were not compared on Kaggle.

### Shared viewing (24.12.2026, prototype)

Several people open one link, see each other's cameras in the scene and point at places in it. `render_server.py` prints the link under the heading "SPOLOČNÁ PREHLIADKA".

| Start | Suitable for |
|---|---|
| `python gpu/render_server.py <scene.ply> --tunnel` | participants need nothing, the frames come from the server; everyone who knows the link sees the scene |
| `python gpu/render_server.py --session-only --tunnel` | no GPU and no model: everyone opens **the same** file in client mode, only poses, names and markers go through the server |

- Participants in both modes can be in one session: the coordinates are shared (file coordinates after the 180° rotation around X, without manual horizon levelling).
- With a `--session-only` server the link opens client mode and asks for the scene file. If someone switches to server mode, the viewer finds out from `/health` that there are no frames and goes back to client mode.
- The bare server address opens a short page that says which link to use. The token is not on it.
- Each person is a circle with an emoji or the first letter of the name; the wire camera shows where they look. Someone outside the frame is shown at its edge with an arrow. The emoji is the first character of the name, chosen under "Together"; the server only sees a name.
- A double click or double tap places a marker on the surface, one per person (Shift + double click flies to the place instead). If the marker is outside the frame, an arrow at the edge shows where to turn.
- Exchange: `POST /session` about 10 times per second, up to 3 requests at once, the response contains the state of the others (`gpu/session.py`). Up to 8 people. Whoever does not respond for 10 s disappears together with the marker. Everything is only in memory.
- Point under the cursor: in client mode a ray against the Gaussians (opacity from 0.5), in server mode `GET /pick`: the depth at which the ray has lost half of its light (`surface_depth`, on the CPU, about 75 ms for 700,000 synthetic Gaussians).
- In server mode the cameras and markers are drawn for the pose of the displayed frame, not for the current one, so they do not drift from the image during movement.

Limits: in server mode the browser has no depth, so cameras and markers are visible through objects; the camera icon has a constant size on the screen. The program does not check that everyone in client mode has opened the same file. Turn shared viewing off for speed measurements.

On 2026-12-25 two people on two computers used it over the internet on the real model of the room, in client mode and in server mode with gsplat on a GPU.

Checked in headless Chromium on a synthetic room with fake rendering: three participants (client mode, server mode and a Pixel 7 emulation), the markers were on the chosen objects for everyone, also after horizon levelling; leaving and closing the page remove the participant. On one computer with an added delay of 100 ms per request, a camera change reached the second participant in 112–207 ms, median 151 ms (30 measurements, until the response was received, without the smoothing on the screen).

**Fixed on 2026-12-25: marker beside the object.** In the viewing test in server mode the marker lay on the pot for the person who placed it and beside the pot for the other one. `/pick` returned the mean depth of all Gaussians on the ray (gsplat `ED`), which lies between fog, the object and the wall behind it. The owner does not see the error, because the point stays on their own ray. On a synthetic scene with fog, an object and a wall the mean depth gives the same symptom, the new depth lies on the object. On 2026-12-27 it was checked on the real room model, on a Colab T4 with two clients in one browser: the marker lay on the object in both windows for 5 of 5 objects.

Checked on 2026-12-25 in headless Chromium with a real `--session-only` server and two participants: the link, the return from server mode, the sensitivity (100 px: 20° at 1, 50 px: 20° at 2), avatars inside and outside the frame. A server-mode link with fake rendering and the columns of the CSV work as before.

**Not verified:** the new `/pick` with two people on two computers, three or more people at once on real computers, Firefox and Safari, shared viewing on a real phone, the effect on the frame rate on an ordinary computer.

### Viewer on other devices

`.github/workflows/viewer-pages.yml` publishes the viewer on GitHub Pages: https://uladzislauhrynevich.github.io/bachelor-3d/ (to be enabled once: Settings → Pages → Source: GitHub Actions). The page contains only the program, no scenes. A scene can be opened in two ways: with the link of the rendering server (the model stays in the GPU session, only frames leave it; whoever knows the link sees the scene while the server runs) or by choosing a file on the device itself (the file is not sent anywhere).

On a narrow screen a menu button opens the panel. One finger rotates, two fingers move: spread them to go forward, drag them together to go sideways and up/down. The status (download progress, errors) is also shown over the scene, because the panel is closed.

Checked on one real phone on 2026-12-27 (Honor 600 Lite, Chrome, rendering on the phone, 1.54 million Gaussians): the gestures work, about 11 frames per second at 763×254, with a pause longer than 250 ms about once a second; the cause is not known. **Not verified:** server mode on a real phone, Safari. Before that, checked in headless Chromium with the sizes and touch input of a Pixel 7 (portrait and landscape) and an iPhone 14, on a synthetic scene and with fake rendering: look, move, menu, turning the phone, download progress, a missing scene, frame size. The emulation says nothing about the memory or the speed of a real phone.

Connection with the backend (`?scene=`, `--job`): [integration.md](integration.md).
