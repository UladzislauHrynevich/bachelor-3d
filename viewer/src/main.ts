import * as THREE from "three";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import { parsePly, filterPly, bounds, type Ply, type Filter } from "./ply";
import { Recorder, type Pose, type SummaryKey } from "./metrics";
import { routePose, routeSeconds, shiftLeft, novelty, type Route } from "./route";
import { RemoteView, MAX_IN_FLIGHT, orbitPose, type Orbit, type RenderParams } from "./remote";
import { rollScene } from "./tilt";
import { twoFingers, type Point } from "./touch";
import { linkParams } from "./link";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const view = $("view"), status = $("status"), edit = $<HTMLFieldSetElement>("edit"), hud = $("hud");
const opacityInput = $<HTMLInputElement>("opacity"), showBox = $<HTMLInputElement>("showBox");
const recBtn = $<HTMLButtonElement>("rec"), csvBtn = $<HTMLButtonElement>("csv");
const modeSel = $<HTMLSelectElement>("mode"), srvUrl = $<HTMLInputElement>("srv-url"), srvToken = $<HTMLInputElement>("srv-token");
const srvQ = $<HTMLInputElement>("srv-q"), srvScale = $<HTMLSelectElement>("srv-scale"), srvInFlight = $<HTMLSelectElement>("srv-inflight"), remoteCanvas = $<HTMLCanvasElement>("remote");
const orbitBtn = $<HTMLButtonElement>("orbit"), orbitSec = $<HTMLInputElement>("orbit-sec");

const renderer = new THREE.WebGLRenderer({ antialias: false });
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, 1, 0.01, 1000);
scene.add(new SparkRenderer({ renderer }));

// INRIA/COLMAP splats are Y-down: flip the whole content group, box helper included, so the box stays in file coords
const content = new THREE.Group();
const FLIP = new THREE.Quaternion(1, 0, 0, 0);
let tilt = new THREE.Quaternion(); // user levelling on top of the flip, see tilt.ts
content.quaternion.copy(FLIP);
scene.add(content);
const boxHelper = new THREE.Box3Helper(new THREE.Box3(), 0xffaa00);
content.add(boxHelper);

let mesh: SplatMesh | null = null;
let ply: Ply | null = null;
let fileName = "";
let full: Pick<Filter, "min" | "max"> = { min: [0, 0, 0], max: [0, 0, 0] };
const filter: Filter = { min: [0, 0, 0], max: [0, 0, 0], minOpacity: 0 };

// ---- camera pose: position (x, y, z) in world coords + yaw/pitch in degrees; yaw 0 looks down −Z ----
const pose: Pose = { x: 0, y: 0, z: 5, yaw: 0, pitch: 0 };
let speed = 1; // world units per second, set from scene size on load; +/- change it
let keepSpeed = false; // speed typed in the panel or given as ?speed=: loading a scene does not change it
let keepPose = false; // ?pose= given: loading a scene does not move the camera
const keys = new Set<string>();
let pendingInput: number | null = null; // timeStamp of the oldest input event not yet rendered

function noteInput(e: Event) { if (pendingInput === null) pendingInput = e.timeStamp; }

function applyPose() {
  pose.pitch = Math.max(-89, Math.min(89, pose.pitch));
  camera.position.set(pose.x, pose.y, pose.z);
  camera.rotation.set(THREE.MathUtils.degToRad(pose.pitch), THREE.MathUtils.degToRad(pose.yaw), 0, "YXZ");
}

function lookAt(from: THREE.Vector3, to: THREE.Vector3) {
  const d = to.clone().sub(from);
  Object.assign(pose, {
    x: from.x, y: from.y, z: from.z,
    yaw: THREE.MathUtils.radToDeg(Math.atan2(-d.x, -d.z)),
    pitch: THREE.MathUtils.radToDeg(Math.atan2(d.y, Math.hypot(d.x, d.z))),
  });
}

const poseInputs = (["x", "y", "z", "yaw", "pitch"] as const).map((k) => {
  const input = $<HTMLInputElement>(`pose-${k}`);
  input.oninput = (e) => { const v = Number(input.value); if (Number.isFinite(v)) { pose[k] = v; noteInput(e); } };
  return [k, input] as const;
});
const speedInput = $<HTMLInputElement>("speed");
function setSpeed(v: number, keep = keepSpeed) {
  if (!Number.isFinite(v) || v <= 0) return;
  speed = v;
  keepSpeed = keep;
  if (document.activeElement !== speedInput) speedInput.value = String(+v.toPrecision(3));
}
speedInput.oninput = () => setSpeed(Number(speedInput.value), true);
function showPose() {
  for (const [k, input] of poseInputs) if (document.activeElement !== input) input.value = pose[k].toFixed(k === "yaw" || k === "pitch" ? 1 : 3);
}

// listeners on #view, not the WebGL canvas: in server mode the canvas is hidden under the JPEG canvas
const pointers = new Map<number, Point>();
view.addEventListener("pointerdown", (e) => { view.setPointerCapture(e.pointerId); pointers.set(e.pointerId, { x: e.clientX, y: e.clientY }); });
for (const type of ["pointerup", "pointercancel"] as const) view.addEventListener(type, (e) => pointers.delete(e.pointerId));
view.addEventListener("pointermove", (e) => {
  const last = pointers.get(e.pointerId);
  if (!last) return;
  const now = { x: e.clientX, y: e.clientY };
  const other = [...pointers].find(([id]) => id !== e.pointerId)?.[1];
  if (other) { // two fingers: apart = forward, sliding together = sideways and up/down
    const g = twoFingers(last, now, other);
    step(g.forward * speed / 100, g.right * speed / 100, g.up * speed / 100); // 100 px = one second of WASD
  } else {
    pose.yaw -= (now.x - last.x) * 0.2;
    pose.pitch -= (now.y - last.y) * 0.2;
  }
  pointers.set(e.pointerId, now);
  noteInput(e);
});
addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement || e.ctrlKey || e.metaKey) return;
  if (!e.repeat) noteInput(e);
  if (e.code === "Equal" || e.code === "NumpadAdd") setSpeed(speed * 1.5);
  if (e.code === "Minus" || e.code === "NumpadSubtract") setSpeed(speed / 1.5);
  keys.add(e.code);
});
addEventListener("keyup", (e) => keys.delete(e.code));
addEventListener("blur", () => keys.clear());

// ---- horizon levelling (client mode only: the render server does not know the tilt) ----
const tiltKey = () => `tilt:${fileName}`;
function setTilt(q: THREE.Quaternion, pos: THREE.Vector3) {
  tilt = q;
  content.quaternion.copy(tilt).multiply(FLIP);
  content.updateMatrixWorld();
  [pose.x, pose.y, pose.z] = pos.toArray();
}
function roll(deg: number) {
  const next = rollScene(tilt, new THREE.Vector3(pose.x, pose.y, pose.z), pose.yaw, deg);
  setTilt(next.tilt, next.pos);
}
function resetTilt() {
  setTilt(new THREE.Quaternion(), new THREE.Vector3(pose.x, pose.y, pose.z).applyQuaternion(tilt.clone().invert()));
}
/** Camera position in the coordinates of the file, i.e. without the user levelling. */
function filePose(): Pose {
  const p = new THREE.Vector3(pose.x, pose.y, pose.z).applyQuaternion(tilt.clone().invert());
  return { ...pose, x: p.x, y: p.y, z: p.z };
}
function saveTilt() { try { localStorage.setItem(tiltKey(), JSON.stringify(tilt.toArray())); } catch { /* storage blocked: tilt lasts until reload */ } }
function restoreTilt() {
  resetTilt();
  if (serverMode) return;
  try {
    const q = JSON.parse(localStorage.getItem(tiltKey()) ?? "null");
    if (Array.isArray(q) && q.length === 4 && q.every(Number.isFinite)) {
      const t = new THREE.Quaternion().fromArray(q).normalize();
      setTilt(t, new THREE.Vector3(pose.x, pose.y, pose.z).applyQuaternion(t));
    }
  } catch { /* no saved tilt */ }
}
addEventListener("keyup", (e) => { if (e.code === "KeyZ" || e.code === "KeyC") saveTilt(); });
$("tilt-reset").onclick = () => { resetTilt(); saveTilt(); };

function move(dtSec: number) {
  const z = (keys.has("KeyC") ? 1 : 0) - (keys.has("KeyZ") ? 1 : 0);
  if (z && !serverMode) roll(z * 15 * dtSec * (keys.has("ShiftLeft") ? 3 : 1));
  const f = (keys.has("KeyW") ? 1 : 0) - (keys.has("KeyS") ? 1 : 0);
  const r = (keys.has("KeyD") ? 1 : 0) - (keys.has("KeyA") ? 1 : 0);
  const u = (keys.has("KeyE") ? 1 : 0) - (keys.has("KeyQ") ? 1 : 0);
  if (!f && !r && !u) return;
  const d = speed * dtSec * (keys.has("ShiftLeft") ? 4 : 1);
  step(f * d, r * d, u * d);
}

/** Moves the camera relative to its heading, in world units. */
function step(forward: number, right: number, up: number) {
  const yaw = THREE.MathUtils.degToRad(pose.yaw);
  pose.x += -Math.sin(yaw) * forward + Math.cos(yaw) * right;
  pose.z += -Math.cos(yaw) * forward - Math.sin(yaw) * right;
  pose.y += up;
}

// ---- render loop + measurements ----
const recorder = new Recorder();
let recording = false, lastFrame = 0, hudFrames = 0, hudCpu = 0, hudStart = 0, hudLatency = 0;

function resize() {
  renderer.setSize(view.clientWidth, view.clientHeight);
  camera.aspect = view.clientWidth / view.clientHeight;
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();
$("panel-toggle").onclick = () => { document.body.classList.toggle("panel-open"); resize(); }; // button visible on narrow screens only
applyPose();

// ---- server rendering (gpu/render_server.py) ----
const remote = new RemoteView(remoteCanvas, "", "");
let serverMode = false, lastDrawn = 0;
const MAX_W = 1920, MAX_H = 1080; // render_server.py limits

function remoteParams(): RenderParams {
  const s = Number(srvScale.value);
  const w = view.clientWidth * s, h = view.clientHeight * s;
  const k = Math.min(1, MAX_W / w, MAX_H / h); // keep the aspect ratio inside the server limits
  return { w: Math.max(16, w * k), h: Math.max(16, h * k), fov: camera.fov, q: Number(srvQ.value) };
}

function setMode(m: string) {
  serverMode = m === "server";
  if (serverMode) resetTilt();
  modeSel.value = serverMode ? "server" : "client";
  remoteCanvas.hidden = !serverMode;
  if (serverMode) $("drop").hidden = true; // the scene lives on the server, no local file needed
  renderer.domElement.style.visibility = serverMode ? "hidden" : "visible";
  remote.base = srvUrl.value.trim();
  remote.token = srvToken.value.trim();
  const n = Math.round(Number(srvInFlight.value)); // "auto" → NaN
  remote.fixedLimit = n >= 1 ? Math.min(MAX_IN_FLIGHT, n) : null;
  remote.invalidate();
  lastDrawn = 0;
  if (serverMode && !remote.base) status.textContent = "Серверный режим: укажи адрес render-сервера и токен.";
}
modeSel.onchange = () => setMode(modeSel.value);
srvUrl.onchange = srvToken.onchange = srvQ.onchange = srvScale.onchange = srvInFlight.onchange = () => setMode(modeSel.value);

remote.onFrame = (f) => {
  const dt = lastDrawn && !f.afterPause ? f.drawnAt - lastDrawn : null; // standing still is not a slow frame
  lastDrawn = f.drawnAt;
  const rtt = f.receivedAt - f.sentAt;
  const sample = {
    t: f.drawnAt, dt, cpu: f.drawnAt - f.receivedAt, inputLatency: f.inputAt === null ? null : f.drawnAt - f.inputAt,
    pose: f.pose, splats: 0, width: f.width, height: f.height, mode: "server" as const, // the rendered pose, not the current one
    remote: {
      poseLatency: f.drawnAt - f.poseSetAt, rtt, net: f.timings.server === null ? null : rtt - f.timings.server,
      server: f.timings.server, gpuRender: f.timings.render, readback: f.timings.readback, encode: f.timings.encode, bytes: f.bytes, inFlight: f.inFlight,
    },
  };
  if (recording) recorder.add(sample);
  hudFrames++; hudCpu += sample.cpu; hudRtt = rtt; hudNet = sample.remote.net; hudGpu = f.timings.render;
  if (sample.inputLatency !== null) hudLatency = sample.inputLatency;
};

// ---- benchmark orbit: the same deterministic path in both modes ----
let orbit: (Orbit & { start: number }) | null = null;

function startOrbit(now: number) {
  let c: THREE.Vector3, radius: number;
  if (ply || mesh) {
    const b = ply ? new THREE.Box3(new THREE.Vector3(...full.min), new THREE.Vector3(...full.max)).applyMatrix4(content.matrixWorld)
                  : mesh!.getBoundingBox(true).applyMatrix4(content.matrixWorld);
    c = b.getCenter(new THREE.Vector3());
    radius = b.getSize(new THREE.Vector3()).length() / 2 * 0.8 || 1;
  } else { // server mode without a local scene: orbit around the point 3 units in front of the camera
    const dir = new THREE.Vector3(0, 0, -1).applyEuler(camera.rotation);
    c = camera.position.clone().addScaledVector(dir, 3);
    radius = 3;
  }
  const height = radius * 0.3;
  orbit = { cx: c.x, cy: c.y, cz: c.z, radius, height, periodSec: Math.max(2, Number(orbitSec.value) || 20), start: now };
  if (!recording) recBtn.click();
  orbitBtn.textContent = "Облёт…";
  orbitBtn.disabled = true;
}

function stepOrbit(now: number) {
  if (!orbit) return;
  const t = (now - orbit.start) / 1000;
  if (t >= orbit.periodSec) {
    orbit = null;
    orbitBtn.textContent = "Облёт";
    orbitBtn.disabled = false;
    if (recording) recBtn.click();
    return;
  }
  Object.assign(pose, orbitPose(orbit, t));
}
orbitBtn.onclick = () => startOrbit(performance.now());

// ---- benchmark route: the path of the filming camera, at filming speed ----
const routeBtn = $<HTMLButtonElement>("route");
const routeShift = $<HTMLInputElement>("route-shift");
let route: (Route & { start: number; shift: number }) | null = null;
let filmed: Route | null = null; // loaded once: also gives the distance to the nearest filmed camera in the HUD
const loadRoute = async () => {
  if (filmed) return filmed;
  const res = await fetch("routes/room.json");
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return (filmed = (await res.json()) as Route);
};
loadRoute().catch(() => { /* no route shipped: the button reports it */ });
const onFilmedScene = () => !!filmed && !serverMode && !!mesh && new RegExp(filmed.scene).test(fileName);

routeBtn.onclick = async () => {
  if (route) return endRoute(); // second click stops early
  if (orbit) return;
  if (!serverMode && !mesh) { status.textContent = "Сначала загрузи сцену."; return; }
  try {
    const r = await loadRoute();
    if (!serverMode && !onFilmedScene()) {
      status.textContent = `Маршрут снят для другой сцены: ${r.name}. Файл должен называться ${r.scene}….ply`;
      return;
    }
    if (recording) recBtn.click(); // the benchmark starts with an empty recording
    if (!serverMode) resetTilt(); // the route is in the coordinates of the file, without the user levelling
    route = { ...r, start: performance.now(), shift: Number(routeShift.value) || 0 };
    recBtn.click();
    orbitBtn.disabled = true;
    routeBtn.textContent = "Стоп маршрут";
  } catch (e) { status.textContent = `Маршрут не загрузился: ${(e as Error).message}`; }
};
function endRoute() {
  route = null;
  routeBtn.textContent = "Маршрут съёмки";
  orbitBtn.disabled = false;
  if (recording) recBtn.click();
}
function stepRoute(now: number) {
  if (!route) return;
  const t = (now - route.start) / 1000;
  if (t >= routeSeconds(route)) return endRoute();
  Object.assign(pose, shiftLeft(routePose(route, t), route.shift));
}

/** What the measurement was taken on: without it an FPS number cannot be compared. */
function setup(): string {
  const gl = renderer.getContext(), ext = gl.getExtension("WEBGL_debug_renderer_info");
  const size = serverMode ? `${remoteCanvas.width}×${remoteCanvas.height}` : `${renderer.domElement.width}×${renderer.domElement.height}`;
  const gpu = serverMode ? "GPU сервера" : String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
  const n = serverMode ? "" : ` · ${(mesh?.packedSplats?.numSplats ?? 0).toLocaleString()} сплатов`;
  return `${size}${n}\n${gpu}`;
}

let hudRtt = 0, hudNet: number | null = null, hudGpu: number | null = null;
renderer.setAnimationLoop((now: number) => {
  const dt = lastFrame ? now - lastFrame : 0;
  lastFrame = now;
  if (orbit) stepOrbit(now); else if (route) stepRoute(now); else move(dt / 1000);
  applyPose();
  if (serverMode) {
    remote.tick(pose, remoteParams(), now, pendingInput);
    pendingInput = null;
  } else {
    const t0 = performance.now();
    renderer.render(scene, camera);
    const t = performance.now();
    // shortcut: latency is input event → render() submitted on the CPU, not → photons on screen; real motion-to-photon needs an external camera
    const inputLatency = pendingInput === null ? null : t - pendingInput;
    pendingInput = null;
    if (recording) recorder.add({ t, dt, cpu: t - t0, inputLatency, pose: { ...pose }, splats: mesh?.packedSplats?.numSplats ?? 0,
      width: renderer.domElement.width, height: renderer.domElement.height, mode: "client" });
    hudFrames++; hudCpu += t - t0;
    if (inputLatency !== null) hudLatency = inputLatency;
  }

  if (now - hudStart >= 500) {
    const fps = (hudFrames * 1000 / (now - hudStart)).toFixed(0);
    const rec = recording ? ` · REC ${recorder.samples.length}` : "";
    const f = (v: number | null) => (v === null ? "—" : v.toFixed(1));
    hud.textContent = serverMode
      ? `SERVER ${fps} FPS · RTT ${hudRtt.toFixed(0)} ms (сеть ${f(hudNet)}, GPU ${f(hudGpu)}) · input→кадр ${hudLatency.toFixed(0)} ms · запросов ${remote.limit}${remote.lastError ? " · ОШИБКА: " + remote.lastError.slice(0, 60) : ""}${rec}`
      : `CLIENT ${fps} FPS · CPU ${(hudCpu / Math.max(1, hudFrames)).toFixed(1)} ms · input→frame ${hudLatency.toFixed(1)} ms${onFilmedScene() ? ` · до камеры съёмки ${novelty(filmed!, filePose()).toFixed(2)}` : ""}${rec}`;
    hudFrames = 0; hudCpu = 0; hudStart = now;
    showPose();
  }
});

recBtn.onclick = () => {
  recording = !recording;
  recBtn.textContent = recording ? "Стоп" : "Запись";
  if (recording) { recorder.clear(); csvBtn.disabled = true; return; }
  csvBtn.disabled = !recorder.samples.length;
  const fmt = (s: ReturnType<Recorder["summary"]>) => s ? `среднее ${s.mean.toFixed(1)} · p50 ${s.p50.toFixed(1)} · p95 ${s.p95.toFixed(1)} мс (n=${s.n})` : "нет данных";
  const fps = recorder.fps();
  const rows: [string, SummaryKey][] = serverMode
    ? [["кадр", "dt"], ["поза→кадр", "poseLatency"], ["ввод→кадр", "inputLatency"], ["RTT", "rtt"], ["сеть", "net"], ["сервер", "server"], ["GPU-рендер", "gpuRender"], ["декод+вывод", "cpu"]]
    : [["кадр", "dt"], ["CPU", "cpu"], ["ввод→кадр", "inputLatency"]];
  status.textContent = `${serverMode ? "Сервер" : "Клиент"} · записано кадров: ${recorder.samples.length}\n${fps ? `FPS: средний ${fps.mean.toFixed(1)} · худший 1 % ${fps.low1.toFixed(1)}\n` : ""}${setup()}\n` + rows.map(([n, k]) => `${n}: ${fmt(recorder.summary(k))}`).join("\n");
};
csvBtn.onclick = () => {
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  download(new Blob([recorder.toCsv()], { type: "text/csv" }), `${fileName.replace(/\.\w+$/, "") || "scene"}_${serverMode ? "server" : "client"}_${stamp}.csv`);
};

function download(blob: Blob, name: string) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  a.click();
  URL.revokeObjectURL(a.href);
}

// ---- loading ----
async function show(bytes: Uint8Array, name: string) {
  const next = new SplatMesh({ fileBytes: bytes, fileName: name });
  await next.initialized;
  if (mesh) { content.remove(mesh); mesh.dispose(); }
  mesh = next;
  content.add(mesh);
}

function frame(min: THREE.Vector3, max: THREE.Vector3) {
  const box = new THREE.Box3(min, max).applyMatrix4(content.matrixWorld);
  const center = box.getCenter(new THREE.Vector3());
  const radius = box.getSize(new THREE.Vector3()).length() / 2 || 1;
  if (!keepPose) lookAt(center.clone().add(new THREE.Vector3(0, radius * 0.3, radius * 1.5)), center);
  if (!keepSpeed) setSpeed(radius * 0.5);
  camera.near = radius / 1000; camera.far = radius * 100;
  camera.updateProjectionMatrix();
}

async function load(file: File) {
  status.textContent = `Читаю ${file.name}…`;
  await loadBuffer(await file.arrayBuffer(), file.name);
}

// ?scene=<url> — сцена с бэкенда, напр. http://127.0.0.1:8000/processing-jobs/<job_id>/scene.ply
async function loadUrl(url: string) {
  status.textContent = `Скачиваю ${url}…`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} — ${url}`);
  const name = new URL(url, location.href).pathname.split("/").pop() || "scene.ply";
  await loadBuffer(await res.arrayBuffer(), name);
}

async function loadBuffer(buf: ArrayBuffer, name: string) {
  const file = { name };
  fileName = file.name;
  $("drop").hidden = true;
  ply = null;
  edit.disabled = true;
  boxHelper.visible = false;
  try {
    if (file.name.toLowerCase().endsWith(".ply")) {
      ply = parsePly(buf);
      full = bounds(ply);
      buildAxisSliders();
    }
  } catch (e) {
    status.textContent = `PLY не редактируется: ${(e as Error).message}. Только просмотр.`;
  }
  await show(new Uint8Array(buf), file.name);
  restoreTilt();
  content.updateMatrixWorld();
  if (ply) {
    frame(new THREE.Vector3(...full.min), new THREE.Vector3(...full.max));
    edit.disabled = false;
    syncBox();
    status.textContent = `${file.name}\n${ply.count.toLocaleString()} сплатов`;
  } else {
    const b = mesh!.getBoundingBox(true);
    frame(b.min, b.max);
    if (!status.textContent?.startsWith("PLY")) status.textContent = `${file.name}\nтолько просмотр`;
  }
}

// ---- crop editing (PLY only) ----
function buildAxisSliders() {
  const axes = $("axes");
  axes.innerHTML = "";
  filter.min = [...full.min]; filter.max = [...full.max]; filter.minOpacity = 0;
  opacityInput.value = "0";
  "xyz".split("").forEach((name, a) => {
    for (const side of ["min", "max"] as const) {
      const label = document.createElement("label");
      const input = Object.assign(document.createElement("input"), {
        type: "range", min: String(full.min[a]), max: String(full.max[a]),
        step: String((full.max[a] - full.min[a]) / 1000 || 0.001), value: String(filter[side][a]),
      });
      input.oninput = () => { filter[side][a] = Number(input.value); syncBox(); scheduleApply(); };
      label.append(`${name} ${side}`, input);
      axes.append(label);
    }
  });
}

function syncBox() {
  boxHelper.box.min.set(...filter.min);
  boxHelper.box.max.set(...filter.max);
  boxHelper.visible = showBox.checked && !!ply;
}

let timer = 0, applying = Promise.resolve();
function scheduleApply() {
  clearTimeout(timer);
  timer = window.setTimeout(() => (applying = applying.then(apply)), 300);
}

async function apply() {
  if (!ply) return;
  const { bytes, kept } = filterPly(ply, filter);
  status.textContent = `${fileName}\nОставлено ${kept.toLocaleString()} из ${ply.count.toLocaleString()}`;
  await show(bytes, fileName);
}

opacityInput.oninput = () => { filter.minOpacity = Number(opacityInput.value); scheduleApply(); };
showBox.onchange = syncBox;
$("reset").onclick = () => { if (ply) { buildAxisSliders(); syncBox(); scheduleApply(); } };
$("export").onclick = () => {
  if (!ply) return;
  download(new Blob([filterPly(ply, filter).bytes as BlobPart]), fileName.replace(/\.ply$/i, "") + "_cropped.ply");
};

$<HTMLInputElement>("file").onchange = (e) => {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (f) load(f).catch((err) => (status.textContent = `Ошибка: ${err.message}`));
};
view.ondragover = (e) => { e.preventDefault(); document.body.classList.add("dragover"); };
view.ondragleave = () => document.body.classList.remove("dragover");
view.ondrop = (e) => {
  e.preventDefault();
  document.body.classList.remove("dragover");
  const f = e.dataTransfer?.files[0];
  if (f) load(f).catch((err) => (status.textContent = `Ошибка: ${err.message}`));
};

// ?scene=<url> · ?render=<render-server url>&token=<token> (switches to server mode) · ?pose=x,y,z,yaw,pitch · ?speed=<units per second> · ?inflight=1…10|auto
// The same parameters work after #: the browser does not send that part to the host of the page, so the token stays private.
const params = linkParams(location.search, location.hash);
const sceneUrl = params.get("scene");
if (sceneUrl) loadUrl(sceneUrl).catch((err) => (status.textContent = `Ошибка: ${err.message}`));
const p0 = params.get("pose")?.split(",").map(Number);
if (p0?.length === 5 && p0.every(Number.isFinite)) { [pose.x, pose.y, pose.z, pose.yaw, pose.pitch] = p0; keepPose = true; }
setSpeed(speed); // show the default
setSpeed(Number(params.get("speed")), true); // missing or invalid: ignored
if (params.get("inflight")) srvInFlight.value = params.get("inflight")!;
if (params.get("render")) {
  srvUrl.value = params.get("render")!;
  srvToken.value = params.get("token") ?? "";
  setMode("server");
}
