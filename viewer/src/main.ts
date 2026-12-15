import * as THREE from "three";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import { parsePly, filterPly, bounds, type Ply, type Filter } from "./ply";
import { Recorder, type Pose } from "./metrics";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const view = $("view"), status = $("status"), edit = $<HTMLFieldSetElement>("edit"), hud = $("hud");
const opacityInput = $<HTMLInputElement>("opacity"), showBox = $<HTMLInputElement>("showBox");
const recBtn = $<HTMLButtonElement>("rec"), csvBtn = $<HTMLButtonElement>("csv");

const renderer = new THREE.WebGLRenderer({ antialias: false });
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(60, 1, 0.01, 1000);
scene.add(new SparkRenderer({ renderer }));

// INRIA/COLMAP splats are Y-down: flip the whole content group, box helper included, so the box stays in file coords
const content = new THREE.Group();
content.quaternion.set(1, 0, 0, 0);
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
let speed = 1; // world units per second, set from scene size on load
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
function showPose() {
  for (const [k, input] of poseInputs) if (document.activeElement !== input) input.value = pose[k].toFixed(k === "yaw" || k === "pitch" ? 1 : 3);
}

renderer.domElement.addEventListener("pointerdown", (e) => renderer.domElement.setPointerCapture(e.pointerId));
renderer.domElement.addEventListener("pointermove", (e) => {
  if (!renderer.domElement.hasPointerCapture(e.pointerId)) return;
  pose.yaw -= e.movementX * 0.2;
  pose.pitch -= e.movementY * 0.2;
  noteInput(e);
});
addEventListener("keydown", (e) => {
  if (e.target instanceof HTMLInputElement) return;
  if (!e.repeat) noteInput(e);
  keys.add(e.code);
});
addEventListener("keyup", (e) => keys.delete(e.code));
addEventListener("blur", () => keys.clear());

function move(dtSec: number) {
  const f = (keys.has("KeyW") ? 1 : 0) - (keys.has("KeyS") ? 1 : 0);
  const r = (keys.has("KeyD") ? 1 : 0) - (keys.has("KeyA") ? 1 : 0);
  const u = (keys.has("KeyE") ? 1 : 0) - (keys.has("KeyQ") ? 1 : 0);
  if (!f && !r && !u) return;
  const yaw = THREE.MathUtils.degToRad(pose.yaw), step = speed * dtSec * (keys.has("ShiftLeft") ? 4 : 1);
  pose.x += (-Math.sin(yaw) * f + Math.cos(yaw) * r) * step;
  pose.z += (-Math.cos(yaw) * f - Math.sin(yaw) * r) * step;
  pose.y += u * step;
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
applyPose();

renderer.setAnimationLoop((now: number) => {
  const dt = lastFrame ? now - lastFrame : 0;
  lastFrame = now;
  move(dt / 1000);
  applyPose();
  const t0 = performance.now();
  renderer.render(scene, camera);
  const t = performance.now();
  // shortcut: latency is input event → render() submitted on the CPU, not → photons on screen; real motion-to-photon needs an external camera
  const inputLatency = pendingInput === null ? null : t - pendingInput;
  pendingInput = null;
  if (recording) recorder.add({ t, dt, cpu: t - t0, inputLatency, pose: { ...pose }, splats: mesh?.packedSplats?.numSplats ?? 0 });

  hudFrames++; hudCpu += t - t0;
  if (inputLatency !== null) hudLatency = inputLatency;
  if (now - hudStart >= 500) {
    hud.textContent = `${(hudFrames * 1000 / (now - hudStart)).toFixed(0)} FPS · CPU ${(hudCpu / hudFrames).toFixed(1)} ms · input→frame ${hudLatency.toFixed(1)} ms${recording ? ` · REC ${recorder.samples.length}` : ""}`;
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
  status.textContent = `Записано кадров: ${recorder.samples.length}\nкадр: ${fmt(recorder.summary("dt"))}\nCPU: ${fmt(recorder.summary("cpu"))}\nввод→кадр: ${fmt(recorder.summary("inputLatency"))}`;
};
csvBtn.onclick = () => {
  const stamp = new Date().toISOString().replace(/[:.]/g, "-");
  download(new Blob([recorder.toCsv()], { type: "text/csv" }), `${fileName.replace(/\.\w+$/, "") || "scene"}_${stamp}.csv`);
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
  lookAt(center.clone().add(new THREE.Vector3(0, radius * 0.3, radius * 1.5)), center);
  speed = radius * 0.5;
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

const sceneUrl = new URLSearchParams(location.search).get("scene");
if (sceneUrl) loadUrl(sceneUrl).catch((err) => (status.textContent = `Ошибка: ${err.message}`));
