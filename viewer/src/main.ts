import * as THREE from "three";
import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import { parsePly, filterPly, bounds, coreBounds, type Ply, type Filter } from "./ply";
import { Recorder, type Pose, type SummaryKey } from "./metrics";
import { routePose, routeSeconds, shiftLeft, novelty, type Route } from "./route";
import { RemoteView, MAX_IN_FLIGHT, frameSize, orbitPose, samePose, type Orbit, type RenderParams } from "./remote";
import { rollScene } from "./tilt";
import { flightPose, FLIGHT_SEC } from "./flight";
import { twoFingers, DoubleTap, type Point } from "./touch";
import { linkParams } from "./link";
import { readBody } from "./download";
import { DEG_PER_PX, sensitivity } from "./look";
import { FACES, withFace } from "./avatar";
import { SharedSession, colorOf, nameOf, type Vec3, type Quat } from "./session";
import { drawOverlay, containRect, type Avatar, type Marker } from "./overlay";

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

// SK: splaty INRIA/COLMAP majú os Y nadol: otáča sa celá skupina aj s rámom, aby rám zostal v súradniciach súboru
// EN: INRIA/COLMAP splats are Y-down: flip the whole content group, box helper included, so the box stays in file coords
const content = new THREE.Group();
const FLIP = new THREE.Quaternion(1, 0, 0, 0);
// vyrovnanie používateľom nad otočením, pozri tilt.ts / user levelling on top of the flip, see tilt.ts
let tilt = new THREE.Quaternion();
content.quaternion.copy(FLIP);
scene.add(content);
const boxHelper = new THREE.Box3Helper(new THREE.Box3(), 0xffaa00);
boxHelper.visible = false; // kým nie je scéna, niet čo ohraničiť / nothing to frame until there is a scene
content.add(boxHelper);

// SK: na telefóne je stav v zatvorenom paneli: ukázať ho aj nad scénou, priebeh a chybu natrvalo, ostatné na 8 s
// EN: on a phone the status is in the closed panel: show it over the scene too, progress and errors until they change, the rest for 8 s
const note = $("note");
let noteTimer = 0;
new MutationObserver(() => {
  note.textContent = status.textContent;
  note.hidden = false;
  clearTimeout(noteTimer);
  if (!/^(Error|Reading|Downloading|Opening)/.test(note.textContent ?? "")) noteTimer = window.setTimeout(() => (note.hidden = true), 8000);
}).observe(status, { childList: true });
renderer.domElement.addEventListener("webglcontextlost", () => {
  status.textContent = "Error: the browser stopped the 3D view, the device probably ran out of memory. Reload the page and open a smaller scene or a server link.";
});

let mesh: SplatMesh | null = null;
let ply: Ply | null = null;
let fileName = "";
let downloading = false; // scéna z odkazu / a scene from the link
const showDrop = () => { $("drop").hidden = serverMode || !!fileName || downloading; };
// SK: pod čím sa ukladá náklon: scény z backendu sa všetky volajú scene.ply, preto celá cesta s číslom úlohy
// EN: what the tilt is saved under: all scenes from the backend are called scene.ply, so the whole path with the job id
let sceneKey = "";
let full: Pick<Filter, "min" | "max"> = { min: [0, 0, 0], max: [0, 0, 0] };
const filter: Filter = { min: [0, 0, 0], max: [0, 0, 0], minOpacity: 0 };

// ---- SK: póza kamery: poloha (x, y, z) vo svete + yaw/pitch v stupňoch; yaw 0 pozerá po −Z ----
// ---- EN: camera pose: position (x, y, z) in world coords + yaw/pitch in degrees; yaw 0 looks down −Z ----
const pose: Pose = { x: 0, y: 0, z: 5, yaw: 0, pitch: 0 };
// SK: jednotky sveta za sekundu, po načítaní podľa veľkosti scény; menia ju +/-
// EN: world units per second, set from scene size on load; +/- change it
let speed = 1;
// SK: rýchlosť zadaná v paneli alebo cez ?speed=: načítanie scény ju nemení
// EN: speed typed in the panel or given as ?speed=: loading a scene does not change it
let keepSpeed = false;
// zadané ?pose=: načítanie scény neposunie kameru / ?pose= given: loading a scene does not move the camera
let keepPose = false;
const keys = new Set<string>();
// timeStamp najstaršieho vstupu, ktorý ešte nie je vykreslený / timeStamp of the oldest input event not yet rendered
let pendingInput: number | null = null;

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
const sensInput = $<HTMLInputElement>("sens");
let sens = 1;
try { sens = sensitivity(localStorage.getItem("sensitivity")); } catch { /* úložisko blokované: platí 1 / storage blocked: 1 is used */ }
sensInput.value = String(sens);
sensInput.oninput = () => {
  sens = sensitivity(sensInput.value);
  try { localStorage.setItem("sensitivity", String(sens)); } catch { /* platí do obnovenia stránky / lasts until reload */ }
};
// ukázať hodnotu, ktorá naozaj platí / show the value really in use
sensInput.onchange = () => { sensInput.value = String(sens); };
function showPose() {
  for (const [k, input] of poseInputs) if (document.activeElement !== input) input.value = pose[k].toFixed(k === "yaw" || k === "pitch" ? 1 : 3);
}

// SK: udalosti počúva #view, nie plátno WebGL: v režime servera je pod plátnom s JPEG skryté
// EN: listeners on #view, not the WebGL canvas: in server mode the canvas is hidden under the JPEG canvas
const pointers = new Map<number, Point>();
const doubleTap = new DoubleTap();
view.addEventListener("pointerdown", (e) => {
  stopFlight();
  view.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size > 1) doubleTap.cancel(); else doubleTap.press({ x: e.clientX, y: e.clientY }, e.timeStamp);
});
view.addEventListener("pointerup", (e) => {
  if (!doubleTap.release({ x: e.clientX, y: e.clientY }, e.timeStamp)) return;
  // v spoločnej prehliadke patrí dvojité kliknutie značke / in shared viewing the double click belongs to the marker
  if (session.active && !e.shiftKey) void placeMarker(e.clientX, e.clientY); else void flyTo(e.clientX, e.clientY);
});
for (const type of ["pointerup", "pointercancel"] as const) view.addEventListener(type, (e) => pointers.delete(e.pointerId));
view.addEventListener("pointermove", (e) => {
  const last = pointers.get(e.pointerId);
  if (!last) return;
  const now = { x: e.clientX, y: e.clientY };
  const other = [...pointers].find(([id]) => id !== e.pointerId)?.[1];
  // SK: dva prsty: od seba = dopredu, spoločný posun = do strán a hore/dole
  // EN: two fingers: apart = forward, sliding together = sideways and up/down
  if (other) {
    const g = twoFingers(last, now, other);
    // 100 px = jedna sekunda WASD / 100 px = one second of WASD
    step(g.forward * speed / 100, g.right * speed / 100, g.up * speed / 100);
  } else {
    pose.yaw -= (now.x - last.x) * DEG_PER_PX * sens;
    pose.pitch -= (now.y - last.y) * DEG_PER_PX * sens;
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

// ---- SK: vyrovnanie horizontu (iba režim klienta: render server náklon nepozná) ----
// ---- EN: horizon levelling (client mode only: the render server does not know the tilt) ----
const tiltKey = () => `tilt:${sceneKey}`;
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
/** SK: Poloha kamery v súradniciach súboru, teda bez vyrovnania používateľom.
 *  EN: Camera position in the coordinates of the file, i.e. without the user levelling. */
function filePose(): Pose {
  const p = new THREE.Vector3(pose.x, pose.y, pose.z).applyQuaternion(tilt.clone().invert());
  return { ...pose, x: p.x, y: p.y, z: p.z };
}
function saveTilt() { try { localStorage.setItem(tiltKey(), JSON.stringify(tilt.toArray())); } catch { /* úložisko blokované: náklon platí do obnovenia stránky / storage blocked: tilt lasts until reload */ } }
function restoreTilt() {
  resetTilt();
  if (serverMode) return;
  try {
    const q = JSON.parse(localStorage.getItem(tiltKey()) ?? "null");
    if (Array.isArray(q) && q.length === 4 && q.every(Number.isFinite)) {
      const t = new THREE.Quaternion().fromArray(q).normalize();
      setTilt(t, new THREE.Vector3(pose.x, pose.y, pose.z).applyQuaternion(t));
    }
  } catch { /* žiadny uložený náklon / no saved tilt */ }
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

/** SK: Posunie kameru vzhľadom na smer pohľadu, v jednotkách sveta.
 *  EN: Moves the camera relative to its heading, in world units. */
function step(forward: number, right: number, up: number) {
  const yaw = THREE.MathUtils.degToRad(pose.yaw);
  pose.x += -Math.sin(yaw) * forward + Math.cos(yaw) * right;
  pose.z += -Math.cos(yaw) * forward - Math.sin(yaw) * right;
  pose.y += up;
}

// ---- slučka vykresľovania + merania / render loop + measurements ----
const recorder = new Recorder();
let recording = false, lastFrame = 0, hudFrames = 0, hudCpu = 0, hudStart = 0, hudLatency = 0;

function resize() {
  renderer.setSize(view.clientWidth, view.clientHeight);
  camera.aspect = view.clientWidth / view.clientHeight;
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();
// tlačidlo viditeľné iba na úzkych obrazovkách / button visible on narrow screens only
$("panel-toggle").onclick = () => { document.body.classList.toggle("panel-open"); resize(); };
applyPose();

// ---- vykresľovanie na serveri (gpu/render_server.py) / server rendering ----
const remote = new RemoteView(remoteCanvas, "", "");
let serverMode = false, lastDrawn = 0;
// rovnaká podmienka ako v index.html / the same condition as in index.html
const phone = matchMedia("(max-width: 700px), (max-height: 500px)");

function remoteParams(): RenderParams {
  const size = frameSize(view.clientWidth, view.clientHeight, Number(srvScale.value), phone.matches ? devicePixelRatio : 1);
  return { ...size, fov: camera.fov, q: Number(srvQ.value) };
}

function setMode(m: string) {
  serverMode = m === "server";
  if (serverMode) resetTilt();
  modeSel.value = serverMode ? "server" : "client";
  remoteCanvas.hidden = !serverMode;
  // scéna je na serveri, lokálny súbor netreba / the scene lives on the server, no local file needed
  showDrop();
  renderer.domElement.style.visibility = serverMode ? "hidden" : "visible";
  remote.base = srvUrl.value.trim();
  remote.token = srvToken.value.trim();
  const n = Math.round(Number(srvInFlight.value)); // "auto" → NaN
  remote.fixedLimit = n >= 1 ? Math.min(MAX_IN_FLIGHT, n) : null;
  remote.invalidate();
  shown = null;
  lastDrawn = 0;
  if (serverMode && !remote.base) status.textContent = "Server mode: enter the render server URL and the token.";
}
modeSel.onchange = () => setMode(modeSel.value);
const NEED_FILE = "Shared viewing: open the scene file (.ply) on this computer.\nEveryone opens the same file; this server sends no pictures.";
// SK: server spustený s --session-only snímky nemá: namiesto opakovanej chyby 404 prejsť do režimu klienta
// EN: a server started with --session-only has no frames: go to client mode instead of repeating the error 404
remote.onNotFound = async () => {
  const base = remote.base;
  try {
    const res = await fetch(new URL("health", base.endsWith("/") ? base : base + "/"), { cache: "no-store" });
    if (!(await res.text()).startsWith("ok session only") || !serverMode || remote.base !== base) return;
  } catch { return; /* chyba 404 zostane v HUD / the 404 stays in the HUD */ }
  setMode("client");
  if (mesh) status.textContent = "This server is only for shared viewing and sends no pictures, so the mode is client again.";
  else askForFile();
};
function askForFile() {
  $("drop-text").textContent = NEED_FILE;
  status.textContent = NEED_FILE;
}
srvUrl.onchange = srvToken.onchange = srvQ.onchange = srvScale.onchange = srvInFlight.onchange = () => setMode(modeSel.value);

remote.onFrame = (f) => {
  shown = { pose: f.pose, w: f.width, h: f.height };
  // státie nie je pomalá snímka / standing still is not a slow frame
  const dt = lastDrawn && !f.afterPause ? f.drawnAt - lastDrawn : null;
  lastDrawn = f.drawnAt;
  const rtt = f.receivedAt - f.sentAt;
  const sample = {
    t: f.drawnAt, dt, cpu: f.drawnAt - f.receivedAt, inputLatency: f.inputAt === null ? null : f.drawnAt - f.inputAt,
    // vykreslená póza, nie aktuálna / the rendered pose, not the current one
    pose: f.pose, splats: 0, width: f.width, height: f.height, mode: "server" as const,
    remote: {
      poseLatency: f.drawnAt - f.poseSetAt, rtt, net: f.timings.server === null ? null : rtt - f.timings.server,
      server: f.timings.server, gpuRender: f.timings.render, readback: f.timings.readback, encode: f.timings.encode, bytes: f.bytes, inFlight: f.inFlight,
    },
  };
  if (recording) recorder.add(sample);
  hudFrames++; hudCpu += sample.cpu; hudRtt = rtt; hudNet = sample.remote.net; hudGpu = f.timings.render;
  if (sample.inputLatency !== null) hudLatency = sample.inputLatency;
};

// ---- SK: spoločná prehliadka: kamery ostatných, jedna značka na osobu (session.ts, overlay.ts) ----
// ---- EN: shared viewing: other people's cameras, one marker per person ----
const joinBtn = $<HTMLButtonElement>("join"), unmarkBtn = $<HTMLButtonElement>("unmark"), nickname = $<HTMLInputElement>("nickname"), peopleList = $("people");
const overlay = $<HTMLCanvasElement>("overlay"), overlayCamera = new THREE.PerspectiveCamera();
// SK: snímka servera na obrazovke: oproti aktuálnej póze mešká o latenciu
// EN: the server frame on screen: older than the current pose by the latency
let shown: { pose: Pose; w: number; h: number } | null = null;
let marker: Vec3 | null = null; // moja, v spoločných súradniciach / mine, in the shared frame
let markerNote = "";

const session = new SharedSession(() => {
  const p = filePose();
  return { pos: [p.x, p.y, p.z], rot: tilt.clone().invert().multiply(camera.quaternion).toArray() as Quat, marker };
});

function showSession() {
  joinBtn.textContent = session.active ? "Leave" : "Join";
  unmarkBtn.disabled = !marker;
  const rows = session.you === null ? [] : [{ n: session.you, name: session.name }, ...session.people.values()].map((p, i) => {
    const row = document.createElement("div");
    const dot = Object.assign(document.createElement("span"), { textContent: "● " });
    dot.style.color = colorOf(p.n);
    // textové uzly: meno zo siete sa nikdy nevloží ako HTML / text nodes: a name from the network is never HTML
    row.append(dot, nameOf(p) + (i === 0 ? " (you)" : ""));
    return row;
  });
  const note = session.error ? `Error: ${session.error}` : session.active && session.you === null ? "Connecting…" : markerNote;
  peopleList.replaceChildren(...rows, note);
}
session.onChange = showSession;

function joinSession() {
  if (!srvUrl.value.trim()) { markerNote = "Enter the URL and token under Rendering, or open the server link."; return showSession(); }
  markerNote = "";
  try { session.join(srvUrl.value.trim(), srvToken.value.trim()); } catch { markerNote = "Invalid server URL."; showSession(); }
}
joinBtn.onclick = () => { if (!session.active) return joinSession(); marker = null; markerNote = ""; session.leave(); };
unmarkBtn.onclick = () => { marker = null; showSession(); };
$("faces").append(...FACES.map((face) => {
  const b = Object.assign(document.createElement("button"), { textContent: face, className: "secondary", title: "Use as my avatar" });
  b.onclick = () => { nickname.value = withFace(nickname.value, face).slice(0, nickname.maxLength); nickname.dispatchEvent(new Event("input")); };
  return b;
}));
nickname.oninput = () => {
  session.name = nickname.value.trim();
  try { localStorage.setItem("nickname", session.name); } catch { /* úložisko blokované: meno platí do obnovenia stránky / storage blocked: the name lasts until reload */ }
  showSession();
};
try { nickname.value = session.name = localStorage.getItem("nickname") ?? ""; } catch { /* žiadne uložené meno / no saved name */ }
addEventListener("pagehide", () => session.leave());
// tlačidlo Späť / back button
addEventListener("pageshow", (e) => { if (e.persisted && params.get("session")) joinSession(); });

const NO_SURFACE = "There is no surface here.";

/** SK: Bod povrchu pod daným miestom okna v súradniciach súboru (po otočení o 180°); null = nič tam nie je.
 *  Mimo obrazu a kým nie je čo ukázať, vráti undefined.
 *  EN: Surface point under the given place of the window in file coordinates (after the 180° flip); null = nothing there.
 *  Outside the picture, and until there is something to show, it returns undefined. */
async function pickSurface(clientX: number, clientY: number): Promise<Vec3 | null | undefined> {
  const box = view.getBoundingClientRect(), r = pictureRect();
  const u = (clientX - box.left - r.x) / r.w, v = (clientY - box.top - r.y) / r.h;
  if (u < 0 || u > 1 || v < 0 || v > 1) return;
  if (serverMode) return shown ? remote.pick(shown.pose, { ...remoteParams(), w: shown.w, h: shown.h }, u, v) : undefined;
  if (!mesh) throw new Error("load a scene first");
  const ray = new THREE.Raycaster();
  ray.setFromCamera(new THREE.Vector2(2 * u - 1, 1 - 2 * v), camera);
  mesh.minRaycastOpacity = 0.5; // preskočiť hmlu pred povrchom / skip fog in front of the surface
  const hit = ray.intersectObject(mesh)[0];
  return hit ? hit.point.applyQuaternion(tilt.clone().invert()).toArray() : null;
}

/** SK: Umiestni moju značku na povrch pod daným miestom okna.
 *  EN: Puts my marker on the surface under the given place of the window. */
async function placeMarker(clientX: number, clientY: number) {
  try {
    const point = await pickSurface(clientX, clientY);
    if (point === undefined) return;
    if (point) marker = point;
    markerNote = point ? "" : NO_SURFACE;
  } catch (e) { markerNote = `Marker not placed: ${(e as Error).message}`; }
  showSession();
}

// ---- SK: prelet k vybranému miestu (flight.ts) ----
// ---- EN: flight to a chosen place (flight.ts) ----
// SK: `last`: póza, ktorú prelet nastavil naposledy; iná póza znamená, že kameru medzitým posunulo niečo iné
// EN: `last`: the pose set by the flight most recently; another pose means that something else has moved the camera
let flight: { from: Pose; target: Vec3; start: number; last: Pose } | null = null;
let flightNote = "", statusBefore = "";
let flightRequest = 0; // odpoveď na staršie kliknutie neplatí / an answer to an older click is not used
function stopFlight() { flight = null; flightRequest++; }

/** SK: Plynule priblíži kameru k povrchu pod daným miestom okna.
 *  EN: Smoothly brings the camera closer to the surface under the given place of the window. */
async function flyTo(clientX: number, clientY: number) {
  if (orbit || route) return; // meraná dráha sa nesmie zmeniť / the measured path must not change
  const request = ++flightRequest, before = { ...pose };
  let text = "";
  try {
    const point = await pickSurface(clientX, clientY);
    // SK: kým server odpovedal, používateľ kliknul inam alebo pohol kamerou
    // EN: while the server was answering, the user clicked elsewhere or moved the camera
    if (point === undefined || request !== flightRequest || !samePose(before, pose)) return;
    if (point) {
      const target = new THREE.Vector3(...point).applyQuaternion(tilt).toArray() as Vec3;
      flight = { from: before, target, start: performance.now(), last: before };
    } else text = NO_SURFACE;
  } catch (e) {
    if (request !== flightRequest) return;
    text = `The camera cannot fly there: ${(e as Error).message}`;
  }
  if (text && status.textContent !== flightNote) statusBefore = status.textContent ?? "";
  // po úspechu vrátiť text, ktorý správa prekryla / after a success give back the text that the message replaced
  if (text || (flightNote && status.textContent === flightNote)) status.textContent = text || statusBefore;
  flightNote = text;
}

function stepFlight(now: number) {
  if (!flight) return;
  if (!samePose(flight.last, pose)) return stopFlight();
  const t = (now - flight.start) / 1000;
  Object.assign(pose, (flight.last = flightPose(flight.from, flight.target, t)));
  if (t >= FLIGHT_SEC) flight = null;
}

/** SK: Časť okna, ktorú zakrýva obraz: snímka servera môže mať tesne po zmene veľkosti iný pomer strán.
 *  EN: The part of the view covered by the picture: a server frame may have another aspect right after a resize. */
function pictureRect() {
  return containRect(view.clientWidth, view.clientHeight, serverMode && shown ? shown.w / shown.h : camera.aspect);
}

function drawSession(dt: number) {
  overlay.hidden = !session.active;
  if (!session.active) return;
  session.smooth(dt);
  const dpr = devicePixelRatio, w = Math.round(view.clientWidth * dpr), h = Math.round(view.clientHeight * dpr);
  if (overlay.width !== w || overlay.height !== h) { overlay.width = w; overlay.height = h; }
  const g = overlay.getContext("2d")!;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  overlayCamera.copy(camera);
  if (serverMode) {
    if (!shown) return;
    // SK: nie aktuálna póza: značky sa musia hýbať spolu so snímkou pod nimi
    // EN: not the current pose: the marks must move together with the frame under them
    const p = shown.pose;
    overlayCamera.position.set(p.x, p.y, p.z);
    overlayCamera.rotation.set(THREE.MathUtils.degToRad(p.pitch), THREE.MathUtils.degToRad(p.yaw), 0, "YXZ");
    overlayCamera.aspect = shown.w / shown.h;
  }
  overlayCamera.updateMatrixWorld();
  const world = (p: THREE.Vector3) => p.clone().applyQuaternion(tilt);
  const avatars: Avatar[] = [], markers: Marker[] = [];
  for (const p of session.people.values()) {
    const look = { color: colorOf(p.n), name: nameOf(p) };
    avatars.push({ ...look, pos: world(p.pos), rot: tilt.clone().multiply(p.rot) });
    if (p.marker) markers.push({ ...look, pos: world(new THREE.Vector3(...p.marker)) });
  }
  if (marker && session.you !== null) markers.push({ color: colorOf(session.you), name: "you", pos: world(new THREE.Vector3(...marker)) });
  drawOverlay(g, overlayCamera, pictureRect(), avatars, markers);
}

// ---- SK: meraný oblet: rovnaká presne daná dráha v oboch režimoch ----
// ---- EN: benchmark orbit: the same deterministic path in both modes ----
let orbit: (Orbit & { start: number }) | null = null;

function startOrbit(now: number) {
  let c: THREE.Vector3, radius: number;
  if (ply || mesh) {
    const b = ply ? new THREE.Box3(new THREE.Vector3(...full.min), new THREE.Vector3(...full.max)).applyMatrix4(content.matrixWorld)
                  : mesh!.getBoundingBox(true).applyMatrix4(content.matrixWorld);
    c = b.getCenter(new THREE.Vector3());
    radius = b.getSize(new THREE.Vector3()).length() / 2 * 0.8 || 1;
  // SK: režim servera bez lokálnej scény: oblet okolo bodu 3 jednotky pred kamerou
  // EN: server mode without a local scene: orbit around the point 3 units in front of the camera
  } else {
    const dir = new THREE.Vector3(0, 0, -1).applyEuler(camera.rotation);
    c = camera.position.clone().addScaledVector(dir, 3);
    radius = 3;
  }
  const height = radius * 0.3;
  orbit = { cx: c.x, cy: c.y, cz: c.z, radius, height, periodSec: Math.max(2, Number(orbitSec.value) || 20), start: now };
  if (!recording) recBtn.click();
  orbitBtn.textContent = "Orbiting…";
  orbitBtn.disabled = true;
}

function stepOrbit(now: number) {
  if (!orbit) return;
  const t = (now - orbit.start) / 1000;
  if (t >= orbit.periodSec) {
    orbit = null;
    orbitBtn.textContent = "Orbit";
    orbitBtn.disabled = false;
    if (recording) recBtn.click();
    return;
  }
  Object.assign(pose, orbitPose(orbit, t));
}
orbitBtn.onclick = () => startOrbit(performance.now());

// ---- SK: meraná trasa: dráha kamery pri natáčaní, rýchlosťou natáčania ----
// ---- EN: benchmark route: the path of the filming camera, at filming speed ----
const routeBtn = $<HTMLButtonElement>("route");
const routeShift = $<HTMLInputElement>("route-shift");
let route: (Route & { start: number; shift: number }) | null = null;
// SK: načíta sa raz: dáva aj vzdialenosť k najbližšej kamere natáčania v HUD
// EN: loaded once: also gives the distance to the nearest filmed camera in the HUD
let filmed: Route | null = null;
const loadRoute = async () => {
  if (filmed) return filmed;
  const res = await fetch("routes/room.json");
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return (filmed = (await res.json()) as Route);
};
loadRoute().catch(() => { /* trasa nie je pribalená: oznámi to tlačidlo / no route shipped: the button reports it */ });
const onFilmedScene = () => !!filmed && !serverMode && !!mesh && new RegExp(filmed.scene).test(fileName);

routeBtn.onclick = async () => {
  if (route) return endRoute(); // druhé kliknutie trasu predčasne ukončí / second click stops early
  if (orbit) return;
  if (!serverMode && !mesh) { status.textContent = "Load a scene first."; return; }
  try {
    const r = await loadRoute();
    if (!serverMode && !onFilmedScene()) {
      status.textContent = `This route belongs to another scene: ${r.name}. The file name must be ${r.scene}….ply`;
      return;
    }
    if (recording) recBtn.click(); // meranie začína s prázdnym záznamom / the benchmark starts with an empty recording
    // SK: trasa je v súradniciach súboru, bez vyrovnania používateľom
    // EN: the route is in the coordinates of the file, without the user levelling
    if (!serverMode) resetTilt();
    route = { ...r, start: performance.now(), shift: Number(routeShift.value) || 0 };
    recBtn.click();
    orbitBtn.disabled = true;
    routeBtn.textContent = "Stop route";
  } catch (e) { status.textContent = `Route failed to load: ${(e as Error).message}`; }
};
function endRoute() {
  route = null;
  routeBtn.textContent = "Filming route";
  orbitBtn.disabled = false;
  if (recording) recBtn.click();
}
function stepRoute(now: number) {
  if (!route) return;
  const t = (now - route.start) / 1000;
  if (t >= routeSeconds(route)) return endRoute();
  Object.assign(pose, shiftLeft(routePose(route, t), route.shift));
}

/** SK: Na čom sa meralo: bez toho sa hodnota FPS nedá porovnať.
 *  EN: What the measurement was taken on: without it an FPS number cannot be compared. */
function setup(): string {
  const gl = renderer.getContext(), ext = gl.getExtension("WEBGL_debug_renderer_info");
  const size = serverMode ? `${remoteCanvas.width}×${remoteCanvas.height}` : `${renderer.domElement.width}×${renderer.domElement.height}`;
  const gpu = serverMode ? "server GPU" : String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
  const n = serverMode ? "" : ` · ${(mesh?.packedSplats?.numSplats ?? 0).toLocaleString()} splats`;
  return `${size}${n}\n${gpu}`;
}

let hudRtt = 0, hudNet: number | null = null, hudGpu: number | null = null;
renderer.setAnimationLoop((now: number) => {
  const dt = lastFrame ? now - lastFrame : 0;
  lastFrame = now;
  if (orbit) stepOrbit(now); else if (route) stepRoute(now); else { move(dt / 1000); stepFlight(now); }
  applyPose();
  if (serverMode) {
    remote.tick(pose, remoteParams(), now, pendingInput);
    pendingInput = null;
  } else {
    const t0 = performance.now();
    renderer.render(scene, camera);
    const t = performance.now();
    // SK: zjednodušenie: latencia je vstup → render() odoslaný na CPU, nie → svetlo na obrazovke; skutočné
    // motion-to-photon vyžaduje externú kameru
    // EN: shortcut: latency is input event → render() submitted on the CPU, not → photons on screen; real motion-to-photon needs an external camera
    const inputLatency = pendingInput === null ? null : t - pendingInput;
    pendingInput = null;
    if (recording) recorder.add({ t, dt, cpu: t - t0, inputLatency, pose: { ...pose }, splats: mesh?.packedSplats?.numSplats ?? 0,
      width: renderer.domElement.width, height: renderer.domElement.height, mode: "client" });
    hudFrames++; hudCpu += t - t0;
    if (inputLatency !== null) hudLatency = inputLatency;
  }

  drawSession(dt);

  if (now - hudStart >= 500) {
    const fps = (hudFrames * 1000 / (now - hudStart)).toFixed(0);
    const rec = recording ? ` · REC ${recorder.samples.length}` : "";
    const f = (v: number | null) => (v === null ? "—" : v.toFixed(1));
    hud.textContent = serverMode
      ? `SERVER ${fps} FPS · RTT ${hudRtt.toFixed(0)} ms (network ${f(hudNet)}, GPU ${f(hudGpu)}) · input→frame ${hudLatency.toFixed(0)} ms · requests ${remote.limit}${remote.lastError ? " · ERROR: " + remote.lastError.slice(0, 60) : ""}${rec}`
      : `CLIENT ${fps} FPS · CPU ${(hudCpu / Math.max(1, hudFrames)).toFixed(1)} ms · input→frame ${hudLatency.toFixed(1)} ms${onFilmedScene() ? ` · to filming camera ${novelty(filmed!, filePose()).toFixed(2)}` : ""}${rec}`;
    hudFrames = 0; hudCpu = 0; hudStart = now;
    showPose();
  }
});

recBtn.onclick = () => {
  recording = !recording;
  recBtn.textContent = recording ? "Stop" : "Record";
  if (recording) { recorder.clear(); csvBtn.disabled = true; return; }
  csvBtn.disabled = !recorder.samples.length;
  const fmt = (s: ReturnType<Recorder["summary"]>) => s ? `mean ${s.mean.toFixed(1)} · p50 ${s.p50.toFixed(1)} · p95 ${s.p95.toFixed(1)} ms (n=${s.n})` : "no data";
  const fps = recorder.fps();
  const rows: [string, SummaryKey][] = serverMode
    ? [["frame", "dt"], ["pose→frame", "poseLatency"], ["input→frame", "inputLatency"], ["RTT", "rtt"], ["network", "net"], ["server", "server"], ["GPU render", "gpuRender"], ["decode+draw", "cpu"]]
    : [["frame", "dt"], ["CPU", "cpu"], ["input→frame", "inputLatency"]];
  status.textContent = `${serverMode ? "Server" : "Client"} · frames recorded: ${recorder.samples.length}\n${fps ? `FPS: mean ${fps.mean.toFixed(1)} · worst 1 % ${fps.low1.toFixed(1)}\n` : ""}${setup()}\n` + rows.map(([n, k]) => `${n}: ${fmt(recorder.summary(k))}`).join("\n");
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

// ---- načítanie / loading ----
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
  if (sceneUrl) keepPose = false; // ?pose= patrila scéne z odkazu / ?pose= belonged to the scene from the link
  status.textContent = `Reading ${file.name}…`;
  await loadBuffer(await file.arrayBuffer(), file.name);
}

// SK: ?scene=<url>: scéna z backendu
// EN: ?scene=<url>: a scene from the backend, e.g. http://127.0.0.1:8000/processing-jobs/<job_id>/scene.ply
async function loadUrl(url: string) {
  status.textContent = `Downloading ${url}…`;
  downloading = true;
  showDrop();
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} — ${url}`);
  const path = new URL(url, location.href).pathname;
  const buf = await readBody(res, (percent) => (status.textContent = `Downloading the scene: ${percent} %`));
  status.textContent = "Opening the scene…";
  await new Promise((r) => setTimeout(r)); // nech sa text stihne ukázať / let the text appear
  await loadBuffer(buf, decodeURIComponent(path.split("/").pop() || "scene.ply"), path);
}

async function loadBuffer(buf: ArrayBuffer, name: string, key = name) {
  const file = { name };
  fileName = file.name;
  sceneKey = key;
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
    status.textContent = `PLY cannot be edited: ${(e as Error).message}. View only.`;
  }
  await show(new Uint8Array(buf), file.name);
  restoreTilt();
  content.updateMatrixWorld();
  if (ply) {
    const core = coreBounds(ply);
    frame(new THREE.Vector3(...core.min), new THREE.Vector3(...core.max));
    // vzdialené splaty zostanú viditeľné / far splats stay visible
    camera.far = Math.max(camera.far, 2 * new THREE.Vector3(...full.min).distanceTo(new THREE.Vector3(...full.max)));
    camera.updateProjectionMatrix();
    edit.disabled = false;
    syncBox();
    status.textContent = `${file.name}\n${ply.count.toLocaleString()} splats`;
  } else {
    const b = mesh!.getBoundingBox(true);
    frame(b.min, b.max);
    if (!status.textContent?.startsWith("PLY")) status.textContent = `${file.name}\nview only`;
  }
}

// ---- orezanie (iba PLY) / crop editing (PLY only) ----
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
  status.textContent = `${fileName}\nKept ${kept.toLocaleString()} of ${ply.count.toLocaleString()}`;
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
  if (f) load(f).catch((err) => (status.textContent = `Error: ${err?.message ?? err}`));
};
// SK: bez zastavenia by #view zachytil ukazovateľ a tlačidlo by kliknutie nedostalo
// EN: without stopping it #view would capture the pointer and the button would not get the click
$("choose").onpointerdown = (e) => e.stopPropagation();
$("choose").onclick = () => $("file").click();
view.ondragover = (e) => { e.preventDefault(); document.body.classList.add("dragover"); };
view.ondragleave = () => document.body.classList.remove("dragover");
view.ondrop = (e) => {
  e.preventDefault();
  document.body.classList.remove("dragover");
  const f = e.dataTransfer?.files[0];
  if (f) load(f).catch((err) => (status.textContent = `Error: ${err?.message ?? err}`));
};

// SK: ?render= s tokenom zapne režim servera, ?speed= je v jednotkách za sekundu. ?session= s tokenom pripojí do
// spoločnej prehliadky, spolu s ?render= alebo s vlastným súborom. Rovnaké parametre fungujú aj za #: túto časť
// prehliadač neposiela hostingu stránky, takže token zostane súkromný.
// EN: ?scene=<url> · ?render=<render-server url>&token=<token> (switches to server mode) · ?pose=x,y,z,yaw,pitch · ?speed=<units per second> · ?inflight=1…10|auto
// ?session=<render-server url>&token=<token>: joins the shared viewing, together with ?render= or with an own file
// The same parameters work after #: the browser does not send that part to the host of the page, so the token stays private.
const params = linkParams(location.search, location.hash);
const sceneUrl = params.get("scene");
if (sceneUrl) loadUrl(sceneUrl).catch((err) => {
  status.textContent = `Error: ${err?.message ?? err}`;
  downloading = false;
  showDrop();
});
const p0 = params.get("pose")?.split(",").map(Number);
if (p0?.length === 5 && p0.every(Number.isFinite)) { [pose.x, pose.y, pose.z, pose.yaw, pose.pitch] = p0; keepPose = true; }
setSpeed(speed); // zobraziť predvolenú hodnotu / show the default
setSpeed(Number(params.get("speed")), true); // chýba alebo je neplatná: ignoruje sa / missing or invalid: ignored
if (params.get("inflight")) srvInFlight.value = params.get("inflight")!;
// SK: niektoré prehliadače po obnovení stránky vrátia starú voľbu v zozname, hoci viewer začína v režime klienta
// EN: some browsers restore the old choice in the list after a reload although the viewer starts in client mode
setMode("client");
if (params.get("render")) {
  srvUrl.value = params.get("render")!;
  srvToken.value = params.get("token") ?? "";
  setMode("server");
}
if (params.get("session")) {
  srvUrl.value = params.get("session")!;
  srvToken.value = params.get("token") ?? "";
  // SK: bez ?render= server snímky neposiela: scénu si každý otvorí zo súboru
  // EN: without ?render= the server sends no frames: everyone opens the scene from a file
  if (!params.get("render") && !sceneUrl) askForFile();
  joinSession();
}
