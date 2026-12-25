// SK: Kreslí cez obraz avatary ostatných a značky všetkých. Je to plochá vrstva, lebo v režime servera má prehliadač iba
// JPEG bez hĺbky: veci za stenou cez ňu vidno.
// EN: Draws other people's avatars and everyone's markers over the picture. A flat overlay, because in server mode the
// browser has only a JPEG without depth: things behind a wall are visible through it.

import * as THREE from "three";
import { faceOf, plainName } from "./avatar";

export type Rect = { x: number; y: number; w: number; h: number };
export type Avatar = { pos: THREE.Vector3; rot: THREE.Quaternion; color: string; name: string };
export type Marker = { pos: THREE.Vector3; color: string; name: string };
type P2 = { x: number; y: number };

/** SK: Kde leží obraz s daným pomerom strán vo w×h pri object-fit: contain.
 *  EN: Where an image of the given aspect lies inside w×h with object-fit: contain. */
export function containRect(w: number, h: number, aspect: number): Rect {
  const rw = Math.min(w, h * aspect), rh = rw / aspect;
  return { x: (w - rw) / 2, y: (h - rh) / 2, w: rw, h: rh };
}

export const toCamera = (p: THREE.Vector3, cam: THREE.PerspectiveCamera) => p.clone().applyMatrix4(cam.matrixWorldInverse);

/** Bod v súradniciach kamery (vpredu: z < 0) → pixel. / Point in camera coordinates (in front: z < 0) → pixel. */
export function toPixel(c: THREE.Vector3, cam: THREE.PerspectiveCamera, r: Rect): P2 {
  const half = Math.tan(THREE.MathUtils.degToRad(cam.fov) / 2);
  return { x: r.x + r.w / 2 * (1 + c.x / (-c.z * half * cam.aspect)), y: r.y + r.h / 2 * (1 - c.y / (-c.z * half)) };
}

/** SK: Úsečka v pixeloch, orezaná rovinou `near` pred kamerou; null, ak je celá za ňou.
 *  EN: Segment in pixels, cut at the plane `near` in front of the camera; null when it is all behind. */
export function segment(a: THREE.Vector3, b: THREE.Vector3, near: number, cam: THREE.PerspectiveCamera, r: Rect): [P2, P2] | null {
  if (a.z > -near && b.z > -near) return null;
  const cut = (inside: THREE.Vector3, out: THREE.Vector3) => out.z <= -near ? out : inside.clone().lerp(out, (-near - inside.z) / (out.z - inside.z));
  return [toPixel(cut(b, a), cam, r), toPixel(cut(a, b), cam, r)];
}

/** SK: Vec mimo obrazu: miesto na jeho okraji a smer, kam sa otočiť.
 *  EN: A thing outside the picture: a place at its edge and the direction to turn. */
export function edge(c: THREE.Vector3, r: Rect, margin: number): P2 & { angle: number } {
  const len = Math.hypot(c.x, c.y);
  const dx = len ? c.x / len : 1, dy = len ? -c.y / len : 0; // os y obrazovky ide nadol / screen y goes down
  const k = Math.min((r.w / 2 - margin) / Math.abs(dx || 1e-9), (r.h / 2 - margin) / Math.abs(dy || 1e-9));
  return { x: r.x + r.w / 2 + dx * k, y: r.y + r.h / 2 + dy * k, angle: Math.atan2(dy, dx) };
}

// SK: symbol kamery: vrchol, štyri rohy roviny obrazu, trojuholník ukazuje, kde je hore
// EN: camera symbol: apex, four corners of the picture plane, a triangle showing which way is up
const SHAPE = [[0, 0, 0], [-.8, -.5, -1], [.8, -.5, -1], [.8, .5, -1], [-.8, .5, -1], [-.3, .6, -1], [.3, .6, -1], [0, 1, -1]].map((v) => new THREE.Vector3(...v));
const LINES = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1], [5, 6], [6, 7], [7, 5]];
// SK: podiel vzdialenosti: v režime servera nepoznáme veľkosť scény, preto má symbol na obrazovke stálu veľkosť
// EN: of the distance: the size of the scene is unknown in server mode, so the symbol has a constant size on screen
const SIZE = 0.06;

const inside = (p: P2, r: Rect) => p.x >= r.x && p.x <= r.x + r.w && p.y >= r.y && p.y <= r.y + r.h;

function label(g: CanvasRenderingContext2D, text: string, x: number, y: number, color: string, r: Rect) {
  const w = g.measureText(text).width + 10;
  x = Math.max(r.x + w / 2, Math.min(r.x + r.w - w / 2, x));
  g.fillStyle = "#000b";
  g.fillRect(x - w / 2, y - 9, w, 18);
  g.fillStyle = color;
  g.fillText(text, x, y);
}

const HEAD = 17; // polomer avatara v pixeloch / radius of an avatar in pixels

/** SK: Hlava účastníka: krúžok jeho farby so smajlíkom alebo prvým písmenom mena.
 *  EN: Head of a participant: a circle of their colour with the emoji or the first letter of the name. */
function head(g: CanvasRenderingContext2D, a: Avatar, x: number, y: number) {
  const face = faceOf(a.name), emoji = /\p{Extended_Pictographic}/u.test(face);
  g.beginPath(); g.arc(x, y, HEAD, 0, 7);
  g.fillStyle = emoji ? "#222" : a.color; g.fill();
  g.strokeStyle = "#000a"; g.lineWidth = 6; g.stroke();
  g.strokeStyle = emoji ? a.color : "#fff"; g.lineWidth = 3; g.stroke();
  g.save();
  g.font = emoji ? "20px system-ui, sans-serif" : "bold 17px system-ui, sans-serif";
  g.fillStyle = "#111";
  g.fillText(face, x, y + 1);
  g.restore();
}

/** Šípka na okraji obrazu, ukazuje, kam sa otočiť. / Arrow at the edge of the picture, shows where to turn. */
function arrow(g: CanvasRenderingContext2D, e: { x: number; y: number; angle: number }, color: string, shift = 0) {
  g.save();
  g.translate(e.x, e.y); g.rotate(e.angle); g.translate(shift, 0);
  g.fillStyle = color; g.strokeStyle = "#000a"; g.lineWidth = 2;
  g.beginPath(); g.moveTo(16, 0); g.lineTo(-8, -11); g.lineTo(-8, 11); g.closePath(); g.fill(); g.stroke();
  g.restore();
}

/** SK: `cam` je kamera obrazu na obrazovke; jej matice musia byť aktuálne.
 *  EN: `cam` is the camera of the picture on screen; its matrices must be up to date. */
export function drawOverlay(g: CanvasRenderingContext2D, cam: THREE.PerspectiveCamera, r: Rect, avatars: Avatar[], markers: Marker[]) {
  g.save();
  g.beginPath(); g.rect(r.x, r.y, r.w, r.h); g.clip();
  g.font = "12px system-ui, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.lineJoin = "round";
  for (const a of avatars) {
    const apex = toCamera(a.pos, cam), dist = apex.length();
    // rovnaké miesto ako ja, napr. hneď po otvorení odkazu / the same place as mine, e.g. right after opening the link
    if (dist < 1e-6) continue;
    const pts = SHAPE.map((v) => toCamera(v.clone().multiplyScalar(dist * SIZE).applyQuaternion(a.rot).add(a.pos), cam));
    const path = new Path2D();
    for (const [i, j] of LINES) {
      const s = segment(pts[i], pts[j], dist * 0.02, cam, r);
      if (s) { path.moveTo(s[0].x, s[0].y); path.lineTo(s[1].x, s[1].y); }
    }
    // tmavý okraj: čitateľné aj na svetlej scéne / dark edge: readable on a light scene too
    g.strokeStyle = "#000a"; g.lineWidth = 5; g.stroke(path);
    g.strokeStyle = a.color; g.lineWidth = 2; g.stroke(path);
    const p = apex.z < 0 ? toPixel(apex, cam, r) : null;
    const text = plainName(a.name);
    if (p && inside(p, r)) {
      head(g, a, p.x, p.y);
      if (text) label(g, text, p.x, p.y + HEAD + 14, a.color, r);
    } else {
      const e = edge(apex, r, HEAD + 26);
      arrow(g, e, a.color, HEAD + 6);
      head(g, a, e.x, e.y);
      if (text) label(g, text, e.x, e.y + (e.y > r.y + r.h / 2 ? -1 : 1) * (HEAD + 14), a.color, r);
    }
  }
  for (const m of markers) {
    const c = toCamera(m.pos, cam);
    const p = c.z < 0 ? toPixel(c, cam, r) : null;
    if (p && inside(p, r)) {
      for (const [color, width] of [["#000a", 6], [m.color, 3]] as const) {
        g.strokeStyle = color; g.lineWidth = width;
        g.beginPath(); g.arc(p.x, p.y, 11, 0, 7); g.stroke();
      }
      g.fillStyle = m.color;
      g.beginPath(); g.arc(p.x, p.y, 3, 0, 7); g.fill();
      label(g, m.name, p.x, p.y - 26, m.color, r);
    } else {
      const e = edge(c, r, 24);
      arrow(g, e, m.color);
      label(g, m.name, e.x, e.y + (e.y > r.y + r.h / 2 ? -24 : 24), m.color, r);
    }
  }
  g.restore();
}
