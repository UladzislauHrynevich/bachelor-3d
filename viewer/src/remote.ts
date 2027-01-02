// SK: Klient vykresľovania na serveri: pošle pózu kamery do gpu/render_server.py a vykreslí vrátený JPEG. Čisté pomocné
// funkcie (renderUrl, orbitPose, parseTimings) nezávisia od DOM a testuje ich remote.test.ts.
// EN: Server-side rendering client: sends the camera pose to gpu/render_server.py, draws the returned JPEG.
// Pure helpers (renderUrl, orbitPose, parseTimings) have no DOM dependencies and are tested in remote.test.ts.

import type { Pose } from "./metrics";
import { InFlightControl } from "./inflight";

export type RenderParams = { w: number; h: number; fov: number; q: number };

/** SK: Adresa GET /render v tvare pre gpu/render_server.py (rovnaká konvencia pózy ako v tomto vieweri).
 *  EN: GET /render URL in the format of gpu/render_server.py (same pose convention as this viewer). */
export function renderUrl(base: string, token: string, pose: Pose, p: RenderParams): string {
  const u = new URL("render", base.endsWith("/") ? base : base + "/");
  const r = (v: number) => String(+v.toFixed(4));
  u.search = new URLSearchParams({
    token, x: r(pose.x), y: r(pose.y), z: r(pose.z), yaw: r(pose.yaw), pitch: r(pose.pitch),
    w: String(Math.round(p.w)), h: String(Math.round(p.h)), fov: r(p.fov), q: String(Math.round(p.q)),
  }).toString();
  return u.toString();
}

/** SK: Hlavičky s časmi servera (ms); chýbajúce alebo chybné hodnoty budú null.
 *  EN: Server-side timing headers (ms); missing or malformed values become null. */
export type ServerTimings = { render: number | null; readback: number | null; encode: number | null; server: number | null };

export function parseTimings(get: (name: string) => string | null): ServerTimings {
  const n = (k: string) => { const v = get(k); const x = v === null ? NaN : Number(v); return Number.isFinite(x) ? x : null; };
  return { render: n("X-Render-Ms"), readback: n("X-Readback-Ms"), encode: n("X-Encode-Ms"), server: n("X-Server-Ms") };
}

export type Orbit = { cx: number; cy: number; cz: number; radius: number; height: number; periodSec: number };

/** SK: Presne daná dráha merania: jeden kruh okolo stredu za periódu, kamera stále pozerá do stredu.
 *  V režime klienta aj servera sa letí po rovnakej dráhe, preto sa merania dajú porovnať.
 *  EN: Deterministic benchmark path: one circle around the centre per period, camera always looking at the centre.
 *  The same path is flown in client and server mode, so their measurements are comparable. */
const MAX_W = 1920, MAX_H = 1080; // limity render_server.py / render_server.py limits

/** SK: Veľkosť snímky od servera: podiel `share` z okna, v limitoch servera a s jeho pomerom strán.
 *  `density` je počet fyzických bodov na jeden CSS pixel: okno telefónu má iba okolo 400 CSS pixelov.
 *  EN: Size of a server frame: `share` of the window, inside the server limits and with the same aspect ratio.
 *  `density` is the number of physical pixels per CSS pixel: a phone window is only about 400 CSS pixels wide. */
export function frameSize(width: number, height: number, share: number, density = 1) {
  const w = width * share * density, h = height * share * density;
  const k = Math.min(1, MAX_W / w, MAX_H / h);
  return { w: Math.max(16, w * k), h: Math.max(16, h * k) };
}

export function orbitPose(o: Orbit, tSec: number): Pose {
  const a = (2 * Math.PI * tSec) / o.periodSec;
  const x = o.cx + o.radius * Math.sin(a), y = o.cy + o.height, z = o.cz + o.radius * Math.cos(a);
  const dx = o.cx - x, dy = o.cy - y, dz = o.cz - z;
  const deg = 180 / Math.PI;
  return { x, y, z, yaw: Math.atan2(-dx, -dz) * deg, pitch: Math.atan2(dy, Math.hypot(dx, dz)) * deg };
}

export type RemoteFrame = {
  pose: Pose; // póza, pre ktorú bol obraz vykreslený / the pose this image was rendered for
  sentAt: number; // performance.now() pri odoslaní požiadavky / performance.now() when the request was sent
  // SK: kedy sa vykreslená póza stala vo vieweri aktuálnou (≤ sentAt)
  // EN: when the rendered pose became current in the viewer (≤ sentAt)
  poseSetAt: number;
  // najstarší vstup používateľa zahrnutý v tejto póze, ak bol / oldest user input folded into this pose, if any
  inputAt: number | null;
  receivedAt: number; // telo odpovede celé prijaté / response body fully received
  drawnAt: number; // dekódované a vykreslené na plátno / decoded and drawn to the canvas
  // SK: kamera pred touto pózou stála: čas od predošlej snímky nie je čas snímky
  // EN: the camera stood still before this pose: the time since the previous frame is not a frame time
  afterPause: boolean;
  width: number; // veľkosť prijatého obrazu / size of the received image
  height: number;
  bytes: number;
  timings: ServerTimings;
  // SK: limit súbežných požiadaviek, s ktorým bola snímka zaznamenaná
  // EN: limit of simultaneous requests this frame was recorded with
  inFlight: number;
};

const PAUSE_MS = 200; // tak dlho bez novej pózy = kamera stála / no new pose for this long = the camera stood still
export const MAX_IN_FLIGHT = 10; // stačí na 30 FPS pri odozve 330 ms / enough for 30 FPS at a 330 ms round trip

export const samePose = (a: Pose, b: Pose) => a.x === b.x && a.y === b.y && a.z === b.z && a.yaw === b.yaw && a.pitch === b.pitch;

/** SK: Drží naraz najviac `limit` požiadaviek a vždy žiada najnovšiu pózu (medziľahlé sa preskočia, nečakajú v rade).
 *  S jednou požiadavkou nemôže byť FPS vyššie než 1/RTT; pri viacerých sa čakanie na sieť prekrýva.
 *  Odpovede môžu prísť v inom poradí: snímka staršia než tá na obrazovke sa zahodí.
 *  EN: Keeps up to `limit` requests in flight and always asks for the newest pose (poses in between are skipped, not queued).
 *  With one request the frame rate cannot exceed 1/RTT; several overlap the waiting on the network.
 *  Answers may arrive out of order: a frame older than the one on screen is dropped. */
export class RemoteView {
  fixedLimit: number | null = null; // null: vyberie sa podľa nameraného RTT / null: chosen by the measured RTT
  private control = new InFlightControl(MAX_IN_FLIGHT);
  // limit od poslednej odpovede zdržal nejakú pózu / the limit held back a pose since the last answer
  private full = false;
  dropped = 0; // snímky, ktoré prišli po novšej / frames that arrived after a newer one
  private busy = 0;
  private seq = 0; // číslo poslednej požiadavky / number of the last request
  private drawnSeq = 0; // číslo najnovšej vykreslenej snímky / number of the newest drawn frame
  // SK: požiadavka → najstarší vstup v jej póze, ktorý ešte nebolo vidieť
  // EN: request → oldest input folded into its pose and not yet seen on screen
  private inputs = new Map<number, number>();
  private lastSent: Pose | null = null;
  private poseSetAt = 0;
  private inputAt: number | null = null;
  private retryAt = 0;
  private idleSince: number | null = null; // kedy kamera zastala / when the camera stopped
  lastError = "";
  onFrame: (f: RemoteFrame) => void = () => {};
  // server na tejto adrese /render nepozná / the server at this address does not know /render
  onNotFound: () => void = () => {};

  constructor(private canvas: HTMLCanvasElement, public base: string, public token: string) {}

  get limit() { return this.fixedLimit ?? this.control.limit; }

  /** Volá sa v každej animačnej snímke s aktuálnou pózou. / Called every animation frame with the current pose. */
  tick(pose: Pose, p: RenderParams, now: number, inputAt: number | null) {
    if (this.lastSent && samePose(this.lastSent, pose)) {
      // SK: niet čo vykresliť: vstup, ktorý kamerou nepohol (napr. Z v režime servera), sa nesmie započítať neskoršej
      // snímke
      // EN: nothing to render: an input that did not move the camera (e.g. Z in server mode) must not be charged to a later frame
      this.inputAt = null;
      this.poseSetAt = 0;
      this.idleSince ??= now;
      return;
    }
    if (inputAt !== null && this.inputAt === null) this.inputAt = inputAt;
    // po chybe počkať a nezahlcovať server / back off after an error instead of hammering the server
    if (now < this.retryAt) return;
    if (this.busy >= this.limit) { this.full = true; if (!this.poseSetAt) this.poseSetAt = now; return; }
    const afterPause = this.idleSince !== null && now - this.idleSince >= PAUSE_MS;
    this.idleSince = null;
    this.send({ ...pose }, p, this.poseSetAt || now, afterPause);
  }

  /** SK: Zabudne poslednú pózu, aby sa v ďalšom tiku vykreslila znova (napr. po zmene veľkosti alebo adresy);
   *  rozbehnuté požiadavky sa nevykreslia.
   *  EN: Forget the last pose so the next tick re-renders (e.g. after a resize or a new URL); requests in flight are not drawn. */
  invalidate() { this.lastSent = null; this.drawnSeq = this.seq; this.inputs.clear(); this.control.reset(); }

  /** SK: Bod povrchu vo svete viewera na mieste (u, v) snímky vykreslenej pre `pose`, 0…1 od jej ľavého horného rohu;
   *  null = nič tam nie je.
   *  EN: Surface point in the viewer world at (u, v) of a frame rendered for `pose`, 0…1 from its top left corner; null = nothing there. */
  async pick(pose: Pose, p: RenderParams, u: number, v: number): Promise<[number, number, number] | null> {
    const url = new URL(renderUrl(this.base, this.token, pose, p));
    url.pathname = url.pathname.replace(/render$/, "pick");
    url.searchParams.set("u", u.toFixed(5));
    url.searchParams.set("v", v.toFixed(5));
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`${res.status} ${(await res.text()).slice(0, 80)}`);
    return (await res.json()).point;
  }

  /** SK: Najstarší vstup, ktorý ukazuje snímka `seq`: jej vlastný alebo z preskočenej staršej.
   *  EN: Oldest input shown by frame `seq`: its own or one of a skipped older frame. */
  private takeInput(seq: number): number | null {
    let oldest: number | null = null;
    for (const [k, t] of this.inputs) if (k <= seq) { oldest = Math.min(oldest ?? t, t); this.inputs.delete(k); }
    return oldest;
  }

  private async send(pose: Pose, p: RenderParams, poseSetAt: number, afterPause: boolean) {
    const seq = ++this.seq, inFlight = this.limit;
    this.busy++;
    this.lastSent = pose;
    this.poseSetAt = 0;
    if (this.inputAt !== null) this.inputs.set(seq, this.inputAt);
    this.inputAt = null;
    const sentAt = performance.now();
    try {
      const res = await fetch(renderUrl(this.base, this.token, pose, p), { cache: "no-store" });
      if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
      const blob = await res.blob();
      const receivedAt = performance.now();
      this.control.add(receivedAt - sentAt, this.full);
      this.full = false;
      if (seq <= this.drawnSeq) { this.dropped++; return; }
      const bmp = await createImageBitmap(blob);
      // počas dekódovania sa vykreslila novšia snímka / a newer frame was drawn during decoding
      if (seq <= this.drawnSeq) { this.dropped++; bmp.close(); return; }
      this.drawnSeq = seq;
      if (this.canvas.width !== bmp.width || this.canvas.height !== bmp.height) {
        this.canvas.width = bmp.width; this.canvas.height = bmp.height;
      }
      this.canvas.getContext("2d")!.drawImage(bmp, 0, 0);
      const { width, height } = bmp;
      bmp.close();
      const drawnAt = performance.now();
      this.lastError = "";
      this.onFrame({ pose, sentAt, poseSetAt, inputAt: this.takeInput(seq), receivedAt, drawnAt, afterPause, width, height, bytes: blob.size,
        timings: parseTimings((k) => res.headers.get(k)), inFlight });
    } catch (e) {
      if (seq <= this.drawnSeq) return; // na obrazovke je už novšia snímka / a newer frame is already on screen
      this.lastError = (e as Error).message;
      if (this.lastError.startsWith("404 ")) this.onNotFound();
      this.inputs.delete(seq);
      this.control.reset();
      this.lastSent = null; // skúsiť znova, ale najskôr po sekunde / retry, but not before a second has passed
      this.retryAt = performance.now() + 1000;
    } finally {
      this.busy--;
    }
  }
}
