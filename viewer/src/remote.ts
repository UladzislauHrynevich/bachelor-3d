// Server-side rendering client: sends the camera pose to gpu/render_server.py, draws the returned JPEG.
// Pure helpers (renderUrl, orbitPose, parseTimings) have no DOM dependencies and are tested in remote.test.ts.

import type { Pose } from "./metrics";

export type RenderParams = { w: number; h: number; fov: number; q: number };

/** GET /render URL in the format of gpu/render_server.py (same pose convention as this viewer). */
export function renderUrl(base: string, token: string, pose: Pose, p: RenderParams): string {
  const u = new URL("render", base.endsWith("/") ? base : base + "/");
  const r = (v: number) => String(+v.toFixed(4));
  u.search = new URLSearchParams({
    token, x: r(pose.x), y: r(pose.y), z: r(pose.z), yaw: r(pose.yaw), pitch: r(pose.pitch),
    w: String(Math.round(p.w)), h: String(Math.round(p.h)), fov: r(p.fov), q: String(Math.round(p.q)),
  }).toString();
  return u.toString();
}

/** Server-side timing headers (ms); missing or malformed values become null. */
export type ServerTimings = { render: number | null; readback: number | null; encode: number | null; server: number | null };

export function parseTimings(get: (name: string) => string | null): ServerTimings {
  const n = (k: string) => { const v = get(k); const x = v === null ? NaN : Number(v); return Number.isFinite(x) ? x : null; };
  return { render: n("X-Render-Ms"), readback: n("X-Readback-Ms"), encode: n("X-Encode-Ms"), server: n("X-Server-Ms") };
}

export type Orbit = { cx: number; cy: number; cz: number; radius: number; height: number; periodSec: number };

/** Deterministic benchmark path: one circle around the centre per period, camera always looking at the centre.
 *  The same path is flown in client and server mode, so their measurements are comparable. */
export function orbitPose(o: Orbit, tSec: number): Pose {
  const a = (2 * Math.PI * tSec) / o.periodSec;
  const x = o.cx + o.radius * Math.sin(a), y = o.cy + o.height, z = o.cz + o.radius * Math.cos(a);
  const dx = o.cx - x, dy = o.cy - y, dz = o.cz - z;
  const deg = 180 / Math.PI;
  return { x, y, z, yaw: Math.atan2(-dx, -dz) * deg, pitch: Math.atan2(dy, Math.hypot(dx, dz)) * deg };
}

export type RemoteFrame = {
  pose: Pose; // the pose this image was rendered for
  sentAt: number; // performance.now() when the request was sent
  poseSetAt: number; // when the rendered pose became current in the viewer (≤ sentAt)
  inputAt: number | null; // oldest user input folded into this pose, if any
  receivedAt: number; // response body fully received
  drawnAt: number; // decoded and drawn to the canvas
  afterPause: boolean; // the camera stood still before this pose: the time since the previous frame is not a frame time
  width: number; // size of the received image
  height: number;
  bytes: number;
  timings: ServerTimings;
};

const PAUSE_MS = 200; // no new pose for this long while the server is free = the camera stood still

const samePose = (a: Pose, b: Pose) => a.x === b.x && a.y === b.y && a.z === b.z && a.yaw === b.yaw && a.pitch === b.pitch;

/** Keeps at most one request in flight and always renders the newest pose (older poses are skipped, not queued). */
export class RemoteView {
  private busy = false;
  private lastSent: Pose | null = null;
  private poseSetAt = 0;
  private inputAt: number | null = null;
  private retryAt = 0;
  private idleSince: number | null = null; // when the current pose turned out to be already rendered
  lastError = "";
  onFrame: (f: RemoteFrame) => void = () => {};

  constructor(private canvas: HTMLCanvasElement, public base: string, public token: string) {}

  /** Called every animation frame with the current pose. */
  tick(pose: Pose, p: RenderParams, now: number, inputAt: number | null) {
    if (this.lastSent && samePose(this.lastSent, pose)) {
      // nothing to render: an input that did not move the camera (e.g. Z in server mode) must not be charged to a later frame
      this.inputAt = null;
      this.poseSetAt = 0;
      if (!this.busy) this.idleSince ??= now;
      return;
    }
    if (inputAt !== null && this.inputAt === null) this.inputAt = inputAt;
    if (now < this.retryAt) return; // back off after an error instead of hammering the server
    if (this.busy) { if (!this.poseSetAt) this.poseSetAt = now; return; }
    const afterPause = this.idleSince !== null && now - this.idleSince >= PAUSE_MS;
    this.idleSince = null;
    this.send({ ...pose }, p, this.poseSetAt || now, afterPause);
  }

  /** Forget the last pose so the next tick re-renders (e.g. after a resize or a new URL). */
  invalidate() { this.lastSent = null; }

  private async send(pose: Pose, p: RenderParams, poseSetAt: number, afterPause: boolean) {
    this.busy = true;
    this.lastSent = pose;
    this.poseSetAt = 0;
    const inputAt = this.inputAt;
    this.inputAt = null;
    const sentAt = performance.now();
    try {
      const res = await fetch(renderUrl(this.base, this.token, pose, p), { cache: "no-store" });
      if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
      const blob = await res.blob();
      const receivedAt = performance.now();
      const bmp = await createImageBitmap(blob);
      if (this.canvas.width !== bmp.width || this.canvas.height !== bmp.height) {
        this.canvas.width = bmp.width; this.canvas.height = bmp.height;
      }
      this.canvas.getContext("2d")!.drawImage(bmp, 0, 0);
      const { width, height } = bmp;
      bmp.close();
      const drawnAt = performance.now();
      this.lastError = "";
      this.onFrame({ pose, sentAt, poseSetAt, inputAt, receivedAt, drawnAt, afterPause, width, height, bytes: blob.size, timings: parseTimings((k) => res.headers.get(k)) });
    } catch (e) {
      this.lastError = (e as Error).message;
      this.lastSent = null; // retry, but not before a second has passed
      this.retryAt = performance.now() + 1000;
    } finally {
      this.busy = false;
    }
  }
}
