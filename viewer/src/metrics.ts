// Per-frame measurements of the viewer (client and server rendering), exported as CSV for the latency analysis.

export type Pose = { x: number; y: number; z: number; yaw: number; pitch: number }; // degrees

/** Extra per-frame values that exist only in server mode (all ms except bytes). */
export type RemoteSample = {
  poseLatency: number; // pose became current in the viewer → frame drawn
  rtt: number; // request sent → response body received
  net: number | null; // rtt − server time = network + tunnel + HTTP overhead
  server: number | null; // X-Server-Ms: whole request handling on the server
  gpuRender: number | null; // X-Render-Ms: gsplat rasterization
  readback: number | null; // X-Readback-Ms: GPU → CPU copy
  encode: number | null; // X-Encode-Ms: JPEG encoding
  bytes: number; // JPEG size
  inFlight: number; // allowed simultaneous requests
};

export type FrameSample = {
  t: number; // ms, performance.now() when the frame was submitted (client) or drawn (server)
  dt: number | null; // ms since previous frame; null for the first server frame and after a pause without movement
  cpu: number; // client: renderer.render() on the CPU; server: decoding + drawing the JPEG
  inputLatency: number | null; // ms from the oldest unprocessed input event to t; null if no input this frame
  pose: Pose;
  splats: number;
  width: number; // rendered image size in pixels
  height: number;
  mode?: "client" | "server"; // default client
  remote?: RemoteSample;
};

export type SummaryKey = "dt" | "cpu" | "inputLatency" | "poseLatency" | "rtt" | "net" | "server" | "gpuRender";

const COLUMNS = "frame,mode,t_ms,dt_ms,cpu_render_ms,input_latency_ms,x,y,z,yaw_deg,pitch_deg,splats," +
  "pose_latency_ms,rtt_ms,net_ms,server_ms,gpu_render_ms,readback_ms,encode_ms,jpeg_bytes,width,height,in_flight";

export class Recorder {
  samples: FrameSample[] = [];
  add(s: FrameSample) { this.samples.push(s); }
  clear() { this.samples = []; }

  toCsv(): string {
    const rows = this.samples.map((s, i) => {
      const r = s.remote;
      return [i, s.mode ?? "client", s.t, s.dt, s.cpu, s.inputLatency, s.pose.x, s.pose.y, s.pose.z, s.pose.yaw, s.pose.pitch, s.splats,
        r?.poseLatency, r?.rtt, r?.net, r?.server, r?.gpuRender, r?.readback, r?.encode, r?.bytes, s.width, s.height, r?.inFlight]
        .map((v) => (typeof v === "number" ? +v.toFixed(3) : v ?? "")).join(",");
    });
    return [COLUMNS, ...rows].join("\n") + "\n";
  }

  /** mean / median / 95th percentile of a column; samples without a value are skipped. */
  summary(key: SummaryKey) {
    const pick = (s: FrameSample): number | null | undefined =>
      key === "dt" || key === "cpu" || key === "inputLatency" ? s[key] : s.remote?.[key];
    const v = this.samples.map(pick).filter((x): x is number => typeof x === "number").sort((a, b) => a - b);
    if (!v.length) return null;
    const q = (p: number) => v[Math.min(v.length - 1, Math.ceil(p * v.length) - 1)]; // nearest-rank percentile
    return { n: v.length, mean: v.reduce((a, b) => a + b, 0) / v.length, p50: q(0.5), p95: q(0.95) };
  }

  /** Average FPS over the recording and FPS of the slowest 1 % of frames; the first frame is skipped (its dt began before the recording), pauses (dt null) too. */
  fps() {
    const v = this.samples.slice(1).map((s) => s.dt).filter((x): x is number => x !== null && x > 0).sort((a, b) => b - a);
    if (!v.length) return null;
    const avg = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
    return { mean: 1000 / avg(v), low1: 1000 / avg(v.slice(0, Math.ceil(v.length / 100))) };
  }
}
