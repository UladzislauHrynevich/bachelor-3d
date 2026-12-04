// Per-frame measurements of the client viewer, exported as CSV for the latency analysis.

export type Pose = { x: number; y: number; z: number; yaw: number; pitch: number }; // degrees

export type FrameSample = {
  t: number; // ms, performance.now() after renderer.render() returned
  dt: number; // ms since previous frame (rAF to rAF)
  cpu: number; // ms spent in renderer.render() on the CPU (GPU work is asynchronous, not included)
  inputLatency: number | null; // ms from the oldest unprocessed input event to t; null if no input this frame
  pose: Pose;
  splats: number;
};

export class Recorder {
  samples: FrameSample[] = [];
  add(s: FrameSample) { this.samples.push(s); }
  clear() { this.samples = []; }

  toCsv(): string {
    const head = "frame,t_ms,dt_ms,cpu_render_ms,input_latency_ms,x,y,z,yaw_deg,pitch_deg,splats";
    const rows = this.samples.map((s, i) =>
      [i, s.t, s.dt, s.cpu, s.inputLatency ?? "", s.pose.x, s.pose.y, s.pose.z, s.pose.yaw, s.pose.pitch, s.splats]
        .map((v) => (typeof v === "number" ? +v.toFixed(3) : v)).join(","));
    return [head, ...rows].join("\n") + "\n";
  }

  /** mean / median / 95th percentile of a column; null-valued samples are skipped. */
  summary(key: "dt" | "cpu" | "inputLatency") {
    const v = this.samples.map((s) => s[key]).filter((x): x is number => x !== null).sort((a, b) => a - b);
    if (!v.length) return null;
    const q = (p: number) => v[Math.min(v.length - 1, Math.ceil(p * v.length) - 1)]; // nearest-rank percentile
    return { n: v.length, mean: v.reduce((a, b) => a + b, 0) / v.length, p50: q(0.5), p95: q(0.95) };
  }
}
