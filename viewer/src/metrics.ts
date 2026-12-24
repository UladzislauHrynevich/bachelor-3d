// SK: Merania viewera po snímkach (vykresľovanie u klienta aj na serveri), export do CSV na analýzu latencie.
// EN: Per-frame measurements of the viewer (client and server rendering), exported as CSV for the latency analysis.

export type Pose = { x: number; y: number; z: number; yaw: number; pitch: number }; // stupne / degrees

/** SK: Ďalšie hodnoty snímky, ktoré existujú iba v režime servera (všetko v ms okrem bytes).
 *  EN: Extra per-frame values that exist only in server mode (all ms except bytes). */
export type RemoteSample = {
  // póza sa stala aktuálnou vo vieweri → snímka vykreslená / pose became current in the viewer → frame drawn
  poseLatency: number;
  rtt: number; // požiadavka odoslaná → telo odpovede prijaté / request sent → response body received
  // rtt − čas servera = sieť + tunel + réžia HTTP / rtt − server time = network + tunnel + HTTP overhead
  net: number | null;
  // X-Server-Ms: celé spracovanie požiadavky na serveri / X-Server-Ms: whole request handling on the server
  server: number | null;
  gpuRender: number | null; // X-Render-Ms: rasterizácia gsplat / X-Render-Ms: gsplat rasterization
  readback: number | null; // X-Readback-Ms: kópia GPU → CPU / X-Readback-Ms: GPU → CPU copy
  encode: number | null; // X-Encode-Ms: kódovanie JPEG / X-Encode-Ms: JPEG encoding
  bytes: number; // veľkosť JPEG / JPEG size
  inFlight: number; // povolený počet súbežných požiadaviek / allowed simultaneous requests
};

export type FrameSample = {
  // SK: ms, performance.now() pri odoslaní snímky (klient) alebo jej vykreslení (server)
  // EN: ms, performance.now() when the frame was submitted (client) or drawn (server)
  t: number;
  // SK: ms od predošlej snímky; null pri prvej snímke servera a po pauze bez pohybu
  // EN: ms since previous frame; null for the first server frame and after a pause without movement
  dt: number | null;
  // SK: klient: renderer.render() na CPU; server: dekódovanie + vykreslenie JPEG
  // EN: client: renderer.render() on the CPU; server: decoding + drawing the JPEG
  cpu: number;
  // SK: ms od najstaršieho nespracovaného vstupu po t; null, ak v tejto snímke vstup nebol
  // EN: ms from the oldest unprocessed input event to t; null if no input this frame
  inputLatency: number | null;
  pose: Pose;
  splats: number;
  width: number; // veľkosť vykresleného obrazu v pixeloch / rendered image size in pixels
  height: number;
  mode?: "client" | "server"; // predvolene client / default client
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

  /** SK: Priemer / medián / 95. percentil stĺpca; vzorky bez hodnoty sa vynechajú.
   *  EN: mean / median / 95th percentile of a column; samples without a value are skipped. */
  summary(key: SummaryKey) {
    const pick = (s: FrameSample): number | null | undefined =>
      key === "dt" || key === "cpu" || key === "inputLatency" ? s[key] : s.remote?.[key];
    const v = this.samples.map(pick).filter((x): x is number => typeof x === "number").sort((a, b) => a - b);
    if (!v.length) return null;
    // percentil metódou najbližšieho poradia / nearest-rank percentile
    const q = (p: number) => v[Math.min(v.length - 1, Math.ceil(p * v.length) - 1)];
    return { n: v.length, mean: v.reduce((a, b) => a + b, 0) / v.length, p50: q(0.5), p95: q(0.95) };
  }

  /** SK: Priemerné FPS záznamu a FPS najpomalšieho 1 % snímok; prvá snímka sa vynechá (jej dt začalo pred záznamom),
   *  pauzy (dt null) tiež.
   *  EN: Average FPS over the recording and FPS of the slowest 1 % of frames; the first frame is skipped (its dt began before the recording), pauses (dt null) too. */
  fps() {
    const v = this.samples.slice(1).map((s) => s.dt).filter((x): x is number => x !== null && x > 0).sort((a, b) => b - a);
    if (!v.length) return null;
    const avg = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
    return { mean: 1000 / avg(v), low1: 1000 / avg(v.slice(0, Math.ceil(v.length / 100))) };
  }
}
