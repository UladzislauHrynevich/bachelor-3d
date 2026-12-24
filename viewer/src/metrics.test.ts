// SK: Samokontrola metrics.ts: tvar CSV a percentily metódou najbližšieho poradia.
// EN: Self-check for metrics.ts: CSV layout and nearest-rank percentiles.
import assert from "node:assert/strict";
import { Recorder } from "./metrics.ts";

const pose = { x: 1, y: 2, z: 3, yaw: 90, pitch: -10 };
const r = new Recorder();
for (let i = 1; i <= 20; i++) r.add({ t: i * 16, dt: i, cpu: 0.5, inputLatency: i % 2 ? null : i, pose, splats: 7, width: 800, height: 600 });

const lines = r.toCsv().trim().split("\n");
assert.equal(lines.length, 21);
assert.equal(lines[0], "frame,mode,t_ms,dt_ms,cpu_render_ms,input_latency_ms,x,y,z,yaw_deg,pitch_deg,splats," +
  "pose_latency_ms,rtt_ms,net_ms,server_ms,gpu_render_ms,readback_ms,encode_ms,jpeg_bytes,width,height,in_flight");
// latencia null, bez remote → prázdne bunky / null latency, no remote → empty cells
assert.equal(lines[1], "0,client,16,1,0.5,,1,2,3,90,-10,7,,,,,,,,,800,600,");
assert.equal(lines[2], "1,client,32,2,0.5,2,1,2,3,90,-10,7,,,,,,,,,800,600,");

assert.deepEqual(r.summary("dt"), { n: 20, mean: 10.5, p50: 10, p95: 19 });
// iba párne snímky / only even frames
assert.deepEqual(r.summary("inputLatency"), { n: 10, mean: 11, p50: 10, p95: 20 });
assert.equal(r.summary("rtt"), null); // vzorky klienta nemajú časť remote / client samples have no remote part

// vzorka z režimu servera / server-mode sample
r.add({
  t: 500, dt: 40, cpu: 3, inputLatency: 90, pose, splats: 0, width: 960, height: 540, mode: "server",
  remote: { poseLatency: 85, rtt: 80, net: 50, server: 30, gpuRender: 12, readback: 2, encode: 9, bytes: 123456, inFlight: 3 },
});
assert.equal(r.toCsv().trim().split("\n")[21], "20,server,500,40,3,90,1,2,3,90,-10,0,85,80,50,30,12,2,9,123456,960,540,3");
assert.deepEqual(r.summary("net"), { n: 1, mean: 50, p50: 50, p95: 50 });

r.clear();
assert.equal(r.summary("cpu"), null);
console.log("metrics.ts: ok");

// SK: fps: 1 vynechaná + 99 snímok po 10 ms + 1 snímka 110 ms → 100 snímok za 1,1 s, najpomalšie 1 % je jediná snímka
// 110 ms
// EN: fps: 1 skipped + 99 frames of 10 ms + 1 frame of 110 ms → 100 frames in 1.1 s, slowest 1 % is the single 110 ms frame
const fr = new Recorder();
for (const dt of [5000, ...Array(99).fill(10), 110]) fr.add({ t: 0, dt, cpu: 1, inputLatency: null, pose: { x: 0, y: 0, z: 0, yaw: 0, pitch: 0 }, splats: 1, width: 1, height: 1 });
assert.ok(Math.abs(fr.fps()!.mean - 100 / 1.1) < 1e-9 && Math.abs(fr.fps()!.low1 - 1000 / 110) < 1e-9);
// SK: pauza bez pohybu (dt null) je prázdna bunka a nemení FPS ani súhrn dt
// EN: a pause without movement (dt null) is an empty cell and changes neither FPS nor the dt summary
const before = [fr.fps(), fr.summary("dt")];
fr.add({ t: 0, dt: null, cpu: 1, inputLatency: null, pose, splats: 1, width: 1, height: 1 });
assert.deepEqual([fr.fps(), fr.summary("dt")], before);
assert.equal(fr.toCsv().trim().split("\n").at(-1)!.split(",")[3], "");
