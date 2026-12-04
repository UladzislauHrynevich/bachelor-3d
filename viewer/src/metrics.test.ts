// Self-check for metrics.ts: CSV layout and nearest-rank percentiles.
import assert from "node:assert/strict";
import { Recorder } from "./metrics.ts";

const pose = { x: 1, y: 2, z: 3, yaw: 90, pitch: -10 };
const r = new Recorder();
for (let i = 1; i <= 20; i++) r.add({ t: i * 16, dt: i, cpu: 0.5, inputLatency: i % 2 ? null : i, pose, splats: 7 });

const lines = r.toCsv().trim().split("\n");
assert.equal(lines.length, 21);
assert.equal(lines[0], "frame,t_ms,dt_ms,cpu_render_ms,input_latency_ms,x,y,z,yaw_deg,pitch_deg,splats");
assert.equal(lines[1], "0,16,1,0.5,,1,2,3,90,-10,7"); // null latency → empty cell
assert.equal(lines[2], "1,32,2,0.5,2,1,2,3,90,-10,7");

assert.deepEqual(r.summary("dt"), { n: 20, mean: 10.5, p50: 10, p95: 19 });
assert.deepEqual(r.summary("inputLatency"), { n: 10, mean: 11, p50: 10, p95: 20 }); // only even frames
r.clear();
assert.equal(r.summary("cpu"), null);
console.log("metrics.ts: ok");
