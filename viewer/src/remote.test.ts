// Self-check for remote.ts: request URL, timing headers, benchmark orbit.
import assert from "node:assert/strict";
import { renderUrl, parseTimings, orbitPose } from "./remote.ts";

const pose = { x: 1.23456789, y: 0, z: -5, yaw: 90, pitch: -10 };
const u = new URL(renderUrl("https://abc.trycloudflare.com", "tok", pose, { w: 960.4, h: 540, fov: 60, q: 80 }));
assert.equal(u.pathname, "/render");
assert.deepEqual(Object.fromEntries(u.searchParams), {
  token: "tok", x: "1.2346", y: "0", z: "-5", yaw: "90", pitch: "-10", w: "960", h: "540", fov: "60", q: "80",
});
// base with a path prefix and trailing slash keeps the prefix
assert.equal(new URL(renderUrl("http://h:8765/gpu/", "t", pose, { w: 1, h: 1, fov: 60, q: 80 })).pathname, "/gpu/render");

const h: Record<string, string> = { "X-Render-Ms": "12.5", "X-Readback-Ms": "0.8", "X-Server-Ms": "oops" };
assert.deepEqual(parseTimings((k) => h[k] ?? null), { render: 12.5, readback: 0.8, encode: null, server: null });

// orbit: starts on +Z of the centre, looks at the centre, closes after one period
const o = { cx: 1, cy: 2, cz: 3, radius: 4, height: 0, periodSec: 20 };
const p0 = orbitPose(o, 0);
assert.ok(Math.abs(p0.x - 1) < 1e-9 && Math.abs(p0.z - 7) < 1e-9 && Math.abs(p0.yaw) < 1e-9 && Math.abs(p0.pitch) < 1e-9);
const p5 = orbitPose(o, 5); // quarter turn: camera on +X, looking toward −X → yaw +90°
assert.ok(Math.abs(p5.x - 5) < 1e-9 && Math.abs(p5.yaw - 90) < 1e-9);
const p20 = orbitPose(o, 20);
assert.ok(Math.abs(p20.x - p0.x) < 1e-9 && Math.abs(p20.z - p0.z) < 1e-9);
const up = orbitPose({ ...o, height: 4 }, 0); // above the centre → looks down 45°
assert.ok(Math.abs(up.pitch + 45) < 1e-9);
console.log("remote.ts: ok");
import "./route.test.ts"; // part of npm test
