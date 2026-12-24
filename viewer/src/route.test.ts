// SK: Samokontrola route.ts a pribalenej trasy: prechádza nasnímanými pózami, neprekročí konce, neskáče.
// EN: Self-check for route.ts and the shipped route: passes through the filmed poses, stays inside the ends, no jumps.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { routePose, routeSeconds, shiftLeft, novelty, type Route } from "./route.ts";

const r: Route = JSON.parse(readFileSync(new URL("../public/routes/room.json", import.meta.url), "utf8"));
const T = routeSeconds(r);
for (const p of r.poses) {
  const q = routePose(r, p[0] - r.poses[0][0]);
  [q.x, q.y, q.z, q.yaw, q.pitch].forEach((v, k) => assert.ok(Math.abs(v - p[k + 1]) < 1e-6));
}
assert.deepEqual(routePose(r, -1), routePose(r, 0));
assert.deepEqual(routePose(r, T + 1), routePose(r, T));
let prev = routePose(r, 0);
// jedna snímka obrazovky: menej než asi 5 cm a 1 stupeň / one display frame: under 5 cm-ish and 1 degree
for (let t = 0; t <= T; t += 1 / 60) {
  const q = routePose(r, t);
  assert.ok(Math.hypot(q.x - prev.x, q.y - prev.y, q.z - prev.z) < 0.05 && Math.abs(q.yaw - prev.yaw) < 1, `jump at ${t}`);
  prev = q;
}
assert.equal(r.cameras.length, 261);
// SK: pozerá po −Z → vľavo je −X; yaw 90 pozerá po −X → vľavo je +Z
// EN: looks down −Z → left is −X; yaw 90 looks down −X → left is +Z
const z0 = { x: 0, y: 0, z: 0, yaw: 0, pitch: 0 };
assert.deepEqual(shiftLeft(z0, 2), { ...z0, x: -2 });
const w = shiftLeft({ ...z0, yaw: 90 }, 2);
assert.ok(Math.abs(w.x) < 1e-9 && Math.abs(w.z - 2) < 1e-9);
assert.equal(novelty(r, { ...z0, x: r.cameras[7][0], y: r.cameras[7][1], z: r.cameras[7][2] }), 0);
assert.ok(novelty(r, routePose(r, 0)) < 0.3 && novelty(r, { ...z0, y: 50 }) > 40);
console.log("route.ts ok");
