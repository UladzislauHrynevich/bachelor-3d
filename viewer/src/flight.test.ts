import assert from "node:assert/strict";
import * as THREE from "three";
import { flightPose, FLIGHT_SEC, DISTANCE_LEFT } from "./flight.ts";
import type { Pose } from "./metrics.ts";

const near = (a: number, b: number, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} ≠ ${b}`);
const view = (p: Pose, [x, y, z]: readonly number[]) => {
  const c = new THREE.PerspectiveCamera();
  c.position.set(p.x, p.y, p.z);
  c.rotation.set(THREE.MathUtils.degToRad(p.pitch), THREE.MathUtils.degToRad(p.yaw), 0, "YXZ");
  c.updateMatrixWorld();
  return c.worldToLocal(new THREE.Vector3(x, y, z));
};

const from: Pose = { x: 1, y: 2, z: 3, yaw: 20, pitch: -5 }, target = [-4, 0.5, -6] as const;
assert.deepEqual(flightPose(from, target, 0), from);
assert.deepEqual(flightPose(from, target, -1), from); // čas snímky pred štartom / frame time before the start
// SK: na konci je cieľ presne v strede, v zvyšku vzdialenosti, a póza sa už nemení
// EN: at the end the target is exactly in the middle, at the rest of the distance, and the pose no longer changes
const end = flightPose(from, target, FLIGHT_SEC), seen = view(end, target);
near(seen.x, 0); near(seen.y, 0);
near(-seen.z, DISTANCE_LEFT * Math.hypot(5, 1.5, 9));
assert.deepEqual(flightPose(from, target, 99), end);
// cestou sa iba približuje a cieľ ide k stredu / on the way it only gets closer and the target moves to the middle
let dist = Infinity, off = Infinity;
for (let t = 0; t <= FLIGHT_SEC; t += FLIGHT_SEC / 20) {
  const v = view(flightPose(from, target, t), target), o = Math.hypot(v.x, v.y) / -v.z;
  assert.ok(v.length() < dist + 1e-9 && o < off + 1e-9 && v.z < 0);
  dist = v.length(); off = o;
}
// kratšou stranou aj po viacerých otočkách / the shorter way, also after several turns
near(flightPose({ x: 0, y: 0, z: 0, yaw: 710, pitch: 0 }, [-1, 0, -1], FLIGHT_SEC).yaw, 765);
// priamo dole / straight down
const down = flightPose({ x: 0, y: 5, z: 0, yaw: 33, pitch: -80 }, [0, 0, 0], FLIGHT_SEC);
assert.deepEqual([down.yaw, down.pitch], [33, -89]);
near(down.y, 1.5);
console.log("flight.ts: ok");
