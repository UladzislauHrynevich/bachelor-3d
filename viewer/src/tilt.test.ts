import assert from "node:assert/strict";
import * as THREE from "three";
import { rollScene } from "./tilt";

const close = (a: THREE.Vector3, b: THREE.Vector3) => assert.ok(a.distanceTo(b) < 1e-9, `${a.toArray()} != ${b.toArray()}`);
const pos = new THREE.Vector3(-4.6, -2.35, -1.3), t0 = new THREE.Quaternion();

// kamera zostáva v tom istom bode scény / the camera stays at the same point of the scene
const r = rollScene(t0, pos, -79.4, 12);
close(pos.clone().applyQuaternion(t0.clone().invert()), r.pos.clone().applyQuaternion(r.tilt.clone().invert()));

// SK: yaw 0 pozerá po -Z: kladný náklon otáča scénu na obrazovke v smere hodín (jej smer hore sa kloní k +X)
// EN: yaw 0 looks down -Z: a positive roll turns the scene clockwise on screen (its up vector leans to +X)
const up = new THREE.Vector3(0, 1, 0).applyQuaternion(rollScene(t0, pos, 0, 10).tilt);
assert.ok(up.x > 0.17 && up.x < 0.18 && Math.abs(up.z) < 1e-9);

// SK: naklonená scéna sa vyrovná opačným náklonom pri ľubovoľnom yaw
// EN: a tilted scene is levelled by rolling back, from any yaw
const tilted = rollScene(t0, pos, 35, 20), back = rollScene(tilted.tilt, tilted.pos, 35, -20);
close(back.pos, pos);
assert.ok(back.tilt.angleTo(t0) < 1e-6);
console.log("tilt.ts: ok");
