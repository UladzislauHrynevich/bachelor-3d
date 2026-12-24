// Horizon levelling: COLMAP picks arbitrary world axes, so a scene can be tilted; the viewer camera itself has no roll.
import * as THREE from "three";

/** Rotates the scene by `deg` around the horizontal view direction, keeping the camera at the same spot of the scene. */
export function rollScene(tilt: THREE.Quaternion, pos: THREE.Vector3, yawDeg: number, deg: number) {
  const yaw = THREE.MathUtils.degToRad(yawDeg);
  const forward = new THREE.Vector3(-Math.sin(yaw), 0, -Math.cos(yaw));
  const d = new THREE.Quaternion().setFromAxisAngle(forward, THREE.MathUtils.degToRad(deg));
  return { tilt: d.clone().multiply(tilt).normalize(), pos: pos.clone().applyQuaternion(d) };
}
