// SK: Vyrovnanie horizontu: COLMAP volí osi sveta ľubovoľne, scéna preto môže byť naklonená; kamera viewera sama náklon
// nemá.
// EN: Horizon levelling: COLMAP picks arbitrary world axes, so a scene can be tilted; the viewer camera itself has no roll.
import * as THREE from "three";

/** SK: Otočí scénu o `deg` okolo vodorovného smeru pohľadu, kamera zostane na tom istom mieste scény.
 *  EN: Rotates the scene by `deg` around the horizontal view direction, keeping the camera at the same spot of the scene. */
export function rollScene(tilt: THREE.Quaternion, pos: THREE.Vector3, yawDeg: number, deg: number) {
  const yaw = THREE.MathUtils.degToRad(yawDeg);
  const forward = new THREE.Vector3(-Math.sin(yaw), 0, -Math.cos(yaw));
  const d = new THREE.Quaternion().setFromAxisAngle(forward, THREE.MathUtils.degToRad(deg));
  return { tilt: d.clone().multiply(tilt).normalize(), pos: pos.clone().applyQuaternion(d) };
}
