// SK: Prelet kamery k vybranému miestu scény (dvojité kliknutie). Bez závislosti od DOM, testuje ho flight.test.ts.
// EN: Flight of the camera to a chosen place of the scene (double click). No DOM dependencies, tested in flight.test.ts.
import type { Pose } from "./metrics";

export const FLIGHT_SEC = 1.5;
// SK: zvyšok vzdialenosti po prelete. Podiel, nie pevná dĺžka: mierka scény z COLMAP je ľubovoľná
// EN: what is left of the distance after the flight. A share, not a fixed length: the scale of a COLMAP scene is arbitrary
export const DISTANCE_LEFT = 0.3;

/** SK: Póza v čase `tSec` od začiatku preletu. Kamera ide po priamke k cieľu, teda po lúči, na ktorom pred cieľom nie
 *  je iný povrch, a kratšou stranou sa otočí tak, aby bol cieľ v strede. Vzdialenosť klesá geometricky, aby cieľ rástol
 *  rovnomerne.
 *  EN: Pose at `tSec` from the start of the flight. The camera goes along the straight line to the target, i.e. along the
 *  ray with no other surface in front of the target, and turns the shorter way until the target is in the middle. The
 *  distance shrinks geometrically, so that the target grows evenly. */
export function flightPose(from: Pose, target: readonly [number, number, number], tSec: number): Pose {
  const t = Math.min(1, Math.max(0, tSec / FLIGHT_SEC));
  const e = t * t * (3 - 2 * t); // plynulý rozbeh aj dobeh / smooth start and stop
  const dx = target[0] - from.x, dy = target[1] - from.y, dz = target[2] - from.z;
  const flat = Math.hypot(dx, dz), deg = 180 / Math.PI;
  // priamo nad alebo pod kamerou smer yaw neexistuje / straight above or below the camera there is no yaw direction
  const yaw = flat > 1e-6 * Math.abs(dy) ? Math.atan2(-dx, -dz) * deg : from.yaw;
  const turn = yaw - from.yaw - 360 * Math.round((yaw - from.yaw) / 360);
  const pitch = Math.max(-89, Math.min(89, Math.atan2(dy, flat) * deg));
  const gone = 1 - DISTANCE_LEFT ** e;
  return {
    x: from.x + dx * gone, y: from.y + dy * gone, z: from.z + dz * gone,
    yaw: from.yaw + turn * e, pitch: from.pitch + (pitch - from.pitch) * e,
  };
}
