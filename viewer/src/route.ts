// SK: Trasa kamery zaznamenaná pri natáčaní (pózy COLMAP exportované do public/routes/*.json), prechádza sa ňou pri
// meraní. Bez závislosti od DOM, testuje ju route.test.ts.
// EN: Camera route recorded during filming (COLMAP poses exported to public/routes/*.json), flown as a benchmark path.
// No DOM dependencies, tested in route.test.ts.
import type { Pose } from "./metrics";

/** SK: poses: [t_sec, x, y, z, yaw, pitch], zoradené podľa času, yaw bez skokov (môže presiahnuť ±180°).
 *  cameras: [x, y, z] každej registrovanej snímky celého videa, nielen tejto trasy.
 *  scene: regulárny výraz pre názvy .ply, ktoré majú rovnaké súradnice ako trasa.
 *  EN: poses: [t_sec, x, y, z, yaw, pitch], sorted by time, yaw unwrapped (may leave ±180°).
 *  cameras: [x, y, z] of every registered frame of the whole video, not only of this route.
 *  scene: regular expression for the .ply names that share the coordinate system of the route. */
export type Route = { name: string; scene: string; poses: number[][]; cameras: number[][] };

export const routeSeconds = (r: Route) => r.poses[r.poses.length - 1][0] - r.poses[0][0];

/** SK: Póza v čase t od začiatku trasy: Catmull-Rom medzi nasnímanými pózami, na oboch koncoch obmedzená.
 *  EN: Pose at time t from the start of the route: Catmull-Rom between the filmed poses, clamped at both ends. */
export function routePose(r: Route, tSec: number): Pose {
  const p = r.poses, last = p.length - 1;
  const t = Math.min(Math.max(p[0][0] + tSec, p[0][0]), p[last][0]);
  let i = 0;
  while (i < last - 1 && p[i + 1][0] <= t) i++;
  const a = p[Math.max(0, i - 1)], b = p[i], c = p[i + 1], d = p[Math.min(last, i + 2)];
  const u = (t - b[0]) / (c[0] - b[0]);
  const at = (k: number) => 0.5 * (2 * b[k] + (c[k] - a[k]) * u + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * u * u + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * u ** 3);
  return { x: at(1), y: at(2), z: at(3), yaw: at(4), pitch: at(5) };
}

/** SK: Rovnaký smer pohľadu, kamera posunutá o d jednotiek doľava (trasa zatáča doľava, takže d > 0 ide dovnútra kruhu,
 *  preč od nasnímanej dráhy).
 *  EN: Same view direction, camera moved d units to its left (the route turns left, so d > 0 goes inside the circle, away from the filmed path). */
export function shiftLeft(p: Pose, d: number): Pose {
  const a = (p.yaw * Math.PI) / 180;
  return { ...p, x: p.x - Math.cos(a) * d, z: p.z + Math.sin(a) * d };
}

/** SK: Vzdialenosť k najbližšej polohe kamery pri natáčaní (jednotky scény): aký nový je pohľad. Smer pohľadu sa
 *  neberie do úvahy.
 *  EN: Distance to the closest filmed camera position (scene units): how new the viewpoint is. View direction is not taken into account. */
export function novelty(r: Route, p: Pose): number {
  let best = Infinity;
  for (const [x, y, z] of r.cameras) best = Math.min(best, Math.hypot(p.x - x, p.y - y, p.z - z));
  return best;
}
