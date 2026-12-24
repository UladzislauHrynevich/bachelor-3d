export type Point = { x: number; y: number };

/** One of two fingers moved from `last` to `now` while the other stayed at `other`; result in pixels.
 *  Fingers apart = forward; the scene follows the midpoint, so sliding right moves the camera left. */
export function twoFingers(last: Point, now: Point, other: Point) {
  const dist = (p: Point) => Math.hypot(p.x - other.x, p.y - other.y);
  return { forward: dist(now) - dist(last), right: -(now.x - last.x) / 2, up: (now.y - last.y) / 2 };
}
