export type Point = { x: number; y: number };

/** SK: Jeden z dvoch prstov sa posunul z `last` do `now`, druhý zostal na `other`; výsledok v pixeloch.
 *  Prsty od seba = dopredu; scéna nasleduje stred medzi nimi, takže posun doprava posunie kameru doľava.
 *  EN: One of two fingers moved from `last` to `now` while the other stayed at `other`; result in pixels.
 *  Fingers apart = forward; the scene follows the midpoint, so sliding right moves the camera left. */
export function twoFingers(last: Point, now: Point, other: Point) {
  const dist = (p: Point) => Math.hypot(p.x - other.x, p.y - other.y);
  return { forward: dist(now) - dist(last), right: -(now.x - last.x) / 2, up: (now.y - last.y) / 2 };
}

/** SK: Dve rýchle ťuknutia (alebo kliknutia) na to isté miesto bez ťahania: rovnako pre myš aj prst.
 *  EN: Two quick taps (or clicks) in the same place, without dragging: works the same for a mouse and a finger. */
export class DoubleTap {
  private down: (Point & { t: number }) | null = null;
  private last: (Point & { t: number }) | null = null;

  press(p: Point, t: number) { this.down = { ...p, t }; }
  /** Druhý prst: je to gesto, nie ťuknutie. / A second finger: this is a gesture, not a tap. */
  cancel() { this.down = this.last = null; }
  /** SK: Vráti true, keď toto uvoľnenie dokončí dvojité ťuknutie.
   *  EN: Returns true when this release completes a double tap. */
  release(p: Point, t: number): boolean {
    const near = (a: Point, px: number) => Math.hypot(a.x - p.x, a.y - p.y) <= px;
    const tap = this.down && near(this.down, 8) && t - this.down.t <= 300;
    this.down = null;
    if (!tap) { this.last = null; return false; }
    const double = !!this.last && near(this.last, 25) && t - this.last.t <= 400;
    this.last = double ? null : { ...p, t };
    return double;
  }
}
