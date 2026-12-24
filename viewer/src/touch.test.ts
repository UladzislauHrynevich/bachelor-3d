import assert from "node:assert/strict";
import { twoFingers } from "./touch";
import { linkParams } from "./link";

const o = { x: 0, y: 0 };
assert.deepEqual(twoFingers({ x: 100, y: 0 }, { x: 140, y: 0 }, o), { forward: 40, right: -20, up: 0 });
// SK: oba prsty sa posunú o 30 px nadol: spolu žiadne priblíženie, kamera ide o 30 hore
// EN: both fingers slide 30 px down: no zoom in total, camera goes up by 30
const a = twoFingers({ x: 100, y: 0 }, { x: 100, y: 30 }, o), b = twoFingers(o, { x: 0, y: 30 }, { x: 100, y: 30 });
assert.ok(Math.abs(a.forward + b.forward) < 1e-9);
assert.equal(a.up + b.up, 30);

// odkaz, ktorý vypisuje gpu/render_server.py / link printed by gpu/render_server.py
const p = linkParams("?speed=1&token=old", "#render=https%3A%2F%2Fa-b.trycloudflare.com&token=x_-1");
assert.deepEqual([p.get("render"), p.get("token"), p.get("speed")], ["https://a-b.trycloudflare.com", "x_-1", "1"]);
assert.equal(linkParams("", "").get("render"), null);
console.log("touch.ts, link.ts: ok");

// SK: dvojité ťuknutie: rovnaké miesto, rýchlo, bez ťahania a druhého prsta
// EN: double tap: same place, quick, without dragging or a second finger
const { DoubleTap } = await import("./touch.ts");
const tap = (d: InstanceType<typeof DoubleTap>, x: number, t: number, toX = x) => { d.press({ x, y: 0 }, t); return d.release({ x: toX, y: 0 }, t + 50); };
let d = new DoubleTap();
// tretie ťuknutie začína odznova / the third tap starts again
assert.deepEqual([tap(d, 0, 0), tap(d, 5, 200), tap(d, 5, 400)], [false, true, false]);
assert.deepEqual([tap(new DoubleTap(), 0, 0), tap(d, 0, 2000)], [false, false]); // príliš neskoro / too late
d = new DoubleTap();
assert.deepEqual([tap(d, 0, 0), tap(d, 100, 200)], [false, false]); // inde / elsewhere
d = new DoubleTap();
// ťahanie: to bolo otáčanie / dragged: that was a turn
assert.deepEqual([tap(d, 0, 0), tap(d, 0, 200, 40)], [false, false]);
d = new DoubleTap();
tap(d, 0, 0); d.press({ x: 0, y: 0 }, 200); d.cancel();
assert.equal(d.release({ x: 0, y: 0 }, 250), false);
console.log("double tap: ok");
