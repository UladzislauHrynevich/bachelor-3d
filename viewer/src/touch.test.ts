import assert from "node:assert/strict";
import { twoFingers } from "./touch";
import { linkParams } from "./link";

const o = { x: 0, y: 0 };
assert.deepEqual(twoFingers({ x: 100, y: 0 }, { x: 140, y: 0 }, o), { forward: 40, right: -20, up: 0 });
// both fingers slide 30 px down: no zoom in total, camera goes up by 30
const a = twoFingers({ x: 100, y: 0 }, { x: 100, y: 30 }, o), b = twoFingers(o, { x: 0, y: 30 }, { x: 100, y: 30 });
assert.ok(Math.abs(a.forward + b.forward) < 1e-9);
assert.equal(a.up + b.up, 30);

// link printed by gpu/render_server.py
const p = linkParams("?speed=1&token=old", "#render=https%3A%2F%2Fa-b.trycloudflare.com&token=x_-1");
assert.deepEqual([p.get("render"), p.get("token"), p.get("speed")], ["https://a-b.trycloudflare.com", "x_-1", "1"]);
assert.equal(linkParams("", "").get("render"), null);
console.log("touch.ts, link.ts: ok");
