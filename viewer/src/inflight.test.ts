import assert from "node:assert/strict";
import { InFlightControl } from "./inflight";

/** SK: Linka s pevnou vzdialenosťou a jedným úzkym miestom, ktoré spracuje snímku za `service` ms; vráti stav po `sec`
 *  sekundách.
 *  EN: Link with a fixed distance and one bottleneck that handles one frame per `service` ms; returns the state after `sec`. */
function simulate(distance: number, service: number, sec: number, c = new InFlightControl(6)) {
  let free = 0;
  const flying: { done: number; rtt: number }[] = [], late: { rtt: number; limit: number }[] = [];
  for (let t = 0; t < sec * 1000; t += 1000 / 60) {
    for (const f of flying.filter((x) => x.done <= t)) {
      flying.splice(flying.indexOf(f), 1);
      c.add(f.rtt, true);
      if (t > sec * 500) late.push({ rtt: f.rtt, limit: c.limit });
    }
    if (flying.length < c.limit) {
      free = Math.max(free, t + distance / 2) + service;
      flying.push({ done: free + distance / 2, rtt: free + distance / 2 - t });
    }
  }
  return { fps: late.length / (sec / 2), rtt: late.reduce((a, x) => a + x.rtt, 0) / late.length };
}

// SK: rýchla linka, GPU 14 ms: jedna požiadavka by dala najviac 11 FPS
// EN: fast link, GPU 14 ms: one request would give at most 11 FPS
const near = simulate(80, 14, 20);
assert.ok(near.fps > 30 && near.rtt < 130, JSON.stringify(near));
// SK: linka potrebuje 0,9 s na snímku: ďalšie požiadavky sa nesmú hromadiť
// EN: the link needs 0.9 s per frame: more requests must not pile up
const slow = simulate(200, 900, 120);
assert.ok(slow.rtt < 1.3 * 1100, JSON.stringify(slow));
// SK: linka sa počas relácie zhorší, rad sa potom musí vyprázdniť
// EN: the link gets worse during the session, then the queue must drain
const c = new InFlightControl(6);
simulate(80, 14, 20, c);
assert.ok(c.limit >= 4);
simulate(80, 300, 60, c);
assert.ok(c.limit <= 2, String(c.limit));
c.add(5000, false); c.reset();
assert.equal(c.limit, 1);
console.log("inflight.ts: ok", near, slow);
