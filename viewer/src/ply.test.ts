// SK: Samokontrola ply.ts: v pamäti vytvorí malý PLY, oreže ho a výsledok znova načíta.
// EN: Self-check for ply.ts: build a tiny PLY in memory, crop it, parse the result back.
import assert from "node:assert/strict";
import { parsePly, filterPly, bounds, coreBounds } from "./ply.ts";

function makePly(pts: [number, number, number, number][]): ArrayBuffer {
  const h = new TextEncoder().encode(
    `ply\nformat binary_little_endian 1.0\nelement vertex ${pts.length}\nproperty float x\nproperty float y\nproperty float z\nproperty float opacity\nend_header\n`);
  const out = new Uint8Array(h.length + pts.length * 16);
  out.set(h);
  const dv = new DataView(out.buffer, h.length);
  pts.forEach((p, i) => p.forEach((v, k) => dv.setFloat32(i * 16 + k * 4, v, true)));
  return out.buffer;
}

// logity nepriehľadnosti: 2 -> 0,88, -2 -> 0,12 / opacity logits: 2 -> 0.88, -2 -> 0.12
const ply = parsePly(makePly([[0, 0, 0, 2], [5, 5, 5, 2], [1, 1, 1, -2]]));
assert.equal(ply.count, 3);
assert.deepEqual(bounds(ply), { min: [0, 0, 0], max: [5, 5, 5] });

const box = filterPly(ply, { min: [-1, -1, -1], max: [2, 2, 2], minOpacity: 0 });
assert.equal(box.kept, 2);
const back = parsePly(box.bytes.buffer as ArrayBuffer);
assert.equal(back.count, 2);
assert.deepEqual(bounds(back), { min: [0, 0, 0], max: [1, 1, 1] });

assert.equal(filterPly(ply, { min: [-1, -1, -1], max: [9, 9, 9], minOpacity: 0.5 }).kept, 2);
assert.throws(() => parsePly(new TextEncoder().encode("ply\nformat ascii 1.0\nend_header\n").buffer as ArrayBuffer));

// SK: jeden vzdialený splat zväčší hranice, ale nie začiatočný pohľad / EN: one far splat grows the bounds, not the first view
const cloud = Array.from({ length: 100 }, (_, i): [number, number, number, number] => [i, i / 10, -i, 2]);
const far = parsePly(makePly([...cloud, [5000, 5000, 5000, 2]]));
assert.equal(bounds(far).max[0], 5000);
assert.deepEqual([coreBounds(far).min[0], coreBounds(far).max[0], coreBounds(far).max[2]], [2, 98, -1]);
assert.deepEqual(coreBounds(ply), bounds(ply)); // malý súbor: nič sa neodreže / a small file: nothing is cut
console.log("ply.ts: ok");
