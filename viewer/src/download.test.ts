import assert from "node:assert/strict";
import { readBody } from "./download";

const parts = (...sizes: number[]) => new ReadableStream<Uint8Array>({
  start(c) { sizes.forEach((n, i) => c.enqueue(new Uint8Array(n).fill(i + 1))); c.close(); },
});
const read = async (sizes: number[], headers: Record<string, string>) => {
  const seen: number[] = [];
  const buf = await readBody(new Response(parts(...sizes), { headers }), (p) => seen.push(p));
  return { seen, bytes: [...new Uint8Array(buf)] };
};

assert.deepEqual(await read([1, 2, 1], { "content-length": "4" }), { seen: [25, 75, 100], bytes: [1, 2, 2, 3] });
// veľkosť nie je známa alebo je po kompresii / the size is unknown or is the packed one
assert.deepEqual(await read([2], {}), { seen: [], bytes: [1, 1] });
assert.deepEqual(await read([2], { "content-length": "1", "content-encoding": "gzip" }), { seen: [], bytes: [1, 1] });
await assert.rejects(read([1, 1], { "content-length": "4" }), /cut off at 50 %/);
await assert.rejects(read([3], { "content-length": "2" }), /more data/);
console.log("download.ts: ok");
