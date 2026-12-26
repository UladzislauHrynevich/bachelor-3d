// SK: Samokontrola remote.ts: adresa požiadavky, hlavičky s časmi, meraný oblet.
// EN: Self-check for remote.ts: request URL, timing headers, benchmark orbit.
import assert from "node:assert/strict";
import { settled } from "./settled.ts";
import { renderUrl, parseTimings, orbitPose, RemoteView, type RemoteFrame, frameSize } from "./remote.ts";

const pose = { x: 1.23456789, y: 0, z: -5, yaw: 90, pitch: -10 };
const u = new URL(renderUrl("https://abc.trycloudflare.com", "tok", pose, { w: 960.4, h: 540, fov: 60, q: 80 }));
assert.equal(u.pathname, "/render");
assert.deepEqual(Object.fromEntries(u.searchParams), {
  token: "tok", x: "1.2346", y: "0", z: "-5", yaw: "90", pitch: "-10", w: "960", h: "540", fov: "60", q: "80",
});
// SK: základ s predponou cesty a lomkou na konci si predponu zachová
// EN: base with a path prefix and trailing slash keeps the prefix
assert.equal(new URL(renderUrl("http://h:8765/gpu/", "t", pose, { w: 1, h: 1, fov: 60, q: 80 })).pathname, "/gpu/render");

const h: Record<string, string> = { "X-Render-Ms": "12.5", "X-Readback-Ms": "0.8", "X-Server-Ms": "oops" };
assert.deepEqual(parseTimings((k) => h[k] ?? null), { render: 12.5, readback: 0.8, encode: null, server: null });

// SK: oblet: začína na +Z od stredu, pozerá do stredu, po jednej perióde sa uzavrie
// EN: orbit: starts on +Z of the centre, looks at the centre, closes after one period
const o = { cx: 1, cy: 2, cz: 3, radius: 4, height: 0, periodSec: 20 };
const p0 = orbitPose(o, 0);
assert.ok(Math.abs(p0.x - 1) < 1e-9 && Math.abs(p0.z - 7) < 1e-9 && Math.abs(p0.yaw) < 1e-9 && Math.abs(p0.pitch) < 1e-9);
// štvrť otáčky: kamera na +X, pozerá k −X → yaw +90° / quarter turn: camera on +X, looking toward −X → yaw +90°
const p5 = orbitPose(o, 5);
assert.ok(Math.abs(p5.x - 5) < 1e-9 && Math.abs(p5.yaw - 90) < 1e-9);
const p20 = orbitPose(o, 20);
assert.ok(Math.abs(p20.x - p0.x) < 1e-9 && Math.abs(p20.z - p0.z) < 1e-9);
const up = orbitPose({ ...o, height: 4 }, 0); // nad stredom → pozerá o 45° nadol / above the centre → looks down 45°
assert.ok(Math.abs(up.pitch + 45) < 1e-9);

// SK: RemoteView proti falošnému serveru: vstup bez pohybu, pauzy, veľkosť obrazu
// EN: RemoteView against a fake server: input without movement, pauses, image size
const g = globalThis as any;
g.fetch = async () => new Response(new Blob(["jpeg"]));
g.createImageBitmap = async () => ({ width: 640, height: 360, close() {} });
const rv = new RemoteView({ width: 0, height: 0, getContext: () => ({ drawImage() {} }) } as any, "http://h/", "t");
const frames: RemoteFrame[] = [];
rv.onFrame = (f) => frames.push(f);
const size = { w: 640, h: 360, fov: 60, q: 80 };
let unanswered = 0;
const settle = () => settled(rv, () => unanswered);
const at = async (x: number, now: number, input: number | null = null) => {
  rv.tick({ x, y: 0, z: 0, yaw: 0, pitch: 0 }, size, now, input);
  await settle(); // nechať požiadavku dobehnúť / let the request finish
};
await at(0, 1000, 990);
await at(1, 1016);
await at(1, 1032, 1030); // kláves, ktorý kamerou nepohne / a key that does not move the camera
await at(1, 3000);
await at(2, 3016, 3010); // po 2 s sa znova hýbe / moves again after 2 s
await at(2, 3032); // jeden pokojný tik nie je pauza / one quiet tick is not a pause
await at(3, 3048);
assert.deepEqual(frames.map((f) => [f.pose.x, f.inputAt, f.poseSetAt, f.afterPause]),
  [[0, 990, 1000, false], [1, null, 1016, false], [2, 3010, 3016, true], [3, null, 3048, false]]);
assert.deepEqual([frames[0].width, frames[0].height], [640, 360]);
// SK: viac požiadaviek naraz: prekrývajú sa, oneskorená snímka sa zahodí, jej vstup sa započíta novšej
// EN: several requests in flight: overlapping, a late frame is dropped, its input is counted with the newer frame
const answers: ((ok: boolean) => void)[] = [];
g.fetch = () => new Promise((res, rej) => {
  unanswered++;
  answers.push((ok) => { unanswered--; if (ok) res(new Response(new Blob(["jpeg"]))); else rej(new Error("net")); });
});
frames.length = 0;
rv.invalidate();
rv.fixedLimit = 3;
await at(10, 5000, 4990); await at(11, 5016, 5010); await at(12, 5032); await at(13, 5048, 5045);
assert.equal(answers.length, 3); // 4. čaká na voľné miesto / the 4th waits for a free place
answers[1](true); await settle(); // 11 predbehne 10 / 11 overtakes 10
answers[0](true); await settle();
assert.deepEqual(frames.map((f) => [f.pose.x, f.inputAt, f.inFlight]), [[11, 4990, 3]]);
assert.equal(rv.dropped, 1);
// SK: odošle sa najnovšia póza, 13 sa preskočí; jej vstup a čas čakania zostávajú
// EN: the newest pose is sent, 13 is skipped; its input and waiting time stay
await at(14, 5064);
answers[3](true); await settle();
assert.deepEqual([frames[1].pose.x, frames[1].inputAt, frames[1].poseSetAt], [14, 5045, 5048]);
// zastaraná požiadavka zlyhá: nikomu to neprekáža / an outdated request fails: nobody cares
answers[2](false); await settle();
assert.equal(rv.lastError, "");
await at(15, 5080);
// napr. iný server: stará odpoveď sa nesmie vykresliť / e.g. another server: the old answer must not be drawn
rv.invalidate();
answers[4](true); await settle();
assert.equal(frames.length, 2);
await at(16, 5096); answers[5](false); await settle();
assert.equal(rv.lastError, "net");
// polovica okna počítača; telefón: polovica fyzických bodov / half of a computer window; a phone: half of the physical pixels
assert.deepEqual(frameSize(1600, 900, 0.5), { w: 800, h: 450 });
assert.deepEqual(frameSize(400, 800, 0.5, 2.5), { w: 500, h: 1000 });
// limit servera zachová pomer strán / the server limit keeps the aspect ratio
assert.deepEqual(frameSize(400, 800, 1, 3), { w: 540, h: 1080 });
console.log("remote.ts: ok");
import "./route.test.ts"; // súčasť npm test / part of npm test
