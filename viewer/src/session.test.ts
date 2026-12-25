// SK: Samokontrola session.ts a overlay.ts: pripojenie, oneskorené odpovede, chyby, premietanie značiek.
// EN: Self-check for session.ts and overlay.ts: joining, late answers, errors, projection of marks.
import assert from "node:assert/strict";
import { settled } from "./settled.ts";
import * as THREE from "three";
import { SharedSession, nameOf } from "./session.ts";
import { containRect, toCamera, toPixel, segment, edge } from "./overlay.ts";

const g = globalThis as any;
let unanswered = 0;
const settle = () => settled(s, () => unanswered);
const near = (a: number, b: number, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} ≠ ${b}`);

// --- relácia proti falošnému serveru / session against a fake server ---
const sent: any[] = [];
const answers: ((status: number, body?: unknown) => void)[] = [];
g.fetch = (url: string, init: any) => { sent.push({ url, ...JSON.parse(init.body) }); unanswered++; return new Promise((res) => answers.push((status, body) => { unanswered--; res(new Response(JSON.stringify(body), { status })); })); };
const s = new SharedSession(() => ({ pos: [1, 2, 3], rot: [0, 0, 0, 1], marker: null }));
let changes = 0;
s.onChange = () => changes++;
const person = (x: number, marker: number[] | null = null) => ({ n: 2, name: "", pos: [x, 0, 0], rot: [0, 0, 0, 1], marker });
s.join("https://h.example", "tok");
clearInterval((s as any).timer); // požiadavky nižšie sa posielajú ručne / requests below are sent by hand
const send = () => (s as any).send();
void send();
assert.deepEqual([sent[0].url, sent[0].token, sent[0].pos, sent[0].id.length, sent[0].seq < sent[1].seq], ["https://h.example/session", "tok", [1, 2, 3], 32, true]);
answers[1](200, { you: 1, people: [person(10)] }); await settle();
// staršia odpoveď príde neskôr / the older answer arrives later
answers[0](200, { you: 1, people: [person(5)] }); await settle();
const p = s.people.get(2)!;
assert.deepEqual([s.you, p.pos.x, p.to.pos[0], nameOf(p)], [1, 10, 10, "Guest 2"]);
void send(); answers[2](200, { you: 1, people: [person(20, [0, 0, 0])] }); await settle();
s.smooth(80); // jedna časová konštanta: 63 % cesty / one time constant: 63 % of the way
near(p.pos.x, 10 + 10 * (1 - Math.exp(-1)));
assert.deepEqual(p.marker, [0, 0, 0]);
changes = 0;
void send(); answers[3](200, { you: 1, people: [person(21, [0, 0, 1])] }); await settle();
assert.equal(changes, 0); // samotný pohyb zoznam znova nevytvorí / movement alone does not rebuild the list
void send(); answers[4](200, { you: 1, people: [] }); await settle();
assert.deepEqual([s.people.size, changes], [0, 1]);
void send(); answers[5](502); await settle();
assert.ok(s.active && s.error.startsWith("502")); // spadnutý tunel: skúša ďalej / a dropped tunnel: keeps trying
(s as any).retryAt = 0;
void send(); answers[6](403); await settle();
assert.deepEqual([s.active, s.error], [false, "wrong token"]); // nesprávny token nie / a wrong token does not

// --- SK: premietanie: rovnaký pixel ako three.js, orezanie, okraj obrazu ---
// --- EN: projection: the same pixel as three.js, clipping, edge of the picture ---
const cam = new THREE.PerspectiveCamera(60, 1.5, 0.01, 100);
cam.position.set(1, 2, 3);
cam.rotation.set(-0.3, 0.7, 0, "YXZ");
cam.updateMatrixWorld();
const r = { x: 10, y: 20, w: 600, h: 400 };
const world = new THREE.Vector3(0.3, 0.2, -0.4).applyQuaternion(cam.quaternion).multiplyScalar(4).add(cam.position);
const ndc = world.clone().project(cam), px = toPixel(toCamera(world, cam), cam, r);
near(px.x, r.x + (ndc.x + 1) / 2 * r.w); near(px.y, r.y + (1 - ndc.y) / 2 * r.h);
const front = new THREE.Vector3(0, 0, -1), back = new THREE.Vector3(0, 1, 1);
assert.equal(segment(back, back, 0.1, cam, r), null);
const cut = segment(front, back, 0.1, cam, r)!;
// ide hore, nezrkadlí sa dole / goes up, not mirrored below
near(cut[0].y, r.y + r.h / 2); assert.ok(Number.isFinite(cut[1].y) && cut[1].y < cut[0].y);
// vzadu vpravo: otočiť sa doprava / behind on the right: turn right
const right = edge(new THREE.Vector3(1, 0, 5), r, 24);
near(right.x, r.x + r.w - 24); near(right.angle, 0);
near(edge(new THREE.Vector3(0, 1, 5), r, 24).y, r.y + 24); // nad obrazom / above
assert.deepEqual(containRect(800, 400, 1), { x: 200, y: 0, w: 400, h: 400 });
console.log("session.ts, overlay.ts: ok");
