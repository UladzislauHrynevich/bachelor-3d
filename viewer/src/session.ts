// SK: Spoločná prehliadka: posiela kameru a značku tohto viewera na POST /session v gpu/render_server.py a uchováva
// ostatných. Všetky polohy sú v spoločných súradniciach: svet viewera bez vyrovnania používateľom, pozri
// gpu/session.py.
// EN: Shared viewing: sends this viewer's camera and marker to POST /session of gpu/render_server.py, keeps the others.
// All positions are in the shared frame: viewer world without the user levelling, see gpu/session.py.

import * as THREE from "three";

export type Vec3 = [number, number, number];
export type Quat = [number, number, number, number]; // x, y, z, w
export type MyState = { pos: Vec3; rot: Quat; marker: Vec3 | null };
type RawPerson = { n: number; name: string } & MyState;
export type Person = { n: number; name: string; marker: Vec3 | null; pos: THREE.Vector3; rot: THREE.Quaternion; to: MyState };

const INTERVAL_MS = 100;
// SK: prehliadač dovolí 6 spojení na jeden server HTTP/1.1 a potrebujú ich aj snímky
// EN: the browser allows 6 connections per HTTP/1.1 server and the frames need them too
const MAX_BUSY = 3;
const SMOOTH_MS = 80;
const COLORS = ["#ff6b5e", "#4fc3f7", "#ffd54f", "#81c784", "#ba68c8", "#ff9f43", "#f48fb1", "#b0bec5"];

export const colorOf = (n: number) => COLORS[(n - 1) % COLORS.length];
export const nameOf = (p: { n: number; name: string }) => p.name || `Гость ${p.n}`;

export class SharedSession {
  people = new Map<number, Person>();
  you: number | null = null; // moje číslo, null, kým server neodpovie / my number, null until the server answers
  active = false;
  name = "";
  error = "";
  // pripojenie, odchod, chyba alebo zmena zoznamu ľudí / joined, left, error, or the list of people changed
  onChange: () => void = () => {};
  private url = "";
  private token = "";
  private id = "";
  private seq = 0;
  // SK: najnovšia použitá odpoveď; staršie, ktoré prídu neskôr, sa zahodia
  // EN: newest answer applied; older ones arriving later are dropped
  private shownSeq = 0;
  private busy = 0;
  private timer: ReturnType<typeof setInterval> | undefined;
  private retryAt = 0;

  constructor(private state: () => MyState) {}

  join(base: string, token: string) {
    this.leave();
    this.url = new URL("session", base.endsWith("/") ? base : base + "/").toString();
    this.token = token;
    // SK: nie crypto.randomUUID: na stránkach http mimo localhost chýba
    // EN: not crypto.randomUUID: it is missing on http pages other than localhost
    this.id = [...crypto.getRandomValues(new Uint8Array(16))].map((b) => b.toString(16).padStart(2, "0")).join("");
    this.active = true;
    this.error = "";
    this.retryAt = 0;
    // SK: časovač, nie animačné snímky: tie sa na karte v pozadí zastavia a človek by zmizol aj so značkou
    // EN: a timer, not animation frames: those stop in a background tab and the person would disappear with their marker
    this.timer = setInterval(() => void this.send(), INTERVAL_MS);
    void this.send();
    this.onChange();
  }

  leave() {
    if (!this.active) return;
    this.stop("");
    // SK: sendBeacon funguje aj pri zatváraní stránky; textové telo nepotrebuje CORS preflight
    // EN: sendBeacon also works while the page is closing; a string body needs no CORS preflight
    navigator.sendBeacon?.(this.url, JSON.stringify({ token: this.token, id: this.id, leave: true }));
  }

  private stop(error: string) {
    clearInterval(this.timer);
    this.active = false;
    this.you = null;
    this.people.clear();
    this.error = error;
    this.onChange();
  }

  private async send() {
    if (this.busy >= MAX_BUSY || performance.now() < this.retryAt) return;
    const seq = ++this.seq, id = this.id;
    this.busy++;
    try {
      const body = JSON.stringify({ token: this.token, id, seq, name: this.name, ...this.state() });
      const res = await fetch(this.url, { method: "POST", body, cache: "no-store" });
      const text = await res.text();
      // medzitým odišiel alebo sa pripojil inam / left or joined elsewhere meanwhile
      if (!this.active || id !== this.id) return;
      const fatal: Record<number, string> = { 403: "неверный токен", 404: "сервер без совместного просмотра", 409: "нет свободных мест" };
      if (fatal[res.status]) return this.stop(fatal[res.status]);
      if (!res.ok) throw new Error(`${res.status} ${text.slice(0, 60)}`);
      if (seq <= this.shownSeq) return;
      this.shownSeq = seq;
      this.receive(JSON.parse(text));
    } catch (e) {
      if (!this.active || id !== this.id) return;
      this.retryAt = performance.now() + 1000;
      if (this.error !== (e as Error).message) { this.error = (e as Error).message; this.onChange(); }
    } finally {
      this.busy--;
    }
  }

  receive(answer: { you: number; people: RawPerson[] }) {
    let changed = this.you !== answer.you || !!this.error;
    this.you = answer.you;
    this.error = "";
    const here = new Set(answer.people.map((p) => p.n));
    for (const n of this.people.keys()) if (!here.has(n)) { this.people.delete(n); changed = true; }
    for (const { n, name, marker, ...to } of answer.people) {
      const old = this.people.get(n);
      if (old) {
        changed ||= old.name !== name || !old.marker !== !marker;
        Object.assign(old, { name, marker, to: { ...to, marker } });
      } else {
        this.people.set(n, { n, name, marker, to: { ...to, marker }, pos: new THREE.Vector3(...to.pos), rot: new THREE.Quaternion(...to.rot) });
        changed = true;
      }
    }
    if (changed) this.onChange();
  }

  /** SK: Posúva zobrazené kamery k naposledy prijatým: desať aktualizácií za sekundu vyzerá plynulo.
   *  EN: Moves the shown cameras towards the last received ones: ten updates per second look continuous. */
  smooth(dtMs: number) {
    const k = 1 - Math.exp(-dtMs / SMOOTH_MS);
    for (const p of this.people.values()) {
      p.pos.lerp(new THREE.Vector3(...p.to.pos), k);
      p.rot.slerp(new THREE.Quaternion(...p.to.rot).normalize(), k);
    }
  }
}
