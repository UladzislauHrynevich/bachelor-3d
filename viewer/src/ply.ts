// SK: Minimálne čítanie, filtrovanie a zápis binary_little_endian PLY pre súbory 3DGS (rozloženie INRIA).
// Zjednodušenie: zostáva iba prvý element ("vertex"); ďalšie elementy, ascii a big-endian sa odmietnu.
// EN: Minimal binary_little_endian PLY reader/filter/writer for 3DGS files (INRIA layout).
// shortcut: only the first element ("vertex") is kept; extra elements/ascii/big-endian are rejected.

const SIZES: Record<string, number> = {
  char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2,
  int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8,
};

export type Ply = {
  header: string; // text hlavičky po end_header (bez neho) / header text up to (not including) end_header
  count: number;
  stride: number;
  // posun každej vlastnosti v zázname v bajtoch / byte offset of each property within a record
  offsets: Record<string, number>;
  body: Uint8Array; // iba záznamy vertex / vertex records only
};

export function parsePly(buf: ArrayBuffer): Ply {
  const bytes = new Uint8Array(buf);
  const head = new TextDecoder().decode(bytes.subarray(0, Math.min(bytes.length, 64 * 1024)));
  const end = head.indexOf("end_header\n");
  if (!head.startsWith("ply") || end < 0) throw new Error("Not a PLY file");
  const header = head.slice(0, end);
  if (!header.includes("format binary_little_endian")) throw new Error("Only binary_little_endian PLY is supported");

  let count = -1, stride = 0, inVertex = false;
  const offsets: Record<string, number> = {};
  for (const line of header.split("\n")) {
    const p = line.trim().split(/\s+/);
    if (p[0] === "element") {
      if (count >= 0 && inVertex) throw new Error("PLY with more than one element is not supported");
      inVertex = p[1] === "vertex";
      if (inVertex) count = Number(p[2]);
    } else if (p[0] === "property" && inVertex) {
      if (p[1] === "list") throw new Error("list properties are not supported");
      const size = SIZES[p[1]];
      if (!size) throw new Error(`Unknown type ${p[1]}`);
      offsets[p[2]] = stride;
      stride += size;
    }
  }
  for (const k of ["x", "y", "z"]) if (!(k in offsets)) throw new Error(`Missing property ${k}`);
  const start = new TextEncoder().encode(head.slice(0, end + "end_header\n".length)).length;
  if (start + count * stride > bytes.length) throw new Error("File is truncated");
  return { header, count, stride, offsets, body: bytes.subarray(start, start + count * stride) };
}

export type Filter = { min: [number, number, number]; max: [number, number, number]; minOpacity: number };

/** SK: Vráti nový súbor PLY iba so splatmi, ktoré prešli filtrom.
 *  EN: Returns a new PLY file containing only the splats that pass the filter. */
export function filterPly(ply: Ply, f: Filter): { bytes: Uint8Array; kept: number } {
  const dv = new DataView(ply.body.buffer, ply.body.byteOffset, ply.body.byteLength);
  const { x, y, z, opacity } = ply.offsets;
  // SK: nepriehľadnosť je uložená ako logit; porovnanie v logitoch ušetrí sigmoidu pre každý splat
  // EN: opacity is stored as logit; compare in logit space to avoid a sigmoid per splat
  const minLogit = f.minOpacity <= 0 ? -Infinity : f.minOpacity >= 1 ? Infinity : Math.log(f.minOpacity / (1 - f.minOpacity));
  const out = new Uint8Array(ply.body.length);
  let kept = 0;
  for (let i = 0, o = 0; i < ply.count; i++, o += ply.stride) {
    const px = dv.getFloat32(o + x, true), py = dv.getFloat32(o + y, true), pz = dv.getFloat32(o + z, true);
    if (px < f.min[0] || px > f.max[0] || py < f.min[1] || py > f.max[1] || pz < f.min[2] || pz > f.max[2]) continue;
    if (opacity !== undefined && dv.getFloat32(o + opacity, true) < minLogit) continue;
    out.set(ply.body.subarray(o, o + ply.stride), kept * ply.stride);
    kept++;
  }
  const header = ply.header.replace(/element vertex \d+/, `element vertex ${kept}`) + "end_header\n";
  const h = new TextEncoder().encode(header);
  const bytes = new Uint8Array(h.length + kept * ply.stride);
  bytes.set(h);
  bytes.set(out.subarray(0, kept * ply.stride), h.length);
  return { bytes, kept };
}

/** SK: Hranice hlavnej časti scény: na každej osi bez 2 % najkrajnejších splatov z každej strany. Pár vzdialených
 *  splatov by inak odsunulo kameru ďaleko od scény.
 *  EN: Bounds of the main part of the scene: on each axis without the outermost 2 % of splats on each side. A few
 *  far splats would otherwise push the camera far away from the scene. */
export function coreBounds(ply: Ply): ReturnType<typeof bounds> {
  const dv = new DataView(ply.body.buffer, ply.body.byteOffset, ply.body.byteLength);
  const every = Math.ceil(ply.count / 100_000); // vzorka stačí / a sample is enough
  const axes = [ply.offsets.x, ply.offsets.y, ply.offsets.z].map((offset) => {
    const v = new Float32Array(Math.ceil(ply.count / every));
    for (let i = 0; i < v.length; i++) v[i] = dv.getFloat32(i * every * ply.stride + offset, true);
    v.sort();
    const cut = Math.floor(v.length * 0.02);
    return [v[cut], v[v.length - 1 - cut]];
  });
  return { min: axes.map((a) => a[0]) as [number, number, number], max: axes.map((a) => a[1]) as [number, number, number] };
}

/** Hranice stredov splatov pozdĺž osí. / Axis-aligned bounds of splat centers. */
export function bounds(ply: Ply): { min: [number, number, number]; max: [number, number, number] } {
  const dv = new DataView(ply.body.buffer, ply.body.byteOffset, ply.body.byteLength);
  const keys = [ply.offsets.x, ply.offsets.y, ply.offsets.z];
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (let i = 0, o = 0; i < ply.count; i++, o += ply.stride)
    for (let a = 0; a < 3; a++) {
      const v = dv.getFloat32(o + keys[a], true);
      if (v < min[a]) min[a] = v;
      if (v > max[a]) max[a] = v;
    }
  return { min, max };
}
