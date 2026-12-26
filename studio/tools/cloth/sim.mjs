// node sim.mjs jobs.json : [{out, person, clip, t, settle}] -> out.json/out.bin : body and clothes as they stand
import fs from 'fs'; import path from 'path';
const ROOT = process.env.PEOPLE_ROOT ?? '/home/user/citizens', SRC = ROOT + '/studio/src/';
globalThis.fetch = async u => { let f = path.join(ROOT, 'studio', String(u)); if (process.env.NEW && f.includes('/outfits/')) { const g = path.join(process.env.NEW, path.basename(f)); if (fs.existsSync(g)) f = g; } const b = fs.readFileSync(f); return { ok: true, status: 200, arrayBuffer: async () => b.buffer.slice(b.byteOffset, b.byteOffset + b.length), json: async () => JSON.parse(b.toString()) }; };
const { Person } = await import(SRC + 'person.js'), { Outfit } = await import(SRC + 'outfit.js'), { blank, merged } = await import(SRC + 'appearance.js');
const G = new Proxy({}, { get: () => () => 0 }), L = { G, picture: async f => f };
const p = await Person.load(), q = p.core.pieces.find(x => x.name === 'skin_body'), s = { person: p, L, R: { cloth: [], sheet: () => ({ vao: 0, mesh: 0, b: [0, 0], count: 0 }), hide(h) { this.hidden = h; }, bodyIndex: p.core.index.slice(q.start, q.start + q.count) } };
s.R.sheet = () => ({ vao: 0, b: [0, 0] });
const o = await Outfit.load(s); s.outfit = o;
let last = null;
for (const j of JSON.parse(fs.readFileSync(process.argv[2]))) {
  const key = JSON.stringify(j.person); if (key !== last) { s.a = merged(blank(), j.person); await p.setShape(s.a); p.pose(null, 0); await o.shape(s); last = key; }
  s.clip = j.clip; s.t = j.t; s.cloth = j.cloth; p.pose(s.clip, s.t); const t0 = performance.now(); if (s.cloth !== false) { o.settle(s, j.settle ?? 60); for (const d of o.drapes) d.face(); } const ms = performance.now() - t0;
  const parts = [], bins = []; let at = 0; const put = a => { const r = [at, a.length]; const b = Buffer.from(a.buffer, a.byteOffset, a.byteLength); bins.push(b); at += b.length; return r; };
  const n = p.count, B = new Float32Array(n * 3); for (let i = 0; i < n; i++) { const r = p.bent(i); B[i * 3] = r[0]; B[i * 3 + 1] = r[1]; B[i * 3 + 2] = r[2]; }
  const f = p.core.face_of, idx = [], all = [], Fq = []; for (let i = 0; i < f.length; i++) { const T = [0, 1, 2].map(e => p.core.point[s.R.bodyIndex[i * 3 + e]]); all.push(...T); if (f[i] < 0 || !s.R.hidden[f[i]]) { idx.push(...T); Fq.push(f[i]); } } for (const m of p.core.pieces) if (/skin_face|eye|lid/.test(m.name)) for (let i = m.start; i < m.start + m.count; i++) { idx.push(p.core.point[p.core.index[i]]); }
  parts.push({ name: 'body', P: put(B), T: put(Uint32Array.from(idx)), A: put(Uint32Array.from(all)), F: put(Int32Array.from(Fq)) });
  for (const c of o.list) { let X = c.drape?.at, N = c.drape?.nor; if (!X || s.cloth === false) { const m = p.matrices, P = c.P; X = new Float32Array(P.length); for (let i = 0; i < P.length / 3; i++) for (let k = 0; k < 4; k++) { const w = c.share[i * 4 + k]; if (!w) continue; const q = c.bones[i * 4 + k] * 16; for (let e = 0; e < 3; e++) X[i * 3 + e] += w * (m[q + e] * P[i * 3] + m[q + 4 + e] * P[i * 3 + 1] + m[q + 8 + e] * P[i * 3 + 2] + m[q + 12 + e]); } }
    parts.push({ name: c.d.name, slot: c.slot, P: put(X), rest: put(c.P), T: put(Uint32Array.from(c.index)), S: put(c.d.same), uv: put(c.d.uvs), colour: [...c.look.uTint], colour2: [...c.look.uTint2], colour3: [...c.look.uTint3], pattern: c.look.uPattern, metres: c.d.metres, free: c.drape ? put(c.drape.free) : null, press: c.drape?.press ? put(c.drape.press) : null, aim: c.drape?.aim ? put(c.drape.aim) : null, on: c.drape?.on ? put(c.drape.on) : null }); }
  fs.writeFileSync(j.out + '.bin', Buffer.concat(bins)); fs.writeFileSync(j.out + '.json', JSON.stringify({ parts, joints: [...p.shape.joints], world: p.world.map(m => [...m]), legR: p.legR, hands: p.hands ? [...p.hands] : null, over: p.over, ms })); console.log(j.out, Math.round(ms), 'ms');
}
