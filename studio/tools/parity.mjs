// What the page works out for people, as numbers, for parity.py: node parity.mjs out_file poses.json. The page's own modules run here without a browser.
import fs from 'fs'; import path from 'path'; import { fileURLToPath } from 'url';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..'), SRC = ROOT + '/studio/src/';
globalThis.fetch = async u => { const b = fs.readFileSync(path.join(ROOT, 'studio', String(u))); return { ok: true, status: 200, arrayBuffer: async () => b.buffer.slice(b.byteOffset, b.byteOffset + b.length), json: async () => JSON.parse(b.toString()) }; };
const { Person } = await import(SRC + 'person.js'), { Outfit } = await import(SRC + 'outfit.js'), { blank, merged } = await import(SRC + 'appearance.js');
const G = new Proxy({}, { get: () => () => 0 }), L = { G, picture: async f => f }, p = await Person.load(), q = p.core.pieces.find(x => x.name === 'skin_body');
const s = { person: p, L, R: { cloth: [], sheet: () => ({ vao: 0, b: [0, 0] }), hide() {}, veil() {}, bodyIndex: p.core.index.slice(q.start, q.start + q.count) } }, o = await Outfit.load(s); s.outfit = o;
const cast = JSON.parse(fs.readFileSync(ROOT + '/people/library/cast.json')).cast, jobs = JSON.parse(fs.readFileSync(process.argv[3])), bins = [], book = []; let at = 0; const put = a => { const r = at, b = Buffer.from(a.buffer, a.byteOffset, a.byteLength); bins.push(Buffer.from(b)); at += b.length; return r; };
for (const j of jobs) {
  s.a = merged(blank(), cast[j.who].appearance); await p.setShape(s.a); p.pose(null, 0); await o.shape(s);
  const parts = [{ name: 'body', at: put(p.now.slice(0, p.count * 3)), count: p.count }, { name: 'hairs', at: put(p.now.slice(p.count * 3, p.all * 3)), count: p.hairs }, ...o.list.map(c => ({ name: c.d.name, slot: c.slot, at: put(c.P), count: c.P.length / 3 }))], poses = [];
  for (const [clip, seconds] of j.poses) { p.pose(clip, seconds); const w = new Float32Array(53 * 12); p.world.forEach((m, i) => w.set([m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10], m[12], m[13], m[14]], i * 12)); poses.push(put(w)); }
  book.push({ who: j.who, parts, poses });
}
fs.writeFileSync(process.argv[2] + '.bin', Buffer.concat(bins)); fs.writeFileSync(process.argv[2] + '.json', JSON.stringify(book));
