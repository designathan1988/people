// One person's geometry: body shape, face, expression and movement. The shape is worked out here; the drawing cards only bend it by the bones.
import { readPack } from './pack.js'; import { M, slerp, clamp } from './math.js';
const LIB = '../people/library/', kept = new Map(), get = url => { if (!kept.has(url)) kept.set(url, readPack(url)); return kept.get(url); };

export class Person {
  static async load() {
    const p = new Person(); [p.core, p.faces, p.man, p.woman] = await Promise.all([get(LIB + 'core.people'), get('../people/faces/faces.people'), get(LIB + 'motion_man.people'), get(LIB + 'motion_woman.people')]); p.acting = await get(LIB + 'acting.people');
    const c = p.core; p.count = c.bones.length / 4; p.scan = p.count - c.body_points; p.hairs = c.hair_seed.length; p.all = p.count + p.hairs;
    p.base = new Float32Array(p.all * 3); p.now = new Float32Array(p.all * 3); p.normal = new Float32Array(p.all * 3); p.restNormal = new Float32Array(p.all * 3); p.matrices = new Float32Array(53 * 16); p.world = Array.from({ length: 53 }, () => M.id());
    p.expressionIndex = Object.fromEntries(c.expressions.map((n, i) => [n, i])); p.active = ''; return p;
  }
  // shape: weight, muscle, age in -1..1, african/asian/caucasian in 0..1; face: base name and traits in -1..1
  async setShape(a) {
    this.look = a; const s = this.shape = await get(`${LIB}shapes/shape_${String(a.body).padStart(2, '0')}.people`), c = this.core, n = this.count * 3, out = this.base, at = Object.fromEntries(s.move_names.map((k, i) => [k, i]));
    out.set(s.points); const w = {}, two = (v, lo, hi) => { if (v < 0) w[lo] = -v; else if (v > 0) w[hi] = v; }; two(a.shape.weight, 'thin', 'heavy'); two(a.shape.muscle, 'soft', 'strong'); two(a.shape.age, 'younger', 'older');
    const r = a.shape.origin, sum = Math.max(1, r.african + r.asian + r.caucasian); for (const k of ['african', 'asian', 'caucasian']) w[k] = r[k] / sum; this.origin = { asian: w.asian };
    for (const k in w) { const i = at[k]; if (i === undefined || !w[k]) continue; const q = w[k] * s.moves_step, m = s.moves, o = i * n; for (let j = 0; j < n; j++) out[j] += m[o + j] * q; }
    const F = this.faces, b = c.body_points * 3, m = this.scan * 3, k = this.scale = c.scan_scale * s.head_scale, give = c.give, add = (src, o, q) => { for (let j = 0; j < m; j++) out[b + j] += src[o + j] * q * (1 - give[c.body_points + (j / 3 | 0)]); };
    const fi = F.face_names.indexOf(a.face.base); if (fi >= 0) add(F.faces, fi * m, F.face_step * k); F.trait_names.forEach((t, i) => { const v = a.face.traits[t]; if (v) add(F.traits, i * m, F.trait_step * k * v); });
    this.asymmetry(a.seed ?? 1); this.straighten(); this.joints = s.joints; this.measureLegs(); this.restHair(out); this.normals(out, this.restNormal, c.skin_triangles); this.pieceNormals(out, this.restNormal); this.active = null; this.lids = null; this.express({}); this.openEyes(); this.express({}); return this;
  }
  // The legs as nine balls from hip to ankle: what a skirt has to stay outside of. Radii from this body, places from the pose.
  measureLegs() {
    const c = this.core, J = this.joints, id = n => c.bone_names.indexOf(n), L = this.legBones = ['l', 'r'].flatMap(s => ['thigh_', 'calf_', 'foot_'].map(b => id(b + s))), bins = Array.from({ length: 9 }, () => []), B = this.base;
    for (let i = 0; i < c.body_points; i++) { let b = 0; for (let e = 1; e < 4; e++) if (c.shares[i * 4 + e] > c.shares[i * 4 + b]) b = e; b = c.bones[i * 4 + b]; const at = L.indexOf(b); if (at < 0 || at % 3 === 2) continue; const a = L[at] * 3, z = L[at + 1] * 3, d = [0, 1, 2].map(e => J[z + e] - J[a + e]), q = [0, 1, 2].map(e => B[i * 3 + e] - J[a + e]), t = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) / (d[0] ** 2 + d[1] ** 2 + d[2] ** 2); if (t < -.05 || t > 1.05) continue; bins[Math.min(8, Math.round(clamp(t) * 4) + (at % 3) * 4)].push(Math.hypot(...q.map((x, e) => x - t * d[e]))); }
    this.legR = bins.map((b, i) => { b.sort((x, y) => x - y); return b.length ? b[Math.floor(b.length * (i > 2 && i < 7 ? .98 : .86))] : .05; }); this.legR[0] = Math.min(this.legR[0], this.legR[1] * 1.04); const h = J[L[0] * 3 + 1], S = h / .84; this.fall = [h + .015 * S, h - .10 * S, J[27 * 3 + 2]];
  }
  legs() { return this.legBones.flatMap(b => [...this.world[b].slice(12, 15)]); }
  // No face is the same on both sides: a slow drift of a millimetre at most.
  asymmetry(seed) { this.habit = Array.from({ length: 8 }, (_, i) => { const x = Math.sin(seed * 12.9898 + i * 78.233) * 43758.5453; return (x - Math.floor(x)) * 2 - 1; }); const o = this.core.own, b = this.core.body_points, g = this.core.give; for (let i = b; i < this.count; i++) { const x = o[i * 3], y = o[i * 3 + 1], k = (1 - g[i]) * .0013 * Math.min(1, Math.abs(x) / 3), s = Math.sin(y * .31 + seed * 1.7) * Math.sign(x) * k, e = Math.exp(-(((Math.abs(x) - 3.1) / 2.6) ** 2 + ((y - 3.6) / 2.4) ** 2)); this.base[i * 3 + 1] += s * (1 - e); this.base[i * 3] += Math.cos(y * .27 + seed * 2.3) * k * .8 * (1 - e); } }
  // where an eye looks: the middle of the iris' rim, the way it faces, its radius
  iris(p, e) { const l = this.core.eye_ring[e], n = l.length, c = [0, 0, 0], w = [0, 0, 0]; let r = 0; for (const i of l) for (let k = 0; k < 3; k++) c[k] += p[i * 3 + k] / n; for (let j = 0; j < n; j++) { const a = l[j] * 3, b = l[(j + 1) % n] * 3, u = [0, 1, 2].map(k => p[a + k] - c[k]), v = [0, 1, 2].map(k => p[b + k] - c[k]); w[0] += u[1] * v[2] - u[2] * v[1]; w[1] += u[2] * v[0] - u[0] * v[2]; w[2] += u[0] * v[1] - u[1] * v[0]; r += Math.hypot(...u) / n; } const q = 1 / Math.hypot(...w); return { c, n: w.map(x => x * q), r }; }
  // the line from the back of a ball through its pupil; on the neutral head it is known to look straight ahead
  axis(p, e) { const [f, b] = this.core.eye_pole[e], d = [0, 1, 2].map(k => f.reduce((t, i) => t + p[i * 3 + k], 0) / f.length - b.reduce((t, i) => t + p[i * 3 + k], 0) / b.length), l = Math.hypot(...d); return d.map(x => x / l); }
  // Both eyes on one point of the world: how far each has to turn, in degrees, and as moves of the face.
  aimAt(target, limit = 26) {
    const c = this.core, m = this.world[11], J = this.joints, out = [], w = {}; for (const e of [0, 1]) { const l = c.eye_belt[e], q = [0, 1, 2].map(k => l.reduce((t, i) => t + this.base[i * 3 + k], 0) / l.length - J[33 + k]), at = [0, 1, 2].map(k => m[k] * q[0] + m[4 + k] * q[1] + m[8 + k] * q[2] + m[12 + k]), d = target.map((v, k) => v - at[k]), r = [0, 1, 2].map(k => m[k * 4] * d[0] + m[k * 4 + 1] * d[1] + m[k * 4 + 2] * d[2]); out.push([Math.atan2(r[0], r[2]) * 57.2958, Math.atan2(r[1], Math.hypot(r[0], r[2])) * 57.2958]); }
    const mid = [0, 1].map(k => (out[0][k] + out[1][k]) / 2), yaw = clamp(mid[0], -limit, limit), pitch = clamp(mid[1], -20, 12), S = ['Left', 'Right']; for (const e of [0, 1]) { const y = yaw + out[e][0] - mid[0], x = e ? -y : y; w['eyeLook' + (x > 0 ? 'Out' : 'In') + S[e]] = Math.abs(x) / 30; w['eyeLook' + (pitch > 0 ? 'Up' : 'Down') + S[e]] = Math.abs(pitch) / (pitch > 0 ? 14.1 : 31.5); } return { w, yaw: mid[0], pitch: mid[1] };
  }
  // Both eyes of every face look straight ahead: each ball is turned about its own middle until its line lies as on the neutral head.
  straighten() { const p = this.base, c = this.core; for (const e of [0, 1]) { const n = this.axis(p, e), o = this.axis(c.own, e), m = [0, 0, 0], l = c.eye_belt[e], [x, y, z] = [n[1] * o[2] - n[2] * o[1], n[2] * o[0] - n[0] * o[2], n[0] * o[1] - n[1] * o[0]], w = n[0] * o[0] + n[1] * o[1] + n[2] * o[2], k = 1 / (1 + w), T = [w + x * x * k, x * y * k - z, x * z * k + y, x * y * k + z, w + y * y * k, y * z * k - x, x * z * k - y, y * z * k + x, w + z * z * k]; for (const i of l) for (let a = 0; a < 3; a++) m[a] += p[i * 3 + a] / l.length; for (let i = c.eye_points[e][0]; i < c.eye_points[e][1]; i++) { const u = p[i * 3] - m[0], v = p[i * 3 + 1] - m[1], w_ = p[i * 3 + 2] - m[2]; for (let a = 0; a < 3; a++) p[i * 3 + a] = m[a] + T[a * 3] * u + T[a * 3 + 1] * v + T[a * 3 + 2] * w_; } } }
  // Every face's eyes are as far open as people's are: the upper lid lies one to two millimetres over the iris, the lower one at its rim (opening 10 to 11 mm for women, 9 to 10 for men, less with age). What a face
  // has of its own keeps a tenth. Kept as how far the lids are closed (below nothing: opened) and tightened at rest.
  openEyes() {
    const s = this.shape, c = this.core, a = this.look, k = s.head_scale, step = c.expression_step * k, child = s.age === 'child', old = Math.max(0, a.shape.age), asian = this.origin.asian, lids = [], rise = (name, l) => { const i = this.expressionIndex[name], w = new Set(l); let t = 0; for (let j = c.expression_at[i]; j < c.expression_at[i + 1]; j++) if (w.has(c.expression_point[j] + c.body_points)) t += c.expression_move[j * 3 + 1]; return t * step / l.length; }, mean = l => l.reduce((t, i) => t + this.now[i * 3 + 1], 0) / l.length;
    for (const e of [0, 1]) { const S = e ? 'Right' : 'Left', { c: m, r: seen } = this.iris(this.now, e), r = Math.max(seen, .0058), U = c.lid_up[e], L = c.lid_low[e], over = (child ? .9 : s.sex === 'f' ? 1.4 : 1.5) + .8 * old + .6 * asian + .15 * this.habit[0] * (e ? -1 : 1), under = (child ? 0 : s.sex === 'f' ? .3 : .5) + .3 * old + .3 * asian, up = (m[1] + r - over * .001 * k - mean(U)) * .9, low = (m[1] - r + under * .001 * k - mean(L)) * .9, A = rise('eyeBlink' + S, U), B = rise('eyeSquint' + S, U), C = rise('eyeBlink' + S, L), D = rise('eyeSquint' + S, L), q = 1 / (A * D - B * C); this.irisWide = clamp(.0061 / seen, 1, 1.25); /* an iris is 11 to 12.5 mm wide in everybody */ lids.push([clamp((up * D - B * low) * q, -.55, .25), clamp((A * low - C * up) * q, -.45, .25)]); }
    this.lids = lids; this.active = null;
  }
  restHair(p) { const c = this.core, h = this.hairs, o = this.count, k = this.scale; for (let i = 0; i < h; i++) for (let e = 0; e < 3; e++) { let s = c.hair_offset[i * 3 + e] * k; for (let j = 0; j < 4; j++) s += c.hair_share[i * 4 + j] * p[c.hair_point[i * 4 + j] * 3 + e]; p[(o + i) * 3 + e] = s; } }
  normals(p, out, t) { out.fill(0); for (let i = 0; i < t.length; i += 3) this.face(p, out, t[i], t[i + 1], t[i + 2]); this.unit(out); }
  face(p, out, a, b, c) { a *= 3; b *= 3; c *= 3; const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2], vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2], x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx; out[a] += x; out[a + 1] += y; out[a + 2] += z; out[b] += x; out[b + 1] += y; out[b + 2] += z; out[c] += x; out[c + 1] += y; out[c + 2] += z; }
  face3(p, out, a, b, c, same) { const A = a * 3, B = b * 3, C = c * 3, ux = p[B] - p[A], uy = p[B + 1] - p[A + 1], uz = p[B + 2] - p[A + 2], vx = p[C] - p[A], vy = p[C + 1] - p[A + 1], vz = p[C + 2] - p[A + 2], x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx; for (const q of [a, b, c]) { const o = same[q] * 3; out[o] += x; out[o + 1] += y; out[o + 2] += z; } }
  unit(o) { for (let i = 0; i < o.length; i += 3) { const l = 1 / (Math.hypot(o[i], o[i + 1], o[i + 2]) || 1); o[i] *= l; o[i + 1] *= l; o[i + 2] *= l; } }
  // inner pieces (mouth, teeth, eyes) and the hairs, which borrow the skin's
  pieceNormals(p, out) {
    const c = this.core, t = this.innerTriangles ??= (() => { const l = []; for (const q of c.pieces) if (!['skin_face', 'skin_body', 'brow', 'lash'].includes(q.name)) for (let i = q.start; i < q.start + q.count; i++) l.push(c.point[c.index[i]]); return new Uint32Array(l); })(), points = this.innerPoints ??= [...new Set(t)].filter(i => !c.scan_skin[i - c.body_points]);
    const inner = this.innerSet ??= (() => { const s = new Uint8Array(this.all); for (const i of points) s[i] = 1; return s; })(); for (const i of points) out[i * 3] = out[i * 3 + 1] = out[i * 3 + 2] = 0; const tmp = this.tmp ??= new Float32Array(this.all * 3); tmp.fill(0);
    for (let i = 0; i < t.length; i += 3) this.face(p, tmp, t[i], t[i + 1], t[i + 2]); for (const i of points) { const l = 1 / (Math.hypot(tmp[i * 3], tmp[i * 3 + 1], tmp[i * 3 + 2]) || 1); for (let e = 0; e < 3; e++) out[i * 3 + e] = tmp[i * 3 + e] * l; }
    for (let i = 0; i < this.hairs; i++) { const a = c.hair_point[i * 4] * 3, b = (this.count + i) * 3; out[b] = out[a]; out[b + 1] = out[a + 1]; out[b + 2] = out[a + 2]; }
  }
  // weights by name; true when the points changed
  // at rest the upper lids lie a little over the iris; a blink closes what is left
  // Forces on the lids add up in a recording of somebody else; here they stop where a living eye would: only a blink closes it.
  relaxed(w) {
    const o = { ...w }, b = o.blink ?? 0, v = k => w[k] ?? 0; delete o.blink; let shut = 0;
    for (const s of ['Left', 'Right']) {
      const wide = v('eyeWide' + s), rest = this.lids?.[s === 'Left' ? 0 : 1] ?? [0, 0], k = rest[0] > 0 ? rest[0] * (1 - Math.min(1, Math.max(wide, v('surprise')))) : rest[0], press = .60 * Math.max(v('eyeSquint' + s), 0) + .34 * Math.max(v('cheekSquint' + s), 0) + .45 * Math.max(-wide, 0) + .18 * Math.max(v('browDown' + s), 0), much = press > .42 ? (.42 + .16 * (1 - Math.exp(-(press - .42) / .5))) / press : 1;
      if (wide > 0) o['eyeWide' + s] = .85 * (1 - Math.exp(-wide / .85)); else if (wide < 0) o['eyeWide' + s] = wide * much; if (v('eyeSquint' + s) > 0) o['eyeSquint' + s] = v('eyeSquint' + s) * much; if (v('cheekSquint' + s) > 0) o['cheekSquint' + s] = v('cheekSquint' + s) * Math.sqrt(much);
      const q = Math.min(1, Math.max(0, b + v('eyeBlink' + s))); o['eyeBlink' + s] = k + (1 - k) * q; shut += q / 2; o['eyeSquint' + s] = (o['eyeSquint' + s] ?? 0) + rest[1];
    }
    // nobody is even: one lid hangs a little lower, one brow stands higher, one corner of the mouth is firmer; always the same for the same person
    const h = this.habit, one = (n, x) => { if (Math.abs(x) > .001) o[n] = (o[n] ?? 0) + x; }; one('browOuterUpLeft', Math.max(0, h[2]) * .07); one('browOuterUpRight', Math.max(0, -h[2]) * .07); one('browDownLeft', .05 + Math.max(0, -h[2]) * .04); one('browDownRight', .05 + Math.max(0, h[2]) * .04); one('mouthSmileLeft', .11 + Math.max(0, h[3]) * .05); one('mouthSmileRight', .11 + Math.max(0, -h[3]) * .05); one('cheekSquintLeft', .12); one('cheekSquintRight', .12); one('mouthDimpleLeft', .06); one('mouthDimpleRight', .06); one('mouthPressLeft', Math.max(0, h[4]) * .12); one('mouthPressRight', Math.max(0, -h[4]) * .12); one(h[5] > 0 ? 'mouthLeft' : 'mouthRight', Math.abs(h[5]) * .06);
    for (const s of ['Left', 'Right']) o['eyeLookUp' + s] = (o['eyeLookUp' + s] ?? 0) + (this.aimed ? 0 : .25 * (1 - Math.min(1, v('eyeLookDown' + s) * 2))); // the head nods a little, the eyes look ahead
    const glad = Math.min(1, Math.max(0, (v('mouthSmileLeft') + v('mouthSmileRight')) * .9 + v('joy'))); for (const s of ['Left', 'Right']) if (v('browDown' + s) > 0) o['browDown' + s] = v('browDown' + s) * (1 - .75 * glad); // who smiles does not frown
    this.folds = Person.folding(o); return o;
  }
  // What the actor's face does at this moment: the 52 moves and the folds of the skin. The face of a whole performance runs with its body; a face alone runs by itself, `own` seconds apart from the next person's.
  acted(clip, seconds, own = 0) {
    const A = this.acting, k = this.actWeights ??= new Float32Array(A.names.length), c = A.clips[clip], t = A.tracks.find(t => t.name === (c ? c[this.shape.sex === 'f' ? 'woman' : 'man'] : clip)); if (!t) return null;
    const K = A.basis.length / k.length, n = t.frames, f = (((seconds + (c && !c.own ? 0 : own)) * A.rate) % n + n) % n, a = t.start + Math.floor(f), b = t.start + (Math.floor(f) + 1) % n, q = f - Math.floor(f); k.fill(0);
    for (let m = 0; m < K; m++) { const c = (A.curves[a * K + m] * (1 - q) + A.curves[b * K + m] * q) * A.curve_step * A.basis_step; for (let i = 0; i < k.length; i++) k[i] += c * A.basis[m * k.length + i]; }
    return { weights: k, names: A.names, folds: Array.from({ length: 5 }, (_, i) => (A.folds[a * 5 + i] * (1 - q) + A.folds[b * 5 + i] * q) / 255 * 1.2) };
  }
  // how deep the skin folds: the smile, the corner of the eye, the forehead, between the brows; and the bridge of the nose. The same in person_view.gd
  static folding(w) {
    const v = k => w[k] ?? 0, two = k => (v(k + 'Left') + v(k + 'Right')) / 2, c = (x, m = 1.15) => Math.min(m, Math.max(0, x)), smile = c(two('mouthSmile') * 1.1 + two('mouthUpperUp') * .5 + two('cheekSquint') * .35 + two('mouthStretch') * .3 + v('joy') * .9 - .12), sneer = c(two('noseSneer') * 1.1 + v('anger') * .4);
    return [smile, c(two('cheekSquint') * .7 + smile * .45 - .12), c(v('browInnerUp') * .55 + two('browOuterUp') * .65 + v('surprise') * .8 + v('brow_raise') * .8 + v('sadness') * .3 - .08), c(two('browDown') * .85 + v('anger') * .9 + v('sadness') * .3 - .08), Math.max(sneer, smile * .15)];
  }
  // `act` comes from acted(): it lies under what is asked for, and gives way to a feeling that is asked for
  express(w, act = null) {
    const asked = act ? Math.min(1, Math.max(0, ...['joy', 'sadness', 'anger', 'surprise'].map(n => w[n] ?? 0), ...Object.keys(w).filter(n => !/^(look|blink|eyeBlink|eyeLook|joy|sad|ang|sur)/.test(n)).map(n => Math.abs(w[n]) * 1.5))) : 0;
    w = this.relaxed(w); if (act) { const k = 1 - asked; act.names.forEach((n, i) => { const v = act.weights[i] * k; if (Math.abs(v) > .002) w[n] = Math.round(((w[n] ?? 0) + v) * 1000) / 1000; }); this.folds = this.folds.map((f, i) => Math.min(1.15, f + act.folds[i] * k)); }
    const key = JSON.stringify(w); if (key === this.active) return false; this.active = key; const c = this.core, p = this.now, k = c.expression_step * this.shape.head_scale, off = c.body_points; p.set(this.base);
    for (const n in w) { const i = this.expressionIndex[n], v = w[n] * k; if (i === undefined || !v) continue; for (let j = c.expression_at[i]; j < c.expression_at[i + 1]; j++) { const q = (c.expression_point[j] + off) * 3; p[q] += c.expression_move[j * 3] * v; p[q + 1] += c.expression_move[j * 3 + 1] * v; p[q + 2] += c.expression_move[j * 3 + 2] * v; } }
    this.restHair(p); if (key === '{}') this.normal.set(this.restNormal); else { const t = this.faceTriangles ??= c.skin_triangles.filter((_, i, a) => { const j = i - i % 3; return a[j] >= off && a[j + 1] >= off && a[j + 2] >= off; }), s = this.touched ??= new Set(t), full = this.fullNormal ??= new Float32Array(this.all * 3); this.normals(p, full, c.skin_triangles); this.normal.set(full); this.pieceNormals(p, this.normal); void s; } return true;
  }
  clip(name) { const m = this.shape.sex === 'f' ? this.woman : this.man; return { m, c: m.clips.find(c => c.name === name) }; }
  sample(name, seconds) {
    const { m, c } = this.clip(name); let t = c.loops ? ((seconds % c.seconds) + c.seconds) % c.seconds : clamp(seconds, 0, c.seconds), lo = c.start, hi = c.start + c.frames - 1; while (hi - lo > 1) { const q = lo + hi >> 1; if (m.time[q] <= t) lo = q; else hi = q; }
    if (c.frames < 2) hi = lo; const k = hi > lo ? clamp((t - m.time[lo]) / (m.time[hi] - m.time[lo] || 1)) : 0, q = [], r = m.rotation; for (let b = 0; b < 53; b++) { const i = (lo * 53 + b) * 4, j = (hi * 53 + b) * 4; q.push(slerp([r[i] / 32767, r[i + 1] / 32767, r[i + 2] / 32767, r[i + 3] / 32767], [r[j] / 32767, r[j + 1] / 32767, r[j + 2] / 32767, r[j + 3] / 32767], k)); }
    return { q, hip: [0, 1, 2].map(e => m.pelvis[lo * 3 + e] * (1 - k) + m.pelvis[hi * 3 + e] * k - m.pelvis_rest[e]), rest: m.pelvis_rest[1] };
  }
  // clip null is the rest pose
  pose(clip, seconds, next, nextSeconds, blend = 0) {
    const J = this.joints, P = this.core.parents, a = clip ? this.sample(clip, seconds) : null; if (a && next && blend > 0) { const b = this.sample(next, nextSeconds); a.q = a.q.map((q, i) => slerp(q, b.q[i], blend)); a.hip = a.hip.map((x, i) => x + (b.hip[i] - x) * blend); }
    if (a && this.habit) { const h = this.habit, tip = (i, z, y) => { const c = Math.cos(z / 2), s = Math.sin(z / 2), e = Math.cos(y / 2), f = Math.sin(y / 2), [X, Y, Z, W] = a.q[i], x = s * f * -1, y_ = c * f, z_ = s * e, w = c * e; a.q[i] = [W * x + X * w + Y * z_ - Z * y_, W * y_ - X * z_ + Y * w + Z * x, W * z_ + X * y_ - Y * x + Z * w, W * w - X * x - Y * y_ - Z * z_]; }; tip(26, h[6] * .022, h[7] * .015); tip(11, h[6] * .030, h[7] * .022); } if (a && this.nod) for (const [i, part] of [[26, .4], [11, .6]]) { const y = this.nod[0] * part / 2, x = -this.nod[1] * part / 2, A = Math.cos(y) * Math.sin(x), B = Math.sin(y) * Math.cos(x), C = -Math.sin(y) * Math.sin(x), D = Math.cos(y) * Math.cos(x), [X, Y, Z, W] = a.q[i]; a.q[i] = [D * X + A * W + B * Z - C * Y, D * Y - A * Z + B * W + C * X, D * Z + A * Y - B * X + C * W, D * W - A * X - B * Y - C * Z]; } // everybody holds the head a little their own way
    const done = new Uint8Array(53), hips = this.core.bones && 27, go = i => { if (done[i]) return; done[i] = 1; const p = P[i], t = [0, 1, 2].map(e => J[i * 3 + e] - (p >= 0 ? J[p * 3 + e] : 0)); if (i === hips && a) { const k = J[i * 3 + 1] / a.rest; for (let e = 0; e < 3; e++) t[e] += a.hip[e] * k; } const l = M.rigid(a ? a.q[i] : [0, 0, 0, 1], t); if (p >= 0) { go(p); M.mul(this.world[p], l, this.world[i]); } else this.world[i].set(l); };
    for (let i = 0; i < 53; i++) go(i); for (let i = 0; i < 53; i++) { const w = this.world[i], o = i * 16, x = J[i * 3], y = J[i * 3 + 1], z = J[i * 3 + 2]; for (let e = 0; e < 12; e++) this.matrices[o + e] = w[e]; for (let e = 0; e < 3; e++) this.matrices[o + 12 + e] = w[12 + e] - w[e] * x - w[4 + e] * y - w[8 + e] * z; this.matrices[o + 15] = 1; }
  }
  bone(name) { return this.core.boneIndex?.[name] ?? (this.core.boneIndex = Object.fromEntries(BONES.map((n, i) => [n, i])))[name]; }
  // a finished point in the world, bent by its bones
  bent(i, p = this.now) { const c = this.core, src = i < this.count ? i : c.hair_point[(i - this.count) * 4], r = [0, 0, 0]; for (let k = 0; k < 4; k++) { const w = c.shares[src * 4 + k] / 65535; if (!w) continue; const o = c.bones[src * 4 + k] * 16, m = this.matrices; for (let e = 0; e < 3; e++) r[e] += w * (m[o + e] * p[i * 3] + m[o + 4 + e] * p[i * 3 + 1] + m[o + 8 + e] * p[i * 3 + 2] + m[o + 12 + e]); } return r; }
}
const BONES = 'root toe_l toe_r calf_l calf_r clavicle_l clavicle_r foot_l foot_r hand_l hand_r head index_01_l index_01_r index_02_l index_02_r index_03_l index_03_r forearm_l forearm_r middle_01_l middle_01_r middle_02_l middle_02_r middle_03_l middle_03_r neck pelvis pinky_01_l pinky_01_r pinky_02_l pinky_02_r pinky_03_l pinky_03_r ring_01_l ring_01_r ring_02_l ring_02_r ring_03_l ring_03_r spine_01 spine_02 spine_03 thigh_l thigh_r thumb_01_l thumb_01_r thumb_02_l thumb_02_r thumb_03_l thumb_03_r upperarm_l upperarm_r'.split(' ');
