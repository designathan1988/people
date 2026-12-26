// Beards: short strands on 240 guides that grow from the face and go with its expression. They use the hair's own shader.
import { readPack } from './pack.js'; import { linear } from './math.js'; import { Hair } from './hair.js';
const K = 20, HEAD = 11;
export class Beard {
  static async load(studio, hair) {
    const b = new Beard(), d = b.d = await readPack('../people/hair/beard.people'), { G, texture, buffer } = studio.L, g = b.g = d.count; b.s = studio; b.hair = hair; b.L = studio.L; b.tG = texture(K, g, G.RGBA32F); b.tTag = texture(1, g, G.R8UI);
    G.bindTexture(G.TEXTURE_2D, b.tTag); G.pixelStorei(G.UNPACK_ALIGNMENT, 1); G.texSubImage2D(G.TEXTURE_2D, 0, 0, 0, 1, g, G.RED_INTEGER, G.UNSIGNED_BYTE, new Uint8Array(g).fill(2)); G.pixelStorei(G.UNPACK_ALIGNMENT, 4);
    b.vao = G.createVertexArray(); G.bindVertexArray(b.vao); const f = (l, a, n, t, norm) => { buffer(a); G.enableVertexAttribArray(l); t === 'u' ? G.vertexAttribIPointer(l, n, G.UNSIGNED_SHORT, 0, 0) : G.vertexAttribPointer(l, n, t, norm, 0, 0); G.vertexAttribDivisor(l, 1); }, o = a => Float32Array.from(a, x => x * d.offset_step);
    f(0, d.strand_guide, 4, 'u'); f(1, d.strand_share, 4, G.UNSIGNED_SHORT, true); f(2, o(d.strand_offset), 3, G.FLOAT); for (const [l, a] of [[3, d.strand_lock], [6, d.strand_big]]) { const c = o(a), q = o(d.strand_offset); for (let i = 0; i < c.length; i++) c[i] += q[i]; f(l, c, 3, G.FLOAT); }
    b.seeds = Uint8Array.from(d.strand_seed); f(4, b.seeds, 4, G.UNSIGNED_BYTE, true); b.seedBuffer = G.getParameter(G.ARRAY_BUFFER_BINDING); f(5, d.strand_normal, 3, G.BYTE, true); f(7, d.big_seed, 4, G.UNSIGNED_BYTE, true); G.bindVertexArray(null);
    b.rest = new Float32Array(g * K * 3); b.len = new Float32Array(g); b.up = new Float32Array(g * K * 4); b.on = false; studio.R.extra.shadow.push(c => b.draw(c, 1)); studio.R.extra.scene.push(c => b.draw(c, 0)); return b;
  }
  root(p, i, e) { const d = this.d; let v = 0; for (let t = 0; t < 3; t++) v += d.guide_share[i * 3 + t] * p[d.guide_point[i * 3 + t] * 3 + e]; return v; }
  shape(s) {
    const d = this.d, i0 = d.sets.indexOf(s.a.beard.style); this.on = i0 >= 0; if (!this.on) return; const p = s.person, k = p.scale, n = this.g * K * 3, q = d.guides, R = this.rest, long = s.a.beard.length;
    for (let g = 0; g < this.g; g++) { const o = g * K * 3, a = i0 * n + o; let len = 0; for (let j = 0; j < K; j++) { let l = 0; for (let e = 0; e < 3; e++) { const v = (q[a + j * 3 + e] - q[a + e]) * d.step; R[o + j * 3 + e] = v * k * long; if (j) l += (v - (q[a + j * 3 - 3 + e] - q[a + e]) * d.step) ** 2; } len += Math.sqrt(l); } this.len[g] = len * long; }
    // which strands this style has, and how long each is at its edge
    const m = d.strands; for (let i = 0; i < m; i++) this.seeds[i * 4 + 3] = d.strand_fade[i0 * m + i]; const { G } = this.L; G.bindBuffer(G.ARRAY_BUFFER, this.seedBuffer); G.bufferSubData(G.ARRAY_BUFFER, 0, this.seeds); this.set = i0;
  }
  tick(s) { if (!this.on) return; const M = s.person.matrices.subarray(HEAD * 16, HEAD * 16 + 16), R = this.rest, u = this.up, x = [0, 0, 0], p = s.person.now, p_ = s.person.scale; for (let g = 0; g < this.g; g++) { for (let e = 0; e < 3; e++) x[e] = this.root(p, g, e); for (let j = 0; j < K; j++) { const i = (g * K + j) * 3, a = x[0] + R[i], b = x[1] + R[i + 1], c = x[2] + R[i + 2], o = (g * K + j) * 4; for (let e = 0; e < 3; e++) u[o + e] = M[e] * a + M[4 + e] * b + M[8 + e] * c + M[12 + e]; u[o + 3] = this.d.high[(this.set * this.g + g) * K + j] * this.d.high_step * p_; } u[g * K * 4 + 3] = this.len[g]; u[g * K * 4 + 7] = 1; } const { G } = this.L; G.bindTexture(G.TEXTURE_2D, this.tG); G.texSubImage2D(G.TEXTURE_2D, 0, 0, 0, K, this.g, G.RGBA, G.FLOAT, u); }
  draw(c, bare) {
    if (!this.on) return; const { G, use } = this.L, h = this.s.a.hair, M = this.s.person.matrices.subarray(HEAD * 16, HEAD * 16 + 16), b = this.s.person.world[HEAD], root = linear(this.s.a.beard.color ?? h.color).map(x => x * .85 + .002), long = this.s.a.beard.style === 'long', P = long ? 14 : 6;
    const short = this.s.a.beard.style === 'short', wide = .000092, plan = Hair.plan(c.uPx * Math.hypot(...[0, 1, 2].map(e => c.uEye[e] - b[12 + e])), this.d.strands, P, wide, long ? 4e5 : 2.4e5), look = { ...this.hair.around(), uSolid: 0, tG: this.tG, tTag: this.tTag, uTurn: [M[0], M[1], M[2], M[4], M[5], M[6], M[8], M[9], M[10]], uCm: this.s.person.scale, uTilt: .2, uM: 0, uCols: 1, uFlip: 1, tShape: this.tG, tRest: this.tG, uWarp: 0, uWild: short ? .20 : .22, uClump: long ? .55 : .15, uBind: long ? .30 : .05, uDrift: long ? .35 : 0, uWave: long ? .22 : .05, uWaveStep: 3.2, uCurl: long ? .10 : .05, uCurlStep: 2.2, uFrizz: long ? .07 : .05, uTaper: .55, uTailFrom: 0, uK: bare ? Math.max(5, P * .6 | 0) : plan.k }; this.triangles = bare ? this.triangles : plan.n * (plan.k * 2 - 2);
    use(bare ? this.hair.bare : this.hair.P, bare ? { ...c, ...look, uWide: c.uFlat ? .00050 : .00025, uFine: c.uFlat ? .5 : 0 } : { ...c, ...look, uWide: plan.wide, uFine: .62, uRoot: root, uTip: root.map(x => x * 1.4 + .002), uStreak: root, uStreaks: 0, uGrey: Math.min(1, h.grey * 1.3), uDepth: 5.5 / .012, uShine: .7, uReach: -1, uMid: [0, 1, 2].map(e => b[4 + e] * .055 + b[8 + e] * .01 + b[12 + e]) });
    G.bindVertexArray(this.vao); G.drawArraysInstanced(G.TRIANGLE_STRIP, 0, look.uK * 2, bare ? Math.floor(this.d.strands * .18) : plan.n);
  }
}
