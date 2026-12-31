// The body as a solid, in the pose of this moment, whatever pose that is. Nothing is chosen beforehand: each point of cloth asks which place on the skin is nearest to it now, and if it lies inside of that, it is put outside. What is worn is a solid
// in its turn for what is worn over it: trousers and skirts for a shirt. So are the floor and the seat. The same is done in people_cloth.glsl.
const CELL = .036, REACH = .036, SIDE = .004 ** 2, MOST = 5, SUNK = .09; // how far a point of cloth looks; how far beside a place it may be and still lie over it; places it may touch at once; how deep in the body it still knows its way out
const LIMB = new Int8Array(53).fill(-1); [[43], [3, 1, 7], [44], [4, 2, 8], [51], [18, 9, 12, 14, 16, 20, 22, 24, 34, 36, 38, 28, 30, 32, 46, 48, 50], [52], [19, 10, 13, 15, 17, 21, 23, 25, 35, 37, 39, 29, 31, 33, 45, 47, 49], [11]].forEach((l, i) => { for (const b of l) LIMB[b] = i; });
const FINGERS = new Uint8Array(53), THICK = .007; for (const b of [12, 13, 14, 15, 16, 17, 20, 21, 22, 23, 24, 25, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 45, 46, 47, 48, 49, 50]) FINGERS[b] = 1; // a finger is thinner than the way from thread to thread: for cloth it is this much thicker, metres
export { LIMB }; // by bone: 0 to 3 legs, 4 to 7 arms with their hands, 8 the head, -1 the trunk; the same as PARTS in solid.py
// A surface to be asked for its nearest place: points, which way is out, the faces round each point, and a grid of cells to find them by
class Surface {
  constructor(limb, faces) {
    const n = this.n = limb.length, ring = Array.from(limb, () => []), all = []; this.limb = limb; this.at = new Float32Array(n * 3); this.out = new Float32Array(n * 3); this.first = new Int32Array(n + 1); this.cell = new Int32Array(n); this.who = new Int32Array(n); this.sorted = new Float32Array(n * 3);
    for (let i = 0; i < faces.length; i += 3) { const [a, b, c] = [faces[i], faces[i + 1], faces[i + 2]]; if (a === b || b === c || c === a || a < 0 || b < 0 || c < 0) continue; ring[a].push(b, c); ring[b].push(c, a); ring[c].push(a, b); } ring.forEach((r, i) => { for (const v of r) all.push(v); this.first[i + 1] = all.length; }); this.ring = Uint32Array.from(all); // the two other corners of every face
  }
  sort() {
    const { at: A, n, cell, who, sorted: P } = this, lo = [9, 9, 9], hi = [-9, -9, -9]; for (let i = 0; i < n * 3; i += 3) for (let e = 0; e < 3; e++) { const v = A[i + e]; if (v < lo[e]) lo[e] = v; if (v > hi[e]) hi[e] = v; } const [x, y, z] = lo, X = this.nx = Math.floor((hi[0] - x) / CELL) + 1, Y = this.ny = Math.floor((hi[1] - y) / CELL) + 1, Z = this.nz = Math.floor((hi[2] - z) / CELL) + 1, m = X * Y * Z + 1; this.lo = lo;
    if (!(this.start?.length >= m)) this.start = new Int32Array(m * 1.3 | 0); const S = this.start; S.fill(0, 0, m); for (let i = 0; i < n; i++) { const o = i * 3; S[cell[i] = (Math.floor((A[o + 2] - z) / CELL) * Y + Math.floor((A[o + 1] - y) / CELL)) * X + Math.floor((A[o] - x) / CELL)]++; } let s = 0; for (let i = 0; i < m; i++) { s += S[i]; S[i] = s; } for (let i = n; i--;) { const k = --S[cell[i]], o = i * 3; who[k] = i; P[k * 3] = A[o]; P[k * 3 + 1] = A[o + 1]; P[k * 3 + 2] = A[o + 2]; }
  }
  // the nearest point of each part, 0 the trunk, 1 to 9 the limbs and the head, within reach
  near(x, y, z, best, who) {
    const { lo, nx: X, ny: Y, nz: Z, start: S, sorted: P, who: W, limb } = this, a = Math.floor((x - lo[0]) / CELL), b = Math.floor((y - lo[1]) / CELL), c = Math.floor((z - lo[2]) / CELL), from = Math.max(0, a - 1), to = Math.min(X - 1, a + 1); if (from > to) return;
    for (let k = Math.max(0, c - 1), K = Math.min(Z - 1, c + 1); k <= K; k++) for (let j = Math.max(0, b - 1), J = Math.min(Y - 1, b + 1); j <= J; j++) { const r = (k * Y + j) * X; for (let q = S[r + from], e = S[r + to + 1]; q < e; q++) { const o = q * 3, u = x - P[o], v = y - P[o + 1], w = z - P[o + 2], d = u * u + v * v + w * w; if (d >= REACH * REACH) continue; const i = W[q], l = limb[i] + 1; if (d < best[l]) { best[l] = d; who[l] = i; } } }
  }
  // from point q over the surface, from point to point, to where it is nearest
  walk(q, x, y, z) { const { at: A, first, ring } = this; let o = q * 3, best = (x - A[o]) ** 2 + (y - A[o + 1]) ** 2 + (z - A[o + 2]) ** 2; for (let n = 0; n < 12; n++) { let to = q; for (let k = first[q], e = first[q + 1]; k < e; k += 2) { o = ring[k] * 3; const u = x - A[o], v = y - A[o + 1], w = z - A[o + 2], d = u * u + v * v + w * w; if (d < best) { best = d; to = ring[k]; } } if (to === q) break; q = to; } return q; }
  // The place nearest to x, y, z on the faces round point q, and the way out there. False: it lies beyond the edge of that part of the body, not over it, and another part is there.
  place(q, x, y, z, C, w) {
    const { at: A, out: N, first, ring } = this, o = q * 3, qx = A[o], qy = A[o + 1], qz = A[o + 2], px = x - qx, py = y - qy, pz = z - qz; let best = px * px + py * py + pz * pz, s = 0, t = 0, a = o, b = o; for (let k = first[q], end = first[q + 1]; k < end; k += 2) {
      const i = ring[k] * 3, j = ring[k + 1] * 3, ux = A[i] - qx, uy = A[i + 1] - qy, uz = A[i + 2] - qz, vx = A[j] - qx, vy = A[j + 1] - qy, vz = A[j + 2] - qz, pu = px * ux + py * uy + pz * uz, pv = px * vx + py * vy + pz * vz; if (pu <= 0 && pv <= 0) continue; const uu = ux * ux + uy * uy + uz * uz, vv = vx * vx + vy * vy + vz * vz, uv = ux * vx + uy * vy + uz * vz, det = uu * vv - uv * uv; if (det < 1e-14) continue;
      let f = (pu * vv - pv * uv) / det, g = (pv * uu - pu * uv) / det; if (f < 0) { f = 0; g = Math.min(1, Math.max(0, pv / vv)); } else if (g < 0) { g = 0; f = Math.min(1, Math.max(0, pu / uu)); } else if (f + g > 1) { g = Math.min(1, Math.max(0, (uu - uv - pu + pv) / (uu + vv - 2 * uv))); f = 1 - g; }
      const dx = px - f * ux - g * vx, dy = py - f * uy - g * vy, dz = pz - f * uz - g * vz, e = dx * dx + dy * dy + dz * dz; if (e < best) { best = e; s = f; t = g; a = i; b = j; }
    }
    const r = 1 - s - t; for (let e = 0; e < 3; e++) { C[w + e] = r * A[o + e] + s * A[a + e] + t * A[b + e]; C[w + 3 + e] = r * N[o + e] + s * N[a + e] + t * N[b + e]; } const l = 1 / (Math.sqrt(C[w + 3] ** 2 + C[w + 4] ** 2 + C[w + 5] ** 2) || 1), d = ((x - C[w]) * (C[w + 3] *= l) + (y - C[w + 1]) * (C[w + 4] *= l) + (z - C[w + 2]) * (C[w + 5] *= l)); return best - d * d <= SIDE + best * .25;
  }
}
export class Solid {
  // once for a person; which points it has, their parts and faces is the same for all (solid.py)
  build(p, shoes) {
    if (this.p === p && this.shape === p.shape && this.look === p.look && this.shoes === shoes) return; this.p = p; this.shoes = shoes; this.shape = p.shape; this.look = p.look; const c = p.core, points = this.points = c.solid, faces = c.solid_faces, n = points.length, B = new Float32Array(n * 3), N = this.way = new Float32Array(n * 3), fill = this.fill = new Float32Array(n), thick = this.thick = new Float32Array(n); for (let k = 0; k < n; k++) for (let q = points[k] * 4; q < points[k] * 4 + 4; q++) if (FINGERS[c.bones[q]]) thick[k] += THICK * c.shares[q] / 65535; shoes?.stands?.forEach((v, k) => { thick[k] += v * .00025; }); /* a foot is as thick as its shoe */ this.skin ??= new Surface(Int8Array.from(c.solid_part, v => v - 1), faces);
    for (let k = 0; k < n; k++) for (let e = 0; e < 3; e++) B[k * 3 + e] = p.base[points[k] * 3 + e]; c.groove_at.forEach((v, q) => { const [i, a, b] = c.groove.subarray(q * 3, q * 3 + 3), t = v / 255, z = k => p.base[points[k] * 3 + 2]; B[i * 3 + 2] += fill[i] = Math.min(0, z(a) * (1 - t) + z(b) * t - z(i)); });
    for (let i = 0; i < faces.length; i += 3) { const a = faces[i] * 3, b = faces[i + 1] * 3, d = faces[i + 2] * 3, ux = B[b] - B[a], uy = B[b + 1] - B[a + 1], uz = B[b + 2] - B[a + 2], vx = B[d] - B[a], vy = B[d + 1] - B[a + 1], vz = B[d + 2] - B[a + 2], x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx; for (const o of [a, b, d]) { N[o] += x; N[o + 1] += y; N[o + 2] += z; } }
    for (let i = 0; i < N.length; i += 3) { const l = 1 / (Math.hypot(N[i], N[i + 1], N[i + 2]) || 1); N[i] *= l; N[i + 1] *= l; N[i + 2] *= l; }
  }
  // the skin as it stands now; still: as it is made
  stand(still) {
    const { p, points, fill, thick, way: N, skin } = this, { at: A, out: O } = skin, { shares: W, bones: Q } = p.core, m = p.matrices, B = still ? p.base : p.now; this.under = null;
    for (let k = 0; k < points.length; k++) { const i = points[k], s = k * 3, o = i * 3, a = B[o], b = B[o + 1], d = B[o + 2] + fill[k], e = N[s], f = N[s + 1], g = N[s + 2], more = thick[k]; if (still) { A[s] = a; A[s + 1] = b; A[s + 2] = d; O[s] = e; O[s + 1] = f; O[s + 2] = g; continue; } let x = 0, y = 0, z = 0, u = 0, v = 0, t = 0; for (let h = i * 4; h < i * 4 + 4; h++) { const w = W[h] / 65535; if (!w) continue; const q = Q[h] * 16; x += w * (m[q] * a + m[q + 4] * b + m[q + 8] * d + m[q + 12]); y += w * (m[q + 1] * a + m[q + 5] * b + m[q + 9] * d + m[q + 13]); z += w * (m[q + 2] * a + m[q + 6] * b + m[q + 10] * d + m[q + 14]); u += w * (m[q] * e + m[q + 4] * f + m[q + 8] * g); v += w * (m[q + 1] * e + m[q + 5] * f + m[q + 9] * g); t += w * (m[q + 2] * e + m[q + 6] * f + m[q + 10] * g); } A[s] = x + u * more; A[s + 1] = y + v * more; A[s + 2] = z + t * more; O[s] = u; O[s + 1] = v; O[s + 2] = t; } skin.sort();
  }
  // cloth that has found its place is solid for what is worn over it
  wear(d) {
    const { at: X, nor: N, U, c } = d; if (!d.outer) { const no = new Int32Array(X.length / 3).fill(-1), S = c.d.same; U.forEach((i, k) => { no[i] = k; }); d.outer = new Surface(new Int8Array(U.length).fill(-1), Array.from(c.index, i => no[S[i]])); } const { at: A, out: O } = this.under = d.outer; for (let k = 0; k < U.length; k++) { const i = U[k] * 3; for (let e = 0; e < 3; e++) { A[k * 3 + e] = X[i + e]; O[k * 3 + e] = N[i + e]; } } this.under.sort();
  }
  // What each point of a garment touches: the nearest place of every part of the body that is within reach (in a bent elbow, between thighs, on a lap there are several), and of the cloth worn beneath. Asked once in a sixtieth of a second and kept,
  // place and way out, while the small steps are taken. A point that finds nothing of the part it is worn on, since it was carried in deeper than it looks, goes on over the skin from the place it knew (kept as -2 less that place while it is of no use). The part it is worn on comes last: where a body goes through itself that has the last word. d.touch: the point of the surface, -1 none; the last but one is of the cloth.
  touch(d) {
    const { U, at: X, limb, over } = d, { skin, under } = this, T = d.touch ??= new Int32Array(X.length / 3 * MOST).fill(-1), W = this.found ??= new Float32Array(6), best = this.best ??= new Float32Array(10), who = this.who ??= new Int32Array(10); d.place ??= new Float32Array(T.length * 6); for (const p of U) {
      const x = X[p * 3], y = X[p * 3 + 1], z = X[p * 3 + 2], own = limb[p] + 1, knew = T[p * MOST + MOST - 1]; let n = p * MOST; best.fill(REACH * REACH); who.fill(-1); skin.near(x, y, z, best, who); let mine = who[own]; who[own] = -1; if (mine < 0 && knew !== -1) { const q = skin.walk(knew < -1 ? -2 - knew : knew, x, y, z), on = skin.place(q, x, y, z, W, 0), deep = (W[0] - x) * W[3] + (W[1] - y) * W[4] + (W[2] - z) * W[5]; mine = on && deep > 0 && deep < SUNK ? q : -2 - q; }
      for (let m = 0; m < MOST - 2; m++) { let w = -1; for (let q = 0; q < 10; q++) if (who[q] >= 0 && (w < 0 || best[q] < best[w])) w = q; T[n++] = w < 0 ? -1 : who[w]; if (w >= 0) who[w] = -1; } if (over && under) { best[0] = REACH * REACH; who[0] = -1; under.near(x, y, z, best, who); T[n] = who[0]; } else T[n] = -1; T[n + 1] = mine;
    } this.places(d);
  }
  // the same, where the cloth has moved on a little
  again(d) { this.places(d, true); }
  places(d, walk) { const { U, at: X, touch: T, place: C } = d, { skin, under } = this; d.is ??= new Uint8Array(T.length); for (const p of U) for (let k = p * MOST, e = k + MOST; k < e; k++) { if (T[k] < 0) { d.is[k] = 0; continue; } const S = k === e - 2 ? under : skin, x = X[p * 3], y = X[p * 3 + 1], z = X[p * 3 + 2]; if (walk) T[k] = S.walk(T[k], x, y, z); d.is[k] = S.place(T[k], x, y, z, C, k * 6) ? 1 : 0; } }
  // how far each point of a garment is made to stand off the skin nearest to it; what is further than one looks: that far
  gaps(d) { this.touch(d); const { U, at: X, is, place: C, gap } = d; for (const p of U) { gap[p] = REACH; let far = 9; const x = p * 3; for (let k = p * MOST; k < p * MOST + MOST; k++) { if (!is[k]) continue; const o = k * 6, u = X[x] - C[o], v = X[x + 1] - C[o + 1], w = X[x + 2] - C[o + 2], l = u * u + v * v + w * w; if (l < far) { far = l; gap[p] = u * C[o + 3] + v * C[o + 4] + w * C[o + 5]; } } } }
  // Put it outside of all of them. Cloth stays between the body it is worn on and an arm or a hand that touches it: where the nearest way out leads over the hand, it is pressed against the body instead.
  outside(d) {
    const { U, at: X, keep, is, place: C, touch: T, limb } = d, part = this.skin.limb; let hit = false; for (const p of U) { const x = p * 3; for (let k = p * MOST, e = k + MOST; k < e; k++) { if (!is[k]) continue; const o = k * 6, a = C[o + 3], b = C[o + 4], c = C[o + 5], m = (k === e - 2 ? .003 : keep[p]) - (X[x] - C[o]) * a - (X[x + 1] - C[o + 1]) * b - (X[x + 2] - C[o + 2]) * c; if (m <= 0) continue; const arm = k < e - 2 ? part[T[k]] : -1, i = (e - 1) * 6; if (arm > 3 && arm < 8 && arm !== limb[p] && is[e - 1] && a * C[i + 3] + b * C[i + 4] + c * C[i + 5] > .2) { const h = Math.max(0, (X[x] - C[i]) * C[i + 3] + (X[x + 1] - C[i + 1]) * C[i + 4] + (X[x + 2] - C[i + 2]) * C[i + 5] - keep[p]); for (let q = 0; q < 3; q++) X[x + q] -= C[i + 3 + q] * h; hit = true; continue; } X[x] += a * m; X[x + 1] += b * m; X[x + 2] += c * m; hit = true; } } return hit;
  }
  // The floor, and what the person sits on: a box, from `low` to `high` (null: none). Cloth in it goes out the nearest way, not downwards.
  sit(low, high) { this.box = low ? [...low, ...high] : null; }
  boxed(d) {
    const { U, at: X } = d, b = this.box, y = (this.floor ?? 0) + .004; for (const p of U) { const x = p * 3; if (X[x + 1] < y) X[x + 1] = y; if (!b || X[x] <= b[0] || X[x] >= b[3] || X[x + 1] <= b[1] || X[x + 1] >= b[4] || X[x + 2] <= b[2] || X[x + 2] >= b[5]) continue; let best = (b[4] - X[x + 1]) * .3, e = 1, to = b[4]; for (const k of [0, 2]) for (const v of [b[k], b[k + 3]]) { const l = Math.abs(X[x + k] - v); if (l < best) { best = l; e = k; to = v; } } X[x + e] = to; }
  }
}
