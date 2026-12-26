// Clothes cut to measure: `long` and `sleeve` (0 to 1, 1 as made) shorten a garment with a clean new hem, `wide` (1 as made) lets it out or takes it in.
// The same as people_tailor.gd: the text of a person looks alike in both.
const ARMS = [[51, 9], [52, 10]], KIN = { 51: 0, 18: 0, 9: 0, 52: 1, 19: 1, 10: 1 }, dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const SHORTEST = { sleeve: .20, leg: .87, waist: .03 }; // of the arm; of the thigh, where bare skin begins; of the body over the hip joint, so that a waistband stays covered
export const asMade = g => (g.long ?? 1) >= .995 && (g.sleeve ?? 1) >= .995;
export function widened(v, wide) { const r = Math.hypot(...v), t = Math.min(1, Math.max(0, (r - .003) / .009)), k = 1 + (wide - 1) * t * t * (3 - 2 * t); return v.map(x => x * k); }
// where a point lies along its arm (metres past the shoulder), or -1 when it belongs to the trunk or the legs
function along(P, i, J, bones, share, j) { const w = [0, 0]; for (let e = 0; e < 4; e++) { const s = KIN[bones[j * 4 + e]]; if (s !== undefined) w[s] += share[j * 4 + e]; } const k = w[0] > .5 ? 0 : w[1] > .5 ? 1 : -1; if (k < 0) return -1; const [u, h] = ARMS[k].map(b => [J[b * 3], J[b * 3 + 1], J[b * 3 + 2]]), d = h.map((x, e) => x - u[e]), l = Math.hypot(...d); return Math.max(0, dot([P[i * 3] - u[0], P[i * 3 + 1] - u[1], P[i * 3 + 2] - u[2]], d) / l); }
// the two cuts of a garment: height of the hem, end of the sleeves; and what there is to shorten
export function cuts(g, slot, P, J, bones, share) {
  const n = P.length / 3, arm = Math.hypot(J[27] - J[153], J[28] - J[154], J[29] - J[155]); let low = 9, far = 0; const s = new Float32Array(n); for (let i = 0; i < n; i++) { s[i] = along(P, i, J, bones, share, i); if (s[i] < 0) low = Math.min(low, P[i * 3 + 1]); else far = Math.max(far, s[i]); }
  const hip = J[43 * 3 + 1], least = slot === 'top' ? J[27 * 3 + 1] + SHORTEST.waist * hip / .84 : hip - SHORTEST.leg * (hip - J[3 * 3 + 1]), short = SHORTEST.sleeve * arm, long = g.long ?? 1, sleeve = g.sleeve ?? 1;
  return { s, skirt: /^(skirt|dress)/.test(g.name), hem: low < least - .015 && long < .995 ? least + (low - least) * long : -9, end: far > short + .03 && sleeve < .995 ? short + (far - short) * sleeve : 9, long: low < least - .015, sleeve: far > short + .03 };
}
// Points beyond a cut move along the cloth to the cut; faces wholly beyond it go.
export function trim(d, P, c) {
  const n = d.points, S = d.same, T = d.index, f = new Float32Array(n), Q = P.slice(), uvs = d.uvs.slice(), bones = d.bones.slice(), share = d.share.slice(), sum = new Float32Array(n * 3), many = new Uint16Array(n), usum = new Float32Array(n * 2), umany = new Uint16Array(n), from = new Int32Array(n).fill(-1);
  for (let i = 0; i < n; i++) f[i] = c.s[S[i]] < 0 ? P[S[i] * 3 + 1] - c.hem : c.end - c.s[S[i]];
  for (let i = 0; i < T.length; i++) { const q = i - i % 3; for (const o of [1, 2]) { const a = T[i], b = T[q + (i + o) % 3]; if (f[a] < 0 || f[b] >= 0) continue; const t = f[a] / Math.max(1e-6, f[a] - f[b]), r = S[b]; for (let e = 0; e < 3; e++) sum[r * 3 + e] += P[a * 3 + e] + (P[b * 3 + e] - P[a * 3 + e]) * t; many[r]++; for (let e = 0; e < 2; e++) usum[b * 2 + e] += d.uvs[a * 2 + e] + (d.uvs[b * 2 + e] - d.uvs[a * 2 + e]) * t; umany[b]++; if (from[r] < 0) from[r] = a; } }
  for (let i = 0; i < n; i++) { const r = S[i]; if (f[i] >= 0) continue; if (!many[r]) { if (c.s[r] < 0) Q[i * 3 + 1] = c.hem; continue; } // far beyond: nobody draws it, but what measures the cloth must not find it there
    for (let e = 0; e < 3; e++) Q[i * 3 + e] = sum[r * 3 + e] / many[r]; if (umany[i]) for (let e = 0; e < 2; e++) uvs[i * 2 + e] = usum[i * 2 + e] / umany[i]; for (let e = 0; e < 4; e++) { bones[i * 4 + e] = d.bones[from[r] * 4 + e]; share[i * 4 + e] = d.share[from[r] * 4 + e]; } }
  const keep = []; for (let i = 0; i < T.length; i += 3) if (f[T[i]] >= 0 || f[T[i + 1]] >= 0 || f[T[i + 2]] >= 0) keep.push(T[i], T[i + 1], T[i + 2]);
  return [{ ...d, index: Uint16Array.from(keep), uvs, bones, share }, Q];
}
// skin a garment used to hide shows again beyond its new hem, and a little way up inside it
export function bared(c, P, J, bones, share, i) { const s = along(P, i, J, bones, share, i); return s < 0 ? P[i * 3 + 1] < c.hem + (c.skirt ? .14 : .03) : s > c.end - .03; }
