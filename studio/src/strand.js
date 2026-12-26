// Hair as threads with weight. Every guide is a chain of pieces that keep their length. It is pulled down by gravity, slowed by the air, stiff against bending away from its own waves,
// goes with the hair beside it, and lies on head, neck, shoulders, arms and clothes with friction. Nothing draws long hair to a shape made beforehand: where it hangs is where it falls.
// After Müller, Kim and Chentanez, "Fast Simulation of Inextensible Hair and Fur" (2012). The same lines are in people_hair_sim.glsl.
const STEPS = 2, H = 1 / (60 * STEPS), GRAVITY = 9.81 * H * H, AIR = 1 - 9 * H, RUB = .30, BACK = .85, FAST = 3 * H;
// Hair is a mass of threads that rub on each other. Part of the way of the head, or of the shoulder it lies on, it goes along; what is slower than STILL against that does not move at all, and nothing is faster than SWING.
const ALONG = .6, SHARE = .35, STILL = .030 * H, SWING = 1.5 * H, START = .24 * H, turned = (a, b) => { const o = new Float32Array(12); for (let r = 0; r < 3; r++) { for (let c = 0; c < 3; c++) o[c * 3 + r] = a[r] * b[c] + a[4 + r] * b[4 + c] + a[8 + r] * b[8 + c]; o[9 + r] = a[12 + r]; } for (let r = 0; r < 3; r++) o[9 + r] -= o[r] * b[12] + o[3 + r] * b[13] + o[6 + r] * b[14]; return o; };
const touch = new Uint8Array(64), mix = (a, b, t) => { const o = new Float32Array(16); for (let i = 0; i < 16; i++) o[i] = a[i] + (b[i] - a[i]) * t; return o; };
export function advance(h, frames, wind, hand, K, KIN) {
  const { rest: R, pos: P, old: O, seg, room, lies, hang, kin, gap, long: free, worn, dir } = h, G = seg.length / K, F = h.style.firm, was = h.before ??= frames.map(m => m.slice()), far = h.far ??= new Uint8Array(P.length / 3), V0 = h.vel, D = h.went ??= new Float32Array(P.length), sleep = h.sleep ??= new Uint8Array(P.length / 3 / K), X = h.start ??= new Float32Array(P.length), U = h.carry ??= new Float32Array(K * 3), rests = h.rests ??= new Float32Array(P.length / 3), L = h.shift ??= new Float32Array(K * 3), T = h.t = (h.t ?? 0) + 1 / 60;
  h.round = (h.round ?? 0) + 1; for (let n = 0; n < STEPS; n++) {
    const now = frames.map((m, i) => mix(was[i], m, (n + 1) / STEPS)), then = frames.map((m, i) => mix(was[i], m, n / STEPS)), M = now[0], ways = now.map((m, i) => turned(m, then[i])); X.set(P);
    for (let g = 0; g < G; g++) {
      const b = g * K, w = free[g]; if (w <= 0 && !hand) { sleep[g] = 99; for (let k = 0; k < K; k++) { const i = (b + k) * 3, x = R[i], y = R[i + 1], z = R[i + 2]; O[i] = X[i]; O[i + 1] = X[i + 1]; O[i + 2] = X[i + 2]; P[i] = M[0] * x + M[4] * y + M[8] * z + M[12]; P[i + 1] = M[1] * x + M[5] * y + M[9] * z + M[13]; P[i + 2] = M[2] * x + M[6] * y + M[10] * z + M[14]; } continue; } /* short hair stands as it was cut */
      if (sleep[g] > 12 && !hand && (h.round + g) % 6) { const A = ways[0], C = ways[1]; for (let k = 0; k < K; k++) { const i = (b + k) * 3, x = X[i], y = X[i + 1], z = X[i + 2], q = k < 2 ? 0 : rests[b + k]; O[i] = x; O[i + 1] = y; O[i + 2] = z; const hx = A[0] * x + A[3] * y + A[6] * z + A[9], hy = A[1] * x + A[4] * y + A[7] * z + A[10], hz = A[2] * x + A[5] * y + A[8] * z + A[11]; P[i] = hx + (C[0] * x + C[3] * y + C[6] * z + C[9] - hx) * q; P[i + 1] = hy + (C[1] * x + C[4] * y + C[7] * z + C[10] - hy) * q; P[i + 2] = hz + (C[2] * x + C[5] * y + C[8] * z + C[11] - hz) * q; } continue; } /* what lies still sleeps: it only goes along, and is looked after in turns */
      let awake = 0; const bend = h.stiff, gust = wind * (.55 + .45 * Math.sin(T * 1.7 + g * .37) + .5 * Math.sin(T * 5.1 + g * 1.9)) * H * H;
      for (let k = 0; k < K; k++) {
        const i = (b + k) * 3, x = R[i], y = R[i + 1], z = R[i + 2], ax = M[0] * x + M[4] * y + M[8] * z + M[12], ay = M[1] * x + M[5] * y + M[9] * z + M[13], az = M[2] * x + M[6] * y + M[10] * z + M[14]; if (k < 2) { P[i] = O[i] = ax; P[i + 1] = O[i + 1] = ay; P[i + 2] = O[i + 2] = az; continue; }
        const px = X[i], py = X[i + 1], pz = X[i + 2], a = k / (K - 1); 
        const A = ways[0], C = ways[1], q_ = rests[b + k], hx = A[0] * px + A[3] * py + A[6] * pz + A[9] - px, hy = A[1] * px + A[4] * py + A[7] * pz + A[10] - py, hz = A[2] * px + A[5] * py + A[8] * pz + A[11] - pz, ux = hx + (C[0] * px + C[3] * py + C[6] * pz + C[9] - px - hx) * q_, uy = hy + (C[1] * px + C[4] * py + C[7] * pz + C[10] - py - hy) * q_, uz = hz + (C[2] * px + C[5] * py + C[8] * pz + C[11] - pz - hz) * q_; U[k * 3] = ux; U[k * 3 + 1] = uy; U[k * 3 + 2] = uz;
        const gx = (px - O[i]), gy = (py - O[i + 1]), gz = (pz - O[i + 2]); let vx = gx + (ux - gx) * ALONG * SHARE, vy = gy + (uy - gy) * ALONG * SHARE, vz = gz + (uz - gz) * ALONG * SHARE; vx = ux + (vx - ux) * AIR; vy = uy + (vy - uy) * AIR; vz = uz + (vz - uz) * AIR;
        // with the hair beside it: at its pace, and neither far from it nor in its place
        let sx = 0, sy = 0, sz = 0, cx = 0, cy = 0, cz = 0, many = 0; if (w > 0) for (let e = 0; e < KIN; e++) { const o = kin[g * KIN + e]; if (o < 0 || gap[(g * KIN + e) * K + k] > .05) continue; /* a short hair is no neighbour of what a long one is by then */ const j = (o * K + k) * 3, dx = X[j] - px, dy = X[j + 1] - py, dz = X[j + 2] - pz, d = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-6, r = gap[(g * KIN + e) * K + k], t = d > r * 4 + .03 ? 0 : d > r * 1.35 + .002 ? (d - r * 1.35 - .002) / d : d < Math.min(r * .6, .006) ? (d - Math.min(r * .6, .006)) / d : 0; many++; sx += h.vel[j] - vx; sy += h.vel[j + 1] - vy; sz += h.vel[j + 2] - vz; cx += dx * t; cy += dy * t; cz += dz * t; }
        if (many) { const s = .12 * w / many, c = Math.min(.22 * w / many, .0004 / (Math.sqrt(cx * cx + cy * cy + cz * cz) || 1)); /* it leads, it does not shove */ vx += sx * s; vy += sy * s; vz += sz * s; vx += cx * c; vy += cy * c; vz += cz * c; }
        const q = Math.sqrt(vx * vx + vy * vy + vz * vz); if (q > FAST) { vx *= FAST / q; vy *= FAST / q; vz *= FAST / q; }
        let nx = px + vx + gust * a, ny = py + vy - GRAVITY * hang[b + k], nz = pz + vz + gust * .5 * a;
        // short and firm hair, and what is pinned to the head, keeps its cut
        const held = hand?.w[b + k] || 0, keep = Math.max(lies[b + k] * .5, (1 - w) * Math.min(1, .30 * Math.exp(-a * 4.5) + .012 + F * F * .9)) * (held ? .2 : 1), pull = 1 - (1 - keep) ** (4 / STEPS * .5); nx += (ax - nx) * pull; ny += (ay - ny) * pull; nz += (az - nz) * pull;
        if (held) { nx += (hand.o[i] + hand.d[0] - nx) * held; ny += (hand.o[i + 1] + hand.d[1] - ny) * held; nz += (hand.o[i + 2] + hand.d[2] - nz) * held; }
        P[i] = nx; P[i + 1] = ny; P[i + 2] = nz;
      }
      L.fill(0);
      for (let turn = 0; turn < 2; turn++) for (let k = 2; k < K; k++) {
        const i = (b + k) * 3, j = i - 3, e = j - 3, l = seg[b + k]; let dx = P[i] - P[j], dy = P[i + 1] - P[j + 1], dz = P[i + 2] - P[j + 2];
        if (!turn) { // on from the piece before, bent as it is at rest; near the root it stands off as it grows
          let ax = R[j] - R[e], ay = R[j + 1] - R[e + 1], az = R[j + 2] - R[e + 2], bx = P[j] - P[e], by = P[j + 1] - P[e + 1], bz = P[j + 2] - P[e + 2]; const rx = R[i] - R[j], ry = R[i + 1] - R[j + 1], rz = R[i + 2] - R[j + 2];
          // the rest shape is told in the head's own space
          const qx = M[0] * ax + M[4] * ay + M[8] * az, qy = M[1] * ax + M[5] * ay + M[9] * az, qz = M[2] * ax + M[6] * ay + M[10] * az, wx = M[0] * rx + M[4] * ry + M[8] * rz, wy = M[1] * rx + M[5] * ry + M[9] * rz, wz = M[2] * rx + M[6] * ry + M[10] * rz, la = 1 / (Math.sqrt(qx * qx + qy * qy + qz * qz) || 1), lb = 1 / (Math.sqrt(bx * bx + by * by + bz * bz) || 1); ax = qx * la; ay = qy * la; az = qz * la; bx *= lb; by *= lb; bz *= lb;
          const c = ax * bx + ay * by + az * bz, kx = ay * bz - az * by, ky = az * bx - ax * bz, kz = ax * by - ay * bx, kv = (kx * wx + ky * wy + kz * wz) / Math.max(1 + c, .08), s = Math.max(bend, .5 * Math.exp(-(k - 1) * l / .018)) * (1 - w) + w * Math.max(h.bend[b + k], .35 * Math.exp(-(k - 1) * l / .015));
          dx += (wx * c + ky * wz - kz * wy + kx * kv - dx) * s; dy += (wy * c + kz * wx - kx * wz + ky * kv - dy) * s; dz += (wz * c + kx * wy - ky * wx + kz * kv - dz) * s;
        }
        const s = l / (Math.sqrt(dx * dx + dy * dy + dz * dz) || 1), nx = P[j] + dx * s, ny = P[j + 1] + dy * s, nz = P[j + 2] + dz * s; L[k * 3] += nx - P[i]; L[k * 3 + 1] += ny - P[i + 1]; L[k * 3 + 2] += nz - P[i + 2]; P[i] = nx; P[i + 1] = ny; P[i + 2] = nz;
        O[i] = X[i]; O[i + 1] = X[i + 1]; O[i + 2] = X[i + 2];
      }
      // the piece behind drags on the one before it, or chains would swing as if they had no weight
      for (let k = 2; k < K - 1; k++) { const i = (b + k) * 3, j = k * 3 + 3; O[i] += BACK * L[j]; O[i + 1] += BACK * L[j + 1]; O[i + 2] += BACK * L[j + 2]; }
      for (let turn = 0; turn < 3; turn++) for (let k = 2; k < K; k++) {
        const i = (b + k) * 3, j = i - 3; if (turn) { const dx = P[i] - P[j], dy = P[i + 1] - P[j + 1], dz = P[i + 2] - P[j + 2], s = seg[b + k] / (Math.sqrt(dx * dx + dy * dy + dz * dz) || 1); P[i] = P[j] + dx * s; P[i + 1] = P[j + 1] + dy * s; P[i + 2] = P[j + 2] + dz * s; }
        for (let f = 0; f < 2; f++) {
          if (turn && !(touch[k] & 1 << f) || n && far[b + k] & 1 << f) continue; const m = now[f], x = P[i] - m[12], y = P[i + 1] - m[13], z = P[i + 2] - m[14], lx = m[0] * x + m[1] * y + m[2] * z, ly = m[4] * x + m[5] * y + m[6] * z, lz = m[8] * x + m[9] * y + m[10] * z; let e = f ? h.clear[b + k] - worn.near(lx, ly, lz, dir) : room[b + k] - worn.skull(lx, ly, lz, dir); if (!turn) { touch[k] = (f ? touch[k] : 0) | (e > -.02 ? 1 << f : 0); if (!n) far[b + k] = (f ? far[b + k] : 0) | (e < -.045 ? 1 << f : 0); } if (f && !turn) rests[b + k] += ((e > -.004 ? 1 : 0) - rests[b + k]) * .15; if (e <= 0) continue; e = Math.min(e, .006); // what begins deep inside comes out gently
          const nx = m[0] * dir[0] + m[4] * dir[1] + m[8] * dir[2], ny = m[1] * dir[0] + m[5] * dir[1] + m[9] * dir[2], nz = m[2] * dir[0] + m[6] * dir[1] + m[10] * dir[2]; P[i] += nx * e; P[i + 1] += ny * e; P[i + 2] += nz * e;
          // friction, against the surface as it moves
          let ux, uy, uz; if (f) { const o = worn.id * 3, A = worn.at, B = worn.was; ux = (A[o] - B[o]) / STEPS; uy = (A[o + 1] - B[o + 1]) / STEPS; uz = (A[o + 2] - B[o + 2]) / STEPS; } else { const t = then[0]; ux = m[0] * lx + m[4] * ly + m[8] * lz + m[12] - (t[0] * lx + t[4] * ly + t[8] * lz + t[12]); uy = m[1] * lx + m[5] * ly + m[9] * lz + m[13] - (t[1] * lx + t[5] * ly + t[9] * lz + t[13]); uz = m[2] * lx + m[6] * ly + m[10] * lz + m[14] - (t[2] * lx + t[6] * ly + t[10] * lz + t[14]); }
          let vx = P[i] - O[i] - ux, vy = P[i + 1] - O[i + 1] - uy, vz = P[i + 2] - O[i + 2] - uz; const vn = vx * nx + vy * ny + vz * nz; vx -= vn * nx; vy -= vn * ny; vz -= vn * nz; const v = Math.sqrt(vx * vx + vy * vy + vz * vz), s = v > 0 ? Math.max(0, 1 - RUB * Math.min(e, 4 * GRAVITY) / v) : 0; O[i] = P[i] - ux - vx * s; O[i + 1] = P[i + 1] - uy - vy * s; O[i + 2] = P[i + 2] - uz - vz * s;
        }
      }
      for (let k = 2; k < K; k++) { // still is still
        const i = (b + k) * 3, ux = U[k * 3], uy = U[k * 3 + 1], uz = U[k * 3 + 2], wx = P[i] - X[i] - ux, wy = P[i + 1] - X[i + 1] - uy, wz = P[i + 2] - X[i + 2] - uz, d = Math.sqrt(wx * wx + wy * wy + wz * wz); if (d > STILL) awake++; if (hand?.w[b + k]) continue;
        let s = d < STILL ? 0 : d < 2 * STILL ? 2 * (d - STILL) / d : d > SWING ? SWING / d : 1; if (wx * D[i] + wy * D[i + 1] + wz * D[i + 2] < 0) s *= .2; // what turns back at every step is caught between two surfaces and trembles
        let dx = wx * s, dy = wy * s, dz = wz * s; 
        D[i] = dx; D[i + 1] = dy; D[i + 2] = dz; const vx = P[i] - O[i] - ux, vy = P[i + 1] - O[i + 1] - uy, vz = P[i + 2] - O[i + 2] - uz, went = Math.sqrt(dx * dx + dy * dy + dz * dz), v = Math.sqrt(vx * vx + vy * vy + vz * vz), q = d > 1e-9 && v > 1e-9 ? Math.min(1, went / d, (went + GRAVITY) / v) : 0; /* no more swing than it really made: a correction is no push */ P[i] = X[i] + ux + dx; P[i + 1] = X[i + 1] + uy + dy; P[i + 2] = X[i + 2] + uz + dz; O[i] = P[i] - ux - vx * q; O[i + 1] = P[i + 1] - uy - vy * q; O[i + 2] = P[i + 2] - uz - vz * q;
      }
      if (awake) for (let k = 2; k < K; k++) { const i = (b + k) * 3, j = i - 3, dx = P[i] - P[j], dy = P[i + 1] - P[j + 1], dz = P[i + 2] - P[j + 2], q = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-6, l = seg[b + k], want = Math.min(l * 1.03, Math.max(l * .85, q)); if (want === q) continue; const s = want / q - 1; for (let e = 0; e < 3; e++) { const v = (P[i + e] - P[j + e]) * s; P[i + e] += v; O[i + e] += v; D[i + e] += v; } } // whatever happened, it is as long as it is
      if (awake && !h.hurry && !hand) { // a calm body has calm hair: the whole thread takes its new shape no faster than that
        let m = 0; for (let k = 2; k < K; k++) { const i = (b + k) * 3, ux = U[k * 3], uy = U[k * 3 + 1], uz = U[k * 3 + 2], x = P[i] - X[i] - ux, y = P[i + 1] - X[i + 1] - uy, z = P[i + 2] - X[i + 2] - uz; m = Math.max(m, Math.sqrt(x * x + y * y + z * z) / (START + 1.2 * Math.sqrt(ux * ux + uy * uy + uz * uz))); }
        if (m > 1) { const f = 1 / m; for (let k = 2; k < K; k++) for (let e = 0; e < 3; e++) { const i = (b + k) * 3 + e, at = X[i] + U[k * 3 + e], v = P[i] - O[i] - U[k * 3 + e]; P[i] = at + (P[i] - at) * f; O[i] = P[i] - U[k * 3 + e] - v * f; D[i] *= f; } }
      }
      sleep[g] = awake > 1 ? 0 : Math.min(99, sleep[g] + 1);
    }
    if (h.calm > 0) O.set(P); const V = h.vel; for (let i = 0; i < V.length; i++) V[i] = P[i] - O[i]; // the first moments without swing: what began inside a shoulder only comes out of it
  }
  if (h.hurry > 0 && h.hurry < 999) h.hurry--; const M = frames[0]; // a thread longer than itself, or lost, is put back as it was cut
  for (let g = 0; g < G; g++) { const a = g * K * 3, o = a + K * 3 - 3; let l = 0; for (let k = 1; k < K; k++) l += seg[g * K + k]; const x = P[o] - P[a], y = P[o + 1] - P[a + 1], z = P[o + 2] - P[a + 2]; if (x * x + y * y + z * z < l * l * 1.44) continue; for (let i = a; i < a + K * 3; i += 3) for (let e = 0; e < 3; e++) { P[i + e] = O[i + e] = M[e] * R[i] + M[4 + e] * R[i + 1] + M[8 + e] * R[i + 2] + M[12 + e]; D[i + e] = V0[i + e] = 0; } }
  if (h.calm > 0) h.calm--; frames.forEach((m, i) => was[i].set(m));
}
