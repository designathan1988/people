// Generator page: paints both sets of skin and hands the pictures to the server. Run by generator/paint_skin.py, never by the player.
import { layer } from './gl.js'; import { readPack } from './pack.js'; import { SCREEN_V } from './noise.glsl.js'; import { PAINT_V, PAINT_F, BAKE_F } from './skin_paint.glsl.js';
const log = document.getElementById('log'), say = s => { log.textContent += s + '\n'; };
try {
  const c = document.createElement('canvas'), { G, program, use, texture, picture, target, buffer, screen } = layer(c), D = await readPack('../people/library/core.people');
  const paint = program('paint', PAINT_V, PAINT_F), bake = program('bake', SCREEN_V, BAKE_F), nails = await picture('assets/nails.png'), n = D.point.length;
  const nor = new Float32Array(D.own.length), T = D.skin_triangles, o = D.own;
  for (let i = 0; i < T.length; i += 3) { const [a, b, d] = [T[i] * 3, T[i + 1] * 3, T[i + 2] * 3], u = [0, 1, 2].map(k => o[b + k] - o[a + k]), v = [0, 1, 2].map(k => o[d + k] - o[a + k]), x = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]; for (const e of [a, b, d]) for (let k = 0; k < 3; k++) nor[e + k] += x[k]; }
  const P = new Float32Array(n * 3), N = new Float32Array(n * 3), S = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) { const p = D.point[i] * 3, l = Math.hypot(nor[p], nor[p + 1], nor[p + 2]) || 1; for (let k = 0; k < 3; k++) { P[i * 3 + k] = o[p + k]; N[i * 3 + k] = nor[p + k] / l; } S[i * 2] = D.seam[D.point[i]]; }
  const vao = G.createVertexArray(); G.bindVertexArray(vao); [[P, 3], [D.uv, 2], [N, 3], [S, 2]].forEach(([a, k], i) => { buffer(a); G.enableVertexAttribArray(i); G.vertexAttribPointer(i, k, G.FLOAT, false, 0, 0); }); buffer(D.index, G.ELEMENT_ARRAY_BUFFER); G.bindVertexArray(null);
  const piece = Object.fromEntries(D.pieces.map(p => [p.name, p]));
  for (const job of JSON.parse(decodeURIComponent(location.hash.slice(1)))) {
    const z = job.size, F = G.RGBA16F, a = texture(z, z, F), h = texture(z, z, G.RGBA32F), b = texture(z, z, G.RGBA8), f1 = target([a, h, b]); G.disable(G.DEPTH_TEST); G.disable(G.CULL_FACE); G.disable(G.BLEND);
    G.bindFramebuffer(G.FRAMEBUFFER, f1); G.viewport(0, 0, z, z); G.clearColor(0, 0, 0, 0); G.clear(G.COLOR_BUFFER_BIT); G.enable(G.SCISSOR_TEST);
    const q = piece[job.piece]; for (let y = 0; y < z; y += 512) for (let x = 0; x < z; x += 1024) { G.scissor(x, y, 1024, 512); use(paint, { uOld: job.old, uBody: job.piece === 'skin_body' ? 1 : 0, uBox: [0, 0, 1, 1], tNails: nails }); G.bindVertexArray(vao); G.drawElements(G.TRIANGLES, q.count, G.UNSIGNED_INT, q.start * 4); G.finish(); } G.disable(G.SCISSOR_TEST);
    const oa = texture(z, z, G.RGBA8), on = texture(z, z, G.RGBA8), ob = texture(z, z, G.RGBA8), f2 = target([oa, on, ob]); use(bake, { tH: h, tA: a, tB: b, uSize: [z, z] }); screen(); G.bindFramebuffer(G.FRAMEBUFFER, f2);
    for (const [i, k] of [[0, 'pigment'], [1, 'relief'], [2, 'marks']]) { if (!job.save.includes(k)) continue; G.readBuffer(G.COLOR_ATTACHMENT0 + i); const px = new Uint8Array(z * z * 4); G.readPixels(0, 0, z, z, G.RGBA, G.UNSIGNED_BYTE, px); await fetch(`/save/${job.name}_${k}?size=${z}`, { method: 'POST', body: px }); }
    say(`${job.name} ok`); for (const t of [a, h, b, oa, on, ob]) G.deleteTexture(t); G.deleteFramebuffer(f1); G.deleteFramebuffer(f2);
  }
  document.title = 'done';
} catch (e) { say(String(e.stack || e)); document.title = 'failed'; }
