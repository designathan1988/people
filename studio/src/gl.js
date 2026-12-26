// A thin layer over WebGL 2: programs with their uniforms by name, textures, targets.
export function layer(canvas) {
  const G = canvas.getContext('webgl2', { antialias: false, powerPreference: 'high-performance', preserveDrawingBuffer: true, alpha: false });
  if (!G) throw Error('Este navegador não tem WebGL 2.');
  if (!G.getExtension('EXT_color_buffer_float')) throw Error('A placa de vídeo não grava em ponto flutuante.');
  G.getExtension('OES_texture_float_linear'); const ANI = G.getExtension('EXT_texture_filter_anisotropic');
  const SAMPLERS = new Set([G.SAMPLER_2D, G.SAMPLER_2D_SHADOW, G.INT_SAMPLER_2D, G.UNSIGNED_INT_SAMPLER_2D, G.SAMPLER_3D]);
  function program(name, v, f) {
    const p = G.createProgram();
    for (const [t, s] of [[G.VERTEX_SHADER, v], [G.FRAGMENT_SHADER, f]]) {
      const o = G.createShader(t); G.shaderSource(o, s); G.compileShader(o);
      if (!G.getShaderParameter(o, G.COMPILE_STATUS)) { const m = G.getShaderInfoLog(o), n = +(/0:(\d+)/.exec(m)?.[1] || 1); throw Error(`${name}: ${m}\n${s.split('\n').slice(Math.max(0, n - 2), n + 1).join('\n').slice(0, 1200)}`); }
      G.attachShader(p, o);
    }
    G.linkProgram(p); if (!G.getProgramParameter(p, G.LINK_STATUS)) throw Error(`${name}: ${G.getProgramInfoLog(p)}`);
    const u = {}; let slot = 0;
    for (let i = 0; i < G.getProgramParameter(p, G.ACTIVE_UNIFORMS); i++) { const a = G.getActiveUniform(p, i), l = G.getUniformLocation(p, a.name); u[a.name.replace('[0]', '')] = { l, t: a.type, n: a.size, slot: SAMPLERS.has(a.type) ? slot++ : -1 }; }
    return { p, u };
  }
  function use(P, values) {
    G.useProgram(P.p);
    for (const k in values) {
      const u = P.u[k]; if (!u) continue; const v = values[k];
      if (u.slot >= 0) { G.activeTexture(G.TEXTURE0 + u.slot); G.bindTexture(v.d === 3 ? G.TEXTURE_3D : G.TEXTURE_2D, v.t || v); G.bindSampler(u.slot, v.s || null); G.uniform1i(u.l, u.slot); continue; }
      switch (u.t) {
        case G.FLOAT: u.n > 1 ? G.uniform1fv(u.l, v) : G.uniform1f(u.l, v); break; case G.INT: u.n > 1 ? G.uniform1iv(u.l, v) : G.uniform1i(u.l, v); break;
        case G.FLOAT_VEC2: G.uniform2fv(u.l, v); break; case G.FLOAT_VEC3: G.uniform3fv(u.l, v); break; case G.FLOAT_VEC4: G.uniform4fv(u.l, v); break; case G.INT_VEC2: G.uniform2iv(u.l, v); break;
        case G.FLOAT_MAT3: G.uniformMatrix3fv(u.l, false, v); break; case G.FLOAT_MAT4: G.uniformMatrix4fv(u.l, false, v);
      }
    }
  }
  function texture(w, h, f, o = {}) {
    const t = G.createTexture(); G.bindTexture(G.TEXTURE_2D, t); G.texStorage2D(G.TEXTURE_2D, o.mips ? Math.floor(Math.log2(Math.max(w, h))) + 1 : 1, f, w, h);
    const l = o.smooth ? G.LINEAR : G.NEAREST, wrap = o.repeat ? G.REPEAT : G.CLAMP_TO_EDGE; G.texParameteri(G.TEXTURE_2D, G.TEXTURE_MIN_FILTER, o.mips ? G.LINEAR_MIPMAP_LINEAR : l); G.texParameteri(G.TEXTURE_2D, G.TEXTURE_MAG_FILTER, l);
    G.texParameteri(G.TEXTURE_2D, G.TEXTURE_WRAP_S, wrap); G.texParameteri(G.TEXTURE_2D, G.TEXTURE_WRAP_T, wrap); if (o.mips && ANI) G.texParameterf(G.TEXTURE_2D, ANI.TEXTURE_MAX_ANISOTROPY_EXT, 8); return t;
  }
  // Pictures keep v up: the row at the bottom of the file is v = 0.
  async function picture(url, o = {}) {
    const r = await fetch(url); if (!r.ok) throw Error(`${url}: ${r.status}`);
    const b = await createImageBitmap(await r.blob(), { imageOrientation: 'flipY', premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
    const t = texture(b.width, b.height, o.srgb ? G.SRGB8_ALPHA8 : G.RGBA8, { smooth: 1, mips: 1, repeat: o.repeat }); G.bindTexture(G.TEXTURE_2D, t); G.pixelStorei(G.UNPACK_FLIP_Y_WEBGL, false);
    G.texSubImage2D(G.TEXTURE_2D, 0, 0, 0, G.RGBA, G.UNSIGNED_BYTE, b); G.generateMipmap(G.TEXTURE_2D); b.close(); return t;
  }
  function target(colors, depth) {
    const f = G.createFramebuffer(); G.bindFramebuffer(G.FRAMEBUFFER, f); colors.forEach((c, i) => G.framebufferTexture2D(G.FRAMEBUFFER, G.COLOR_ATTACHMENT0 + i, G.TEXTURE_2D, c, 0));
    G.drawBuffers(colors.length ? colors.map((_, i) => G.COLOR_ATTACHMENT0 + i) : [G.NONE]); if (depth) G.framebufferTexture2D(G.FRAMEBUFFER, G.DEPTH_ATTACHMENT, G.TEXTURE_2D, depth, 0); return f;
  }
  const buffer = (d, kind = G.ARRAY_BUFFER, how = G.STATIC_DRAW) => { const b = G.createBuffer(); G.bindBuffer(kind, b); G.bufferData(kind, d, how); return b; };
  const empty = G.createVertexArray();
  const screen = () => { G.bindVertexArray(empty); G.drawArrays(G.TRIANGLES, 0, 3); };
  return { G, program, use, texture, picture, target, buffer, screen, empty };
}
