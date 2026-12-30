// A plain seat under who sits, and the floor where the feet are: vehicles are played with the hips at standing height, so in the studio the floor comes up to the soles. The game brings its own seats.
import { HEAD } from './noise.glsl.js'; import { LIGHT } from './light.glsl.js'; import { CLOTH_V } from './scene.glsl.js';
const SEAT_F = HEAD + LIGHT + `in vec3 vP,vN;in vec2 vU;uniform vec3 uCol;void main(){vec3 n=normalize(vN),v=normalize(uEye-vP);if(dot(n,v)<0.)n=-n;float s=shade(vP,n,gl_FragCoord.xy),oc=ao();vec3 c=uCol*(uSun*s*max(dot(n,uSunD),0.)/PI+ambient(n)*oc);oD=vec4(0);oS=vec4(c,1);oC=vec4(0,0,0,1);}`;
const KIND = { chairSit: 'stool', eatIdle: 'stool', sitIdle: 'stool', sitDown: 'stool', standUp: 'stool', carDrive: 'car', carRide: 'car', carRearRide: 'car', cabDrive: 'car', cabRide: 'car', motoRide: 'moto', motoStop: 'moto', bikePedal: 'bike', bikeStop: 'bike' };
// boxes about the hips: middle across, from, to (x, y, z) in metres; y counts from the seat's top; the last box may go down to the floor
const BOXES = { stool: [[[-.20, -.05, -.20], [.20, 0, .17]], [[-.17, null, -.17], [-.135, -.05, -.135]], [[.135, null, -.17], [.17, -.05, -.135]], [[-.17, null, .105], [-.135, -.05, .14]], [[.135, null, .105], [.17, -.05, .14]]], car: [[[-.25, -.14, -.22], [.25, 0, .27]], [[-.24, -.10, -.36], [.24, .52, -.22]], [[-.22, null, -.20], [.22, -.14, .22]]], moto: [[[-.13, -.10, -.34], [.13, 0, .22]], [[-.09, null, -.28], [.09, -.10, .20]]], bike: [[[-.075, -.05, -.17], [.075, 0, .08]], [[-.018, null, -.06], [.018, -.05, -.02]]] };
export class Seat {
  constructor(s) { this.s = s; this.at = ''; this.level = 0; this.mesh = null; const R = s.R; this.P = s.L.program('seat', CLOTH_V, SEAT_F); R.extra.shadow.unshift(c => this.bare(c)); R.extra.scene.unshift(c => this.draw(c)); }
  // measured once for each movement and body
  find(clip) {
    const { person: p } = this.s, key = clip + '|' + this.s.a.body + '|' + p.shape.joints[27 * 3 + 1]; if (key === this.at) return; this.at = key; const was = this.level; this.level = 0; this.mesh = null; this.box = null; const kind = KIND[clip];
    if (kind) { let low = 9, hip = null; const c = p.clip(clip).c; for (let i = 0; i <= 16; i++) { p.pose(clip, c.seconds * i / 16); for (const j of [1, 2, 7, 8]) low = Math.min(low, p.world[j][13] - p.shape.joints[j * 3 + 1]); const h = p.world[27]; if (!hip || h[13] < hip[1] - .004) hip = [h[12], h[13], h[14]]; } low += p.ground?.[this.s.a.body] ?? 0; this.level = Math.abs(low) > .05 ? low : 0; const k = p.shape.joints[27 * 3 + 1] / .84; this.build(BOXES[kind], [hip[0], hip[1] - .105 * k, hip[2] + { stool: .07, car: .09, moto: .03, bike: .03 }[kind]], kind === 'stool' ? 1 : k); }
    if (was !== this.level) { const y = this.level; this.s.R.resend(this.s.R.floor, new Float32Array([-9, y, 9, 9, y, 9, 9, y, -9, -9, y, -9]), new Float32Array([0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0])); }
  }
  build(boxes, o, k) {
    this.box = boxes[0].map(q => q.map((v, e) => o[e] + v * k)); // what cloth is kept out of (solid.js)
    const P = [], N = [], I = []; for (const [a, b] of boxes) { const lo = a.map((v, e) => v === null ? this.level : o[e] + v * k), hi = b.map((v, e) => o[e] + v * k); if (hi[1] - lo[1] < .005) continue; for (let f = 0; f < 6; f++) { const e = f >> 1, u = (e + 1) % 3, w = (e + 2) % 3, up = f & 1, n = P.length / 3; for (const [x, y] of [[0, 0], [1, 0], [1, 1], [0, 1]]) { const q = [0, 0, 0]; q[e] = up ? hi[e] : lo[e]; q[u] = x ? hi[u] : lo[u]; q[w] = y ? hi[w] : lo[w]; P.push(...q); const m = [0, 0, 0]; m[e] = up ? 1 : -1; N.push(...m); } I.push(n, n + 1, n + 2, n, n + 2, n + 3); } }
    const n = P.length / 3; if (n) this.mesh = this.s.R.sheet(new Float32Array(P), new Float32Array(N), new Float32Array(n * 2), new Uint32Array(I), new Uint8Array(n * 4), new Float32Array(n * 4));
  }
  get seen() { return this.mesh && this.s.view === 'body'; }
  put(P, more) { const { G, use } = this.s.L; use(P, more); G.bindVertexArray(this.mesh.vao); G.drawElements(G.TRIANGLES, this.mesh.count, G.UNSIGNED_INT, 0); }
  bare(c) { if (this.seen) this.put(this.s.R.P.clothBare, { ...c, uSkinned: 0, uLap: 0 }); }
  draw(c) { if (this.seen) this.put(this.P, { ...c, uSkinned: 0, uLap: 0, uCol: [.145, .15, .158] }); }
}
