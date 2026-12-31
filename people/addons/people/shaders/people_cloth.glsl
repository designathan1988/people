#[compute]
#version 450
// Cloth over a solid body, the same as studio/src/cloth.js and solid.js: one method, no rule for any one pose. Extended position based dynamics in small steps; no point goes further from where the body carries it than its cut lets it, and none goes
// into the body, wherever that stands now, into the floor, into a seat, or into what is worn beneath it.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

const float CELL = 0.036, REACH = 0.036, SIDE = 0.000016, SUNK = 0.09; // how far a point of cloth looks; how far beside a place it may be and still lie over it (squared); how deep in the body it still knows its way out
const int MOST = 5, BUCKETS = 32768, STEPS = 4; // places a point may touch at once; small steps in a sixtieth of a second
const float H = 1.0 / 60.0 / float(STEPS), G = 9.8, SWIFT = 6.0, SOFT = 0.2, PULL = 0.0004;
const int PELVIS = 27;

// ---- one garment
struct Point {
	vec4 rest;        // place on the standing person; w: how free it is at least
	vec4 made;        // how much of its freedom it keeps; how much further it may go where it hangs before the legs; 1: goes with the body alone; its limb, counted from 1, 0: the trunk
	uvec4 worn;       // bones, two pairs of shares, how many threads
	uvec4 threads[2]; // neighbour in the low half, length in the high one; of a point that is sewn on (512 in worn.w) the first three are the corners of its face
	uvec4 faces[2];   // the other two corners of each face around it
};
layout(set = 0, binding = 0, std430) restrict readonly buffer Points { Point points[]; };
layout(set = 0, binding = 1, std430) restrict buffer State { vec4 state[]; }; // stretches of `count`: now, speed, before, one, two, aim, up, kept (free, far, firm, keep)
layout(set = 0, binding = 2, std430) restrict readonly buffer Which { uint which[]; }; // the point of each corner of the mesh
layout(set = 0, binding = 3, std430) restrict buffer Touch { vec4 touch[]; }; // for each point and place it touches: where (w: the point of the solid, -1: none), which way is out (w: 1 where it lies over it)
layout(set = 0, binding = 4, rgba32f) uniform restrict writeonly image2D place;
layout(set = 0, binding = 5, rgba16f) uniform restrict writeonly image2D outward;
// ---- the person who wears it, a solid
struct Skin { vec4 rest; vec4 way; uvec4 more; }; // w: its limb counted from 1; more: bones, two pairs of shares, where its faces begin in `ring`
layout(set = 1, binding = 0, std430) restrict readonly buffer Poses { vec4 pose[]; }; // three rows a bone, rest to person: a few moments one after the other
layout(set = 1, binding = 1, std140) uniform Person {
	vec4 air;   // wind, metres a second squared; time
	vec4 way;   // what the person's own way leaves behind in a step; the floor
	vec4 low;   // the seat, from
	vec4 high;  // and to; w: 1 if there is one
	vec4 turns[128]; // for each step: the moment before and the moment now, among the poses; how far below its place the seat is
};
layout(set = 1, binding = 2, std430) restrict readonly buffer Skins { Skin skin[]; };
layout(set = 1, binding = 3, std430) restrict readonly buffer Ring { uint ring[]; }; // the other two corners of every face round a point; 0xffffffff ends
layout(set = 1, binding = 4, std430) restrict buffer At { vec4 at[]; }; // where the solid stands now, first the skin, then the cloth worn beneath; w: its part: 0 the trunk, 1 to 8 the limbs, 9 the head, 10 cloth
layout(set = 1, binding = 5, std430) restrict buffer Out { vec4 away[]; };
layout(set = 1, binding = 6, std430) restrict buffer Head { int head[]; }; // the cells of space
layout(set = 1, binding = 7, std430) restrict buffer Next { int next[]; };
layout(push_constant, std430) uniform Run {
	int mode; int count; int from; int to; // stretches of `state`
	int first; int corners; int skins; int over; // points of the skin; 1: something is worn beneath this
	int step_; int ringed; // where the faces of the cloth begin in `ring`
};

vec4 row(float t, int b, int r) { int k = int(floor(t)); vec4 a = pose[k * 159 + b * 3 + r]; float f = t - float(k); return f > 0.0 ? mix(a, pose[(k + 1) * 159 + b * 3 + r], f) : a; }
int bone(uint four, int k) { return int((four >> (8 * k)) & 255u); }
vec4 shares(uint a, uint b) { return vec4(unpackUnorm2x16(a), unpackUnorm2x16(b)); }
void carry(float t, uint bones, vec4 s, out vec4 x, out vec4 y, out vec4 z) { x = y = z = vec4(0.0); for (int k = 0; k < 4; k++) if (s[k] > 0.0) { int b = bone(bones, k); x += s[k] * row(t, b, 0); y += s[k] * row(t, b, 1); z += s[k] * row(t, b, 2); } }
int bucket(ivec3 c) { return (c.x * 73856093 ^ c.y * 19349663 ^ c.z * 83492791) & (BUCKETS - 1); }
void put(int q, vec3 p, float part, vec3 n) { at[q] = vec4(p, part); away[q] = vec4(n, 0.0); next[q] = atomicExchange(head[bucket(ivec3(floor(p / CELL)))], q); }
float eased(float x) { return smoothstep(0.0, 1.0, x); }

// the faces round a point of the solid
int begin(int q) { return q < skins ? int(skin[q].more.w) : ringed + (q - skins) * 8; }
int end(int q) { return begin(q) + (q < skins ? 24 : 8); }
int base(int q) { return q < skins ? 0 : skins; }

// from a point over the surface, from point to point, to where it is nearest
int walk(int q, vec3 x) {
	vec3 d = x - at[q].xyz; float best = dot(d, d);
	for (int n = 0; n < 12; n++) { int to_ = q, o = base(q); for (int k = begin(q), e = end(q); k < e; k++) { uint f = ring[k]; if (f == 0xffffffffu) break; int c = int(f & 0xffffu) + o; d = x - at[c].xyz; float l = dot(d, d); if (l < best) { best = l; to_ = c; } } if (to_ == q) break; q = to_; }
	return q;
}
// The place nearest to x on the faces round a point, and the way out there. False: it lies beyond the edge of that part of the body, not over it, and another part is there.
bool nearest(int q, vec3 x, out vec3 c, out vec3 n) {
	vec3 o = at[q].xyz, p = x - o; float best = dot(p, p); vec2 s = vec2(0.0); int a = q, b = q, add = base(q);
	for (int k = begin(q), e = end(q); k < e; k++) {
		uint f = ring[k]; if (f == 0xffffffffu) break; int i = int(f & 0xffffu) + add, j = int(f >> 16) + add; vec3 u = at[i].xyz - o, v = at[j].xyz - o; float pu = dot(p, u), pv = dot(p, v); if (pu <= 0.0 && pv <= 0.0) continue;
		float uu = dot(u, u), vv = dot(v, v), uv = dot(u, v), det = uu * vv - uv * uv; if (det < 1e-14) continue; float g = (pu * vv - pv * uv) / det, h = (pv * uu - pu * uv) / det;
		if (g < 0.0) { g = 0.0; h = clamp(pv / vv, 0.0, 1.0); } else if (h < 0.0) { h = 0.0; g = clamp(pu / uu, 0.0, 1.0); } else if (g + h > 1.0) { h = clamp((uu - uv - pu + pv) / (uu + vv - 2.0 * uv), 0.0, 1.0); g = 1.0 - h; }
		vec3 d = p - u * g - v * h; float l = dot(d, d); if (l < best) { best = l; s = vec2(g, h); a = i; b = j; }
	}
	float r = 1.0 - s.x - s.y; c = r * o + s.x * at[a].xyz + s.y * at[b].xyz; n = normalize(r * away[q].xyz + s.x * away[a].xyz + s.y * away[b].xyz + 1e-12); float d = dot(x - c, n); return best - d * d <= SIDE + best * 0.25;
}
// What a point touches: the nearest place of every part of the body that is within reach (in a bent elbow, between thighs, on a lap there are several), and of the cloth worn beneath. The part it is worn on comes last: where a body goes through
// itself that has the last word. A point that finds nothing of the part it is worn on, since it was carried in deeper than it looks, goes on over the skin from the place it knew (kept as -2 less that place while it is of no use).
void search(int i, vec3 x) {
	float best[11]; int who[11]; for (int k = 0; k < 11; k++) { best[k] = REACH * REACH; who[k] = -1; } int own = int(points[i].made.w); ivec3 c = ivec3(floor(x / CELL));
	if (points[i].made.z < 0.5) for (int k = -1; k <= 1; k++) for (int j = -1; j <= 1; j++) for (int h = -1; h <= 1; h++) for (int q = head[bucket(c + ivec3(h, j, k))]; q >= 0; q = next[q]) { vec4 p = at[q]; int part = int(p.w); if (part == 10 && over == 0) continue; vec3 d = x - p.xyz; float l = dot(d, d); if (l < best[part]) { best[part] = l; who[part] = q; } }
	int mine = who[own], cloth = who[10], knew = int(touch[(i * MOST + MOST - 1) * 2].w); if (mine < 0 && knew != -1) { int q = walk(knew < -1 ? -2 - knew : knew, x); vec3 p, n; bool on = nearest(q, x, p, n); float deep = dot(p - x, n); mine = on && deep > 0.0 && deep < SUNK ? q : -2 - q; } who[own] = -1; int to_[MOST]; for (int m = 0; m < MOST - 2; m++) { int w = -1; for (int q = 0; q < 10; q++) if (who[q] >= 0 && (w < 0 || best[q] < best[w])) w = q; to_[m] = w < 0 ? -1 : who[w]; if (w >= 0) who[w] = -1; } to_[MOST - 2] = cloth; to_[MOST - 1] = mine;
	for (int m = 0; m < MOST; m++) { int o = (i * MOST + m) * 2; vec3 p = vec3(0.0), n = vec3(0.0); bool on = to_[m] >= 0 && nearest(to_[m], x, p, n); touch[o] = vec4(p, float(to_[m])); touch[o + 1] = vec4(n, on ? 1.0 : 0.0); }
}
// the same, where the cloth has moved on a little
void again(int i, vec3 x) { for (int m = 0; m < MOST; m++) { int o = (i * MOST + m) * 2, q = int(touch[o].w); if (q < 0) continue; q = walk(q, x); vec3 p, n; bool on = nearest(q, x, p, n); touch[o] = vec4(p, float(q)); touch[o + 1] = vec4(n, on ? 1.0 : 0.0); } }
// Out of all it touches. Cloth stays between the body it is worn on and an arm or a hand that touches it: where the nearest way out leads over the hand, it is pressed against the body instead.
vec3 outside(int i, vec3 x, float keep) {
	int own = (i * MOST + MOST - 1) * 2; for (int m = 0; m < MOST; m++) {
		int o = (i * MOST + m) * 2; vec4 n = touch[o + 1]; if (n.w < 0.5) continue; float e = (m == MOST - 2 ? 0.003 : keep) - dot(x - touch[o].xyz, n.xyz); if (e <= 0.0) continue; int part = m < MOST - 2 ? int(at[int(touch[o].w)].w) : 0;
		if (part > 4 && part < 9 && part != int(points[i].made.w) && touch[own + 1].w > 0.5 && dot(n.xyz, touch[own + 1].xyz) > 0.2) { x -= touch[own + 1].xyz * max(0.0, dot(x - touch[own].xyz, touch[own + 1].xyz) - keep); continue; } x += n.xyz * e;
	} return x;
}
// out of floor and seat, the nearest way, not downwards
vec3 boxed(vec3 x) {
	x.y = max(x.y, way.w + 0.004); if (high.w < 0.5 || turns[step_].z >= 1.0) return x; vec3 a = low.xyz, b = high.xyz; a.y -= 0.1 + turns[step_].z * 0.5; b.y -= turns[step_].z * 0.5; if (any(lessThanEqual(x, a)) || any(greaterThanEqual(x, b))) return x;
	float best = (b.y - x.y) * 0.3; vec3 to_ = vec3(x.x, b.y, x.z); if (x.x - a.x < best) { best = x.x - a.x; to_ = vec3(a.x, x.yz); } if (b.x - x.x < best) { best = b.x - x.x; to_ = vec3(b.x, x.yz); } if (x.z - a.z < best) { best = x.z - a.z; to_ = vec3(x.xy, a.z); } if (b.z - x.z < best) to_ = vec3(x.xy, b.z); return to_;
}

// where a point stands: what is sewn on goes with its face, beside it as it was when the garment was made
mat4x3 frame(vec3 a, vec3 b, vec3 c) { vec3 x = normalize(b - a + 1e-12), z = normalize(cross(b - a, c - a) + 1e-14); return mat4x3(x, cross(z, x), z, (a + b + c) / 3.0); }
vec3 seat(int i) {
	if ((points[i].worn.w & 512u) == 0u) return state[i].xyz; ivec3 t = ivec3(points[i].threads[0].xyz); mat4x3 a = frame(points[t.x].rest.xyz, points[t.y].rest.xyz, points[t.z].rest.xyz), b = frame(state[t.x].xyz, state[t.y].xyz, state[t.z].xyz); return b * vec4((points[i].rest.xyz - a[3]) * mat3(a), 1.0);
}

// a small step begins: weight and wind; its shape already bears its weight as it stood, only what has turned since pulls
void push(int i, vec3 x, vec3 v, vec4 kept, vec3 rest) {
	v += ((state[count * 6 + i].xyz - vec3(0.0, 1.0, 0.0)) * G + air.xyz * (0.5 + 0.5 * sin(air.w * 2.1 + rest.x * 9.0) + 0.4 * sin(air.w * 5.3 + rest.y * 13.0))) * kept.x * H; float l = length(v); if (l > SWIFT) v *= SWIFT / l; state[count * 2 + i] = vec4(x, 0.0); state[to * count + i] = vec4(x + v * H, 0.0);
}

void main() {
	int i = int(gl_GlobalInvocationID.x);
	if (mode == 0) { if (i < BUCKETS) head[i] = -1; return; }
	if (mode == 1) { // the skin as it stands now
		if (i >= skins) return; Skin p = skin[i]; vec4 x, y, z; carry(turns[step_].y, p.more.x, shares(p.more.y, p.more.z), x, y, z); vec4 r = vec4(p.rest.xyz, 1.0); put(i, vec3(dot(x, r), dot(y, r), dot(z, r)), p.rest.w, vec3(dot(x.xyz, p.way.xyz), dot(y.xyz, p.way.xyz), dot(z.xyz, p.way.xyz))); return;
	}
	if (mode == 15) { // the picture the mesh reads: places and ways out
		if (i >= corners) return; int p = int(which[i]); vec3 x = seat(p), n = vec3(0.0); for (int f = 0; f < 8; f++) { uint t = points[p].faces[f / 4][f % 4]; if (t == 0xffffffffu) break; n += cross(seat(int(t & 0xffffu)) - x, seat(int(t >> 16)) - x); }
		ivec2 to_ = ivec2(i % 128, i / 128); imageStore(place, to_, vec4(x, 1.0)); imageStore(outward, to_, vec4(normalize(n + 1e-12), 0.0)); return;
	}
	if (i >= count) return;
	Point p = points[i]; vec4 kept = state[count * 7 + i]; vec3 x = state[from * count + i].xyz; int n = int(p.worn.w & 255u), bend = (p.worn.w & 256u) != 0u ? 2 : n; // an open edge bends along itself: its two neighbours there come first
	if (mode == 2) { // how far it is made to stand off the skin: what is worn close goes with the body, what hangs is free
		touch[(i * MOST + MOST - 1) * 2].w = -1.0; search(i, p.rest.xyz); float far = 9.0, gap = REACH; for (int m = 0; m < MOST; m++) { int o = (i * MOST + m) * 2; if (touch[o + 1].w < 0.5) continue; vec3 d = p.rest.xyz - touch[o].xyz; float l = dot(d, d); if (l < far) { far = l; gap = dot(d, touch[o + 1].xyz); } }
		state[count * 7 + i] = vec4(0.0, 0.0, 0.0, gap); state[to * count + i] = vec4(max(eased((gap - 0.006) / 0.034), p.rest.w)); return;
	}
	if (mode == 3 || mode == 11) { // evened from thread to thread: how free it is; how far it has to come out
		vec4 sum = vec4(0.0); if (mode == 11) n = bend; for (int k = 0; k < n; k++) sum += state[from * count + int(p.threads[k / 4][k % 4] & 0xffffu)]; state[to * count + i] = n > 0 ? mix(state[from * count + i], sum / float(n), 0.5) : state[from * count + i]; return;
	}
	if (mode == 4) { float span = 0.0; for (int k = 0; k < n; k++) span = max(span, unpackHalf2x16(p.threads[k / 4][k % 4] >> 16).x); // a long thread is a chord: over a round thigh its middle lies deeper than its ends
		float f = p.made.z > 0.5 ? 0.0 : x.x * p.made.x, k = 1.0 - 0.945 * f; state[count * 7 + i] = vec4(f, f * (0.10 + 0.9 * p.made.y), 1.0 - pow(1.0 - min(0.9999, k * k), 1.0 / float(STEPS)), p.made.z > 0.5 ? -1.0 : max(clamp(kept.w * 0.5, 0.001, 0.003), min(0.005, span * span * 2.0))); return; }
	if (mode == 5) { // where the body carries it now, and what was upwards on the standing person; what the hips did takes it along by four fifths; what it touches
		vec4 a, b, c; carry(turns[step_].y, p.worn.x, shares(p.worn.y, p.worn.z), a, b, c); vec4 r = vec4(p.rest.xyz, 1.0); vec3 aim = vec3(dot(a, r), dot(b, r), dot(c, r)), now = aim, v = vec3(0.0); state[count * 5 + i] = vec4(aim, 0.0); state[count * 6 + i] = vec4(a.y, b.y, c.y, 0.0);
		if (first == 0) {
			float t = turns[step_].x, u = turns[step_].y; now = state[i].xyz; v = state[count + i].xyz; vec3 w = now - vec3(row(t, PELVIS, 0).w, row(t, PELVIS, 1).w, row(t, PELVIS, 2).w); mat3 back = inverse(transpose(mat3(row(t, PELVIS, 0).xyz, row(t, PELVIS, 1).xyz, row(t, PELVIS, 2).xyz))); vec4 q = vec4(back * w, 1.0);
			now = mix(now, vec3(dot(row(u, PELVIS, 0), q), dot(row(u, PELVIS, 1), q), dot(row(u, PELVIS, 2), q)) + way.xyz, 0.8);
		}
		search(i, now); push(i, now, v, kept, p.rest.xyz); return;
	}
	if (mode == 8) { // threads do not stretch; that they are pushed together they do not resist
		vec3 sum = vec3(0.0); float fa = kept.x + 0.02, many = 0.0; for (int k = 0; k < n; k++) { uint t = p.threads[k / 4][k % 4]; int o = int(t & 0xffffu); vec3 d = state[from * count + o].xyz - x; float l = dot(d, d), r = unpackHalf2x16(t >> 16).x; if (l <= r * r) continue; many += 1.0; sum += d * (1.0 - r / sqrt(l)) * fa / (fa + state[count * 7 + o].x + 0.02); }
		if (many > 0.0) x += sum / many * 1.5; if (first == 1) { vec3 d = state[count * 5 + i].xyz - x; float l = length(d) + 1e-9; x += d * max(min(kept.z, PULL / l), 1.0 - kept.y / l); } state[to * count + i] = vec4(x, 0.0); return;
	}
	if (mode == 9) { // cloth resists being bent: how far it is from where the body carries it changes evenly from thread to thread
		vec3 aim = state[count * 5 + i].xyz, sum = vec3(0.0); for (int k = 0; k < bend; k++) { int o = int(p.threads[k / 4][k % 4] & 0xffffu); sum += state[from * count + o].xyz - state[count * 5 + o].xyz; } if (bend > 0) x = aim + mix(x - aim, sum / float(bend), SOFT);
		if (first == 1) { state[to * count + i] = vec4(x, 0.0); search(i, x); state[count + i] = vec4(outside(i, x, kept.w) - x, 0.0); return; } // the last small step: what the body pushes out takes the cloth round it along
		x = outside(i, boxed(x), kept.w); push(i, x, (x - state[count * 2 + i].xyz) / H * 0.992, kept, p.rest.xyz); return;
	}
	if (mode == 12) { x = state[count * 3 + i].xyz + x; again(i, x); x = outside(i, boxed(x), kept.w); state[count + i] = vec4((x - state[count * 2 + i].xyz) / H * 0.992, 0.0); state[i] = vec4(x, 0.0); return; } // the last word
	if (mode == 14) { x = seat(i); vec3 m = vec3(0.0); for (int f = 0; f < 8; f++) { uint t = p.faces[f / 4][f % 4]; if (t == 0xffffffffu) break; m += cross(seat(int(t & 0xffffu)) - x, seat(int(t >> 16)) - x); } put(skins + i, x, 10.0, normalize(m + 1e-12)); } // solid for what is worn over it
}
