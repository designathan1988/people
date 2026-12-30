#[compute]
#version 450
// Cloth with weight, the same as studio/src/drape.js: every point is drawn to where the body carries it, firmly where the garment is worn close and hardly where it hangs free,
// keeps the length of its threads, and is held outside the skin beneath it, the legs and the arms. One step is one sixtieth of a second.
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

struct Point {
	vec4 rest;    // place on the standing person; w: how free it hangs
	vec4 skin;    // the skin beneath it; w: how near the cloth may come
	vec4 way;     // out of that skin; w: how much legs and way out of the body matter here
	uvec4 worn;   // bones and shares: of the cloth, then of the skin
	uvec4 more;   // two more shares; its limb; how many threads, above them how much of a coat's hem lies on the left thigh when it lies on a lap (1 to 255, 0: no hem), above that a half: how far a top's small folds stand out
	uvec4 apart;  // how far from each limb it was, eight halves
	uvec4 threads[2]; // neighbour in the low half, length in the high one
	uvec4 faces[2];   // the other two corners of each face around it
	vec4 pit;         // how far it goes under a lowered arm, where spare cloth would stand off
};
layout(set = 0, binding = 0, std430) restrict readonly buffer Points { Point points[]; };
layout(set = 0, binding = 1, std430) restrict buffer State { vec4 state[]; }; // now, before, one, two, aim (w: how much it lies on a lap): a stretch of `count` each
layout(set = 0, binding = 2, std430) restrict readonly buffer Which { uint which[]; }; // the point of each corner of the mesh
layout(set = 0, binding = 3, std140) uniform Person {
	vec4 bones[159];   // three rows a bone, rest to person
	vec4 limbs[16];    // both ends of the eight limbs: thigh, shin, thigh, shin, upper arm, forearm, upper arm, forearm
	vec4 girth[10];    // five thicknesses along each
	vec4 legs[6];
	vec4 leg_radius[3];
	mat4 hop;          // what the hips and the person's own way did since the step before
	vec4 fall;         // from where a skirt leaves the legs, and to where; the pelvis' depth; height of the hips
	vec4 kind;         // skirt (-1: a top over trousers), top (2: one that lies on a lap, 2.4: a jacket), clearance of the legs, wind
	vec4 air;          // wind direction, time
	vec4 hands[42];    // of each: the wrist, then three joints and the tip of every finger; w: how thick
};
layout(set = 0, binding = 4, rgba32f) uniform restrict writeonly image2D place;
layout(set = 0, binding = 5, rgba16f) uniform restrict writeonly image2D outward;
layout(push_constant, std430) uniform Run {
	int mode; int count; int from; int to; // stretches of `state`
	int first; int corners; float knee; float high; // how high the lap is above the thighs' lines, with what is worn there
};

vec3 carried(int b, vec3 v) { return vec3(dot(bones[b * 3], vec4(v, 1.0)), dot(bones[b * 3 + 1], vec4(v, 1.0)), dot(bones[b * 3 + 2], vec4(v, 1.0))); }
vec3 turned(int b, vec3 v) { return vec3(dot(bones[b * 3].xyz, v), dot(bones[b * 3 + 1].xyz, v), dot(bones[b * 3 + 2].xyz, v)); }
int bone(uint four, int k) { return int((four >> (8 * k)) & 255u); }
vec4 shares(uint a, uint b) { return vec4(unpackUnorm2x16(a), unpackUnorm2x16(b)); }
bool over() { return kind.x < -0.5; }
float radius(int i) { return leg_radius[i / 4][i % 4]; }

float past(vec3 p, vec3 e, float lap) {
	float s = -1.0;
	for (int g = 0; g < 2; g++) for (int k = 0; k < 2; k++) {
		vec3 a = legs[g * 3 + k].xyz, d = legs[g * 3 + k + 1].xyz - a, w = p - a;
		float dd = dot(d, d), de = dot(d, e), u = clamp((dot(d, w) - de * dot(e, w)) / max(dd - de * de, 1e-5), 0.0, 1.0);
		float across = 1.0 - (k == 0 ? smoothstep(0.45, 0.90, abs(de) / sqrt(dd)) : smoothstep(0.72, 0.88, abs(de) / sqrt(dd)));
		for (int i = 0; i < 3; i++) {
			float t = u * 4.0, j = min(floor(t), 3.0); int o = k * 4 + int(j);
			float r = mix(radius(o), radius(o + 1), t - j) + lap; vec3 q = w - u * d;
			float c = -dot(e, q), m = sqrt(max(dot(q, q) - c * c, 0.0)), x = c + (m < r * 0.7071 ? sqrt(r * r - m * m) : r * 1.41421 - m);
			if (m < r * 2.4) s = max(s, mix(-0.05, x, across));
			u = clamp(dot(w + x * e, d) / dd, 0.0, 1.0);
		}
	}
	return s;
}

// How far the thighs are raised as on a seat; what of a garment then lies on them (its front, below the hips), and how loosely: nothing holds its middle up in the air.
float raised() { return 1.0 - smoothstep(0.35, 0.85, (bones[43 * 3 + 1].y + bones[44 * 3 + 1].y) * 0.5); }
float grip(int i) { return float((points[i].more.z >> 8) & 255u) / 255.0; }
// Knees above the hips: there its weight would draw the hem of a top down between the thighs.
float soft() { return raised() * (kind.x > 0.5 ? 1.0 : smoothstep(-0.45, -0.10, (bones[43 * 3 + 1].y + bones[44 * 3 + 1].y) * 0.5)); }
float loose(int i) { return mix(points[i].rest.w, 1.0, 0.9 * soft() * grip(i)); }

// The lower part of a top gives way to the thighs straight out from the hips: the skin of a groin looks at the other leg and would bunch it in the middle.
float lower(int i) { int own = int(points[i].more.z & 255u) - 1; return kind.y > 0.5 && own < 4 ? smoothstep(-0.06, 0.02, fall.w - points[i].rest.y) : 0.0; }

// Round the hips a top is evened against what the hips do, not against where bones carry each point: four bones a point are too few there, and what one point has to leave out its neighbour has. On a lap it lies on the thighs.
float belt(int i) { int own = int(points[i].more.z & 255u) - 1; float down = fall.w - points[i].rest.y; return own >= 4 ? 0.0 : (kind.y > 0.5 ? 1.0 : kind.x > 0.5 ? 1.0 - smoothstep(0.02, 0.14, down) : 0.0) * smoothstep(-0.22, -0.10, down) * (1.0 - raised()); } // what hangs from the waist swings with the legs from the hips down
vec3 even(int i) { vec3 aim = state[count * 4 + i].xyz; float w = belt(i); return w > 0.0 ? mix(aim, carried(27, points[i].rest.xyz), w) : aim; }

// The lap of who sits: a top goes with the trunk alone, and what of its front would sink into the lap lies on it, as far along the thighs as it hung below the crease. The same as lay, lap, laid and above in drape.js.
struct Thigh { vec3 h, d, n, a; float rise, side; }; // rise: how far it rises over level (5 to 25 degrees); side: half its breadth
Thigh thigh(int g) { Thigh t; t.h = limbs[g * 4].xyz; t.d = normalize(limbs[g * 4 + 1].xyz - t.h); t.n = normalize(vec3(-t.d.y * t.d.x, 1.0 - t.d.y * t.d.y, -t.d.y * t.d.z) + 1e-9); t.a = cross(t.d, t.n) * (g == 0 ? -1.0 : 1.0); t.rise = smoothstep(0.09, 0.42, t.d.y); t.side = radius(1) * (high > radius(1) ? 1.0 : 0.78); return t; }
float eased(float x) { return smoothstep(0.0, 1.0, x); }
float lap(Thigh t, vec3 w) { float o = dot(w, t.a), wide = radius(1); return (high - wide * 0.08 * eased((dot(w, t.d) - 0.05) / 0.09)) * sqrt(max(0.0, 1.0 - pow(max(0.0, o) / (t.side * 1.08), 2.0))) * (1.0 - 0.30 * eased((-o - wide * 0.35) / wide)); }
float left_of(int i) { return eased((points[i].rest.x / fall.w * 0.84 + 0.05) / 0.10); }
float lift(int i) { return unpackHalf2x16(points[i].more.w >> 16).x; }
float tucked(int i) { return 0.025 * eased((fall.w - 0.02 - points[i].rest.y) / 0.07); }
// Only what hangs in front of who stands lies on it. Where a thigh rises (car seats, saddles) nothing slides along it: the front comes down on it straight and its hem ends in the crease, a little under what lies above it. Beside the thigh there is no lap, there it falls to the seat; a jacket's stiff skirt lies further out before it does.
float laid(int i, inout vec3 v) { // how much of it lies on the lap
	vec3 up = vec3(bones[27 * 3].y, bones[27 * 3 + 1].y, bones[27 * 3 + 2].y), add = vec3(0.0); float on = 0.0, front = 0.0, left = left_of(i), sat = raised();
	for (int g = 0; g < 2; g++) { float s = g == 0 ? left : 1.0 - left; if (s < 0.01) continue; Thigh t = thigh(g); vec3 w = v - t.h, u = mix(up, t.n, t.rise); float f = mix(eased((dot(w, t.d) - 0.005) / 0.075), 1.0, t.rise) * eased((points[i].rest.z - fall.z + 0.02) / 0.07) * (1.0 - eased((dot(w, t.a) - t.side * (kind.y > 2.2 ? 0.85 : 0.45)) / (t.side * 0.45))), e = (lap(t, w) + lift(i) - tucked(i) * t.rise - dot(w, t.n)) / max(0.4, dot(u, t.n)), q = 0.5 * (e + sqrt(e * e + 0.0003)) * f * s * sat; front += f * s; on += eased(e / 0.02) * f * s; add += q * (u + t.d * (1.0 - t.rise)); }
	v += add; float down = (bones[43 * 3 + 1].y + bones[44 * 3 + 1].y) * 0.5, deep = carried(27, vec3(0.0, fall.w, fall.z)).y - 0.100 * fall.w / 0.84 - v.y;
	if (deep > 0.0) { vec2 ahead = thigh(0).d.xz + thigh(1).d.xz; ahead /= max(length(ahead), 1e-6); float q = deep * sat * smoothstep(-0.45, -0.10, down); v.y += q; v.xz += ahead * q * 0.7 * (1.0 - front); } // the tail is sat on
	return on * sat;
}
vec3 above(int i, vec3 v, float held, inout bool hit) { float left = left_of(i); for (int g = 0; g < 2; g++) { float s = g == 0 ? left : 1.0 - left; if (s < 0.01) continue; Thigh t = thigh(g); vec3 w = v - t.h; float e = (lap(t, w) + lift(i) - tucked(i) * t.rise - dot(w, t.n)) * s * held; if (e > 0.0) { v += t.n * e; hit = true; } } return v; }

// Hands press what lies on a lap down: beneath the lower side of every finger, within its breadth and a little more; a skirt, tight over both thighs, gives way farther round. What of a top hangs before the belly goes back to it instead. The same as pressed in drape.js.
vec3 pressed(int i, vec3 v, float on, float round_) {
	float sat = raised(); if (sat <= 0.0) return v; bool lies_ = kind.y > 1.5; int own = int(points[i].more.z & 255u) - 1; vec3 rest = points[i].rest.xyz;
	float k = lies_ ? (own < 4 ? sat * eased((fall.w + 0.16 - rest.y) / 0.05) * eased((rest.z - fall.z - 0.02) / 0.05) : 0.0) : eased(grip(i) * soft() / 0.5); if (k <= 0.0) return v;
	float lies = lies_ ? eased(on / 0.35) : 1.0, under = kind.y > 0.5 ? 0.001 : 0.004; vec3 straight = turned(27, normalize(vec3(rest.x * 0.6, 0.0, rest.z - fall.z) + 1e-9));
	for (int h = 0; h < 2; h++) {
		int o = h * 21; vec3 c = v - hands[o + 5].xyz; if (dot(c, c) > 0.0225) continue; vec3 n = normalize(mix(straight, thigh(h).n, lies)); float most = 0.0;
		for (int s = 0; s < 20; s++) {
			int b = o + 1 + s, a = (s & 3) != 0 ? b - 1 : o; vec3 u = hands[b].xyz - hands[a].xyz, w = v - hands[a].xyz; float un = dot(u, n), wn = dot(w, n); u -= n * un; w -= n * wn;
			float t = clamp(dot(u, w) / max(dot(u, u), 1e-8), 0.0, 1.0), r = mix(hands[a].w, hands[b].w, t), away = length(w - u * t) - r, deep = wn - un * t + r + under;
			if (away <= round_ && deep > 0.0) most = max(most, deep * (1.0 - eased(away / round_)) * (1.0 - eased((deep - 2.0 * r - 0.06) / 0.04)));
		}
		v -= n * most * k;
	}
	return v;
}
float near_hands() { return kind.y > 1.5 ? 0.022 : 0.01; }

// A cuff reaches past the wrist. When the hand bends there it pushes the cuff out, away from the middle of the forearm, instead of coming through it. The same as cuffed in drape.js.
vec3 cuffed(vec3 v, int g) {
	int o = g == 5 ? 0 : 21; vec3 w = v - hands[o].xyz; if (dot(w, w) > 0.0169) return v;
	vec3 a = limbs[g * 2].xyz, d = limbs[g * 2 + 1].xyz - a; float bent = eased((0.98 - dot(normalize(hands[o + 5].xyz - hands[o].xyz), normalize(d))) / 0.12); if (bent <= 0.0) return v;
	vec3 e = v - a - d * (dot(v - a, d) / dot(d, d)); float q = length(e); if (q < 0.004) return v; e /= q; float most = -0.05;
	for (int f = 0; f < 5; f++) {
		int b = o + 1 + f * 4; vec3 u = hands[b].xyz - hands[o].xyz; float uu = dot(u, u), ue = dot(u, e), t = clamp((dot(u, w) - ue * dot(e, w)) / max(uu - ue * ue, 1e-6), 0.0, 1.0);
		for (int k = 0; k < 2; k++) { float r = mix(hands[o].w, hands[b].w, t) * 1.2 + 0.010; vec3 y = w - u * t; float c = -dot(e, y), n = sqrt(max(dot(y, y) - c * c, 0.0)), s = c + (n < r * 0.7071 ? sqrt(r * r - n * n) : r * 1.41421 - n); if (n < r * 1.6) most = max(most, s); t = clamp(dot(w + e * s, u) / uu, 0.0, 1.0); }
	}
	return v + e * bent * 0.5 * (most + sqrt(most * most + 0.00002));
}

// A sleeve comes no nearer to the middle of its own arm than that is thick, or than it was when the arm was held out.
vec3 sleeved(int i, vec3 v, int g) {
	vec3 a = limbs[g * 2].xyz, b = limbs[g * 2 + 1].xyz - a; float t = clamp(dot(v - a, b) / dot(b, b), 0.0, 1.0); int n = min(3, int(t * 4.0)), o = g * 5 + n; vec3 d = v - a - b * t; float l = length(d);
	vec4 rest = vec4(unpackHalf2x16(points[i].apart.z), unpackHalf2x16(points[i].apart.w)); float r = min(mix(girth[o / 4][o % 4], girth[(o + 1) / 4][(o + 1) % 4], t * 4.0 - float(n)) + 0.004, rest[g - 4]); return l < r && l > 0.004 ? v + d * (r - l) / l * (g % 2 == 1 ? 1.0 : eased(t / 0.3)) : v; // from the shoulder on, not at once
}

// How far the arm on this point's side hangs down, from where garments are cut for it.
float hangs(int i) { int g = points[i].rest.x > 0.0 ? 0 : 1; vec3 d = normalize(limbs[g * 4 + 9].xyz - limbs[g * 4 + 8].xyz); int b = (51 + g) * 3; float from = -(bones[b].y * d.x + bones[b + 1].y * d.y + bones[b + 2].y * d.z), now = -dot(d, vec3(bones[126].y, bones[127].y, bones[128].y)); return clamp((now - from) / (0.90 - from), 0.0, 1.0); }
bool drawn(int i) { return int(points[i].more.z & 255u) < 5 && dot(abs(points[i].pit.xyz), vec3(1.0)) * hangs(i) > 0.004; } // drawn tight beside an armpit: the skin there says nothing

// Outside of legs and arms, and always outside the skin beneath.
vec3 outside(int i, vec3 x, out bool hit) {
	Point p = points[i]; int own = int(p.more.z & 255u) - 1; hit = false; bool skirt = kind.x > 0.5, top = kind.y > 0.5;
	vec4 near0 = vec4(unpackHalf2x16(p.apart.x), unpackHalf2x16(p.apart.y)), near1 = vec4(unpackHalf2x16(p.apart.z), unpackHalf2x16(p.apart.w));
	float sat = raised(), held = kind.y > 1.5 && sat > 0.0 ? state[count * 4 + i].w : 0.0, low = lower(i) * (1.0 - sat); vec3 straight = turned(27, normalize(vec3(p.rest.x * 0.6, 0.0, p.rest.z - fall.z) + 1e-9));
	for (int g = held > 0.6 ? 4 : 0; g < 8; g++) {
		if ((own == g && !top && !skirt) || (g >= 4 && (own >= 4 || loose(i) < 0.05)) || (g < 4 && (p.way.w < 0.5 || (!top && !skirt) || own >= 4 || fall.w + (over() ? 0.05 : 0.0) < p.rest.y))) continue;
		vec3 a = limbs[g * 2].xyz, b = limbs[g * 2 + 1].xyz - a, w = x - a; float t = clamp(dot(w, b) / dot(b, b), 0.0, 1.0); int n = min(3, int(t * 4.0)), o = g * 5 + n;
		float r = mix(girth[o / 4][o % 4], girth[(o + 1) / 4][(o + 1) % 4], t * 4.0 - float(n)) + (g < 4 ? kind.z : 0.004); r = min(r, g < 4 ? near0[g] : near1[g - 4]);
		vec3 d = w - b * t; float l = length(d) + 1e-6;
		if (l < r) { float e = (r - l) * (over() ? smoothstep(0.0, 0.12, fall.w + 0.05 - p.rest.y) : 1.0); /* not all at once: that would break the cloth over the hips */ x += g < 4 ? mix(d * e / l, straight * e / max(0.5, dot(d, straight) / l), low) : d * (r - l) / l * 0.6; hit = true; }
	}
	if (held > 0.02) x = above(i, x, held, hit);
	if (p.skin.w > -1.0 && held < 0.6 && !drawn(i)) {
		vec4 s = shares(p.more.x, p.more.y); vec3 q = vec3(0.0), n = vec3(0.0);
		for (int k = 0; k < 4; k++) { int b = bone(p.worn.w, k); q += s[k] * carried(b, p.skin.xyz); n += s[k] * turned(b, p.way.xyz); }
		float e = p.skin.w - dot(x - q, n) + (kind.y > 1.5 && p.rest.y < fall.w + 0.10 && own < 4 ? 0.008 * sat : 0.0);
		if (e > 0.0) { vec3 w = mix(n, straight, low); x += w * e / max(dot(n, w), low > 0.0 ? 0.5 : 0.3); hit = true; }
	}
	return pressed(i, x, held, near_hands());
}

void main() {
	int i = int(gl_GlobalInvocationID.x);
	if (mode == 4) { // the picture the mesh reads: places and ways out
		if (i >= corners) return;
		int p = int(which[i]); vec3 x = state[p].xyz, n = vec3(0.0);
		for (int f = 0; f < 8; f++) { uint t = points[p].faces[f / 4][f % 4]; if (t == 0xffffffffu) break; vec3 a = state[t & 0xffffu].xyz - x, b = state[t >> 16].xyz - x; n += cross(a, b); }
		ivec2 at = ivec2(i % 128, i / 128); imageStore(place, at, vec4(x, 1.0)); imageStore(outward, at, vec4(normalize(n + 1e-12), 0.0)); return;
	}
	if (i >= count) return;
	Point p = points[i]; float free = loose(i);
	if (mode == 0) {
		if (dot(p.pit, p.pit) > 0.0) p.rest.xyz += p.pit.xyz * hangs(i);
		float down = (bones[43 * 3 + 1].y + bones[44 * 3 + 1].y) * 0.5, sat = 1.0 - smoothstep(0.35, 0.85, down), lies = sat * (kind.x > 0.5 ? smoothstep(-0.18, 0.12, down) : 1.0); // where thighs rise a skirt is held on them, or it would slide to the hips; on a lap cloth lies by its weight, not as the thigh would carry it
		vec4 s = shares(p.worn.y, p.worn.z); uint side = (p.more.w >> 8) & 255u; bool lies_ = kind.y > 1.5 && sat > 0.0; int own = int(p.more.z & 255u) - 1;
		if (side > 0u && sat > 0.0) { float left = float(side - 1u) / 254.0, both = 0.0; for (int k = 0; k < 4; k++) { int b = bone(p.worn.x, k); if (b == 43 || b == 44) both += s[k]; } for (int k = 0; k < 4; k++) { int b = bone(p.worn.x, k); if (s[k] > 0.0 && (b == 43 || b == 44)) s[k] = both * mix(0.5, b == 43 ? left : 1.0 - left, sat); } } // a hem hangs between the thighs at a walk and lies on each of them on a lap
		float held = grip(i) * sat; if (held > 0.0) { float legs = 0.0, all = 0.0; for (int k = 0; k < 4; k++) { int b = bone(p.worn.x, k); all += s[k]; if (b == 43 || b == 44 || b == 3 || b == 4) legs += s[k]; } if (legs > 0.02) for (int k = 0; k < 4; k++) { int b = bone(p.worn.x, k); s[k] *= b == 43 || b == 44 || b == 3 || b == 4 ? (legs + (all - legs) * held) / legs : 1.0 - held; } } // on a lap the front goes with the thighs alone: half with the hips it would be too short there, and crumple
		vec3 aim = vec3(0.0), up = vec3(0.0), e = vec3(0.0);
		float fold = kind.y < 0.5 && kind.x > 0.5 ? sat * smoothstep(0.0, 1.0, (knee + 0.05 - p.rest.y) / 0.11) * (1.0 - smoothstep(0.0, 1.0, (p.rest.z - fall.z + 0.02) / 0.10)) : 0.0; // what reaches below the knees behind the legs bends there with them
		for (int k = 0; k < 4; k++) { int b = bone(p.worn.x, k); if (fold > 0.0 && (b == 43 || b == 44)) { float w = s[k] * fold; int shin = b - 40; aim += w * carried(shin, p.rest.xyz); up += w * vec3(bones[shin * 3].y, bones[shin * 3 + 1].y, bones[shin * 3 + 2].y); e += w * turned(shin, vec3(p.rest.x, 0.0, p.rest.z - fall.z)); s[k] -= w; } else if (lies_ && (b == 43 || b == 44 || b == 3 || b == 4)) { float w = s[k] * sat; aim += w * carried(27, p.rest.xyz); up += w * vec3(bones[27 * 3].y, bones[27 * 3 + 1].y, bones[27 * 3 + 2].y); s[k] -= w; } aim += s[k] * carried(b, p.rest.xyz); up += s[k] * vec3(bones[b * 3].y, bones[b * 3 + 1].y, bones[b * 3 + 2].y); e += s[k] * turned(b, vec3(p.rest.x, 0.0, p.rest.z - fall.z)); }
		if (kind.x > 0.5) { float on = smoothstep(fall.x, fall.y, p.rest.y) * p.way.w; if (on > 0.0) { e = normalize(e + 1e-9); float v = past(aim, e, kind.z); aim += e * on * 0.5 * (v + sqrt(v * v + 0.00012)); } }
		float on = lies_ && own < 4 ? laid(i, aim) : 0.0; aim = pressed(i, aim, on, lies_ ? 0.035 : 0.045); if (own > 3) aim = sleeved(i, aim, own); if (own == 5 || own == 7) aim = cuffed(aim, own); state[count * 4 + i] = vec4(aim, on);
		if (first == 1) { state[i] = state[count + i] = state[count * 2 + i] = vec4(aim, 0.0); return; }
		vec3 now = state[i].xyz, old = state[count + i].xyz; now = mix(now, (hop * vec4(now, 1.0)).xyz, 0.8); old = mix(old, (hop * vec4(old, 1.0)).xyz, 0.8);
		vec3 v = (now - old) * 0.965; float l = length(v); if (l > 0.03) v *= 0.03 / l;
		float lean = 9.8 / 3600.0 * free * (kind.x > 0.5 ? 0.45 + 0.55 * sat : 1.0), pull = 1.0 - (1.0 - (kind.x > 0.5 ? 0.09 : 0.055) * (1.0 - (lies_ ? 0.4 : 0.8) * lies)) * free;
		vec3 gust = air.xyz * kind.w * free * (0.5 + 0.5 * sin(air.w * 2.1 + p.rest.x * 9.0) + 0.4 * sin(air.w * 5.3 + p.rest.y * 13.0)) / 3600.0;
		vec3 x = now + v + (up * (1.0 - sat) - vec3(0.0, 1.0, 0.0)) * lean + gust; float ease_ = grip(i) * soft(); x += (aim - x) * pull * pull * (1.0 - 0.9 * ease_); x -= up * dot(x - aim, up) * 0.35 * ease_; // it falls on a thigh but does not slide along it
		state[count + i] = vec4(now, 0.0); state[count * 2 + i] = vec4(x, 0.0); return;
	}
	vec3 x = state[from * count + i].xyz; int n = int(p.more.w & 255u); bool hit;
	if (mode == 1) { // threads
		vec3 sum = vec3(0.0); float fa = free + 0.02, here = belt(i); // round the hips a thread lets itself be shortened: a trunk that bends would gather the cloth into dents finer than its faces
		for (int k = 0; k < n; k++) { uint t = p.threads[k / 4][k % 4]; int o = int(t & 0xffffu); vec3 d = state[from * count + o].xyz - x; float l = length(d) + 1e-6, s = (l - unpackHalf2x16(t >> 16).x) / l; sum += d * s * (s < 0.0 ? 0.45 * (1.0 - max(here, belt(o))) : 0.9) * fa / (fa + loose(o) + 0.02); }
		x = outside(i, x + sum / max(float(n), 1.0) * 1.7, hit); state[to * count + i] = vec4(x, 0.0);
	} else if (mode == 2) { // what it is away from where it is carried changes smoothly: folds, no crumples
		vec3 base = even(i), own = x - base, sum = vec3(0.0);
		for (int k = 0; k < n; k++) { int o = int(p.threads[k / 4][k % 4] & 0xffffu); sum += state[from * count + o].xyz - even(o); }
		state[to * count + i] = vec4(base + (n > 0 ? mix(own, sum / float(n), 0.6 * (first == 2 ? min(1.0, free * 7.0 + belt(i)) : first == 3 ? belt(i) : 1.0)) : own), 0.0);
	} else { // the last word: outside of everything, and where it is worn close exactly with the body
		vec3 y = outside(i, x, hit); vec3 aim = state[count * 4 + i].xyz; y = mix(aim, y, min(1.0, free * 7.0 + belt(i)));
		// whatever was drawn together: in the end cloth lies outside of the skin it is worn on, and what is turned in is turned in no deeper
		vec4 s = shares(p.more.x, p.more.y); vec3 q = vec3(0.0), m = vec3(0.0); for (int k = 0; k < 4; k++) { int b = bone(p.worn.w, k); q += s[k] * carried(b, p.skin.xyz); m += s[k] * turned(b, p.way.xyz); }
		m = normalize(m + 1e-9); float room = dot(p.rest.xyz - p.skin.xyz, p.way.xyz), most = room > 0.0 ? (over() && int(p.more.z & 255u) < 5 && p.rest.y < fall.w + 0.14 ? p.skin.w : min(0.0025, room * 0.5)) : room, deep = most - dot(y - q, m); if (deep > 0.0 && lower(i) * (1.0 - raised()) <= 0.5 && !(kind.y > 1.5 && raised() > 0.0 && state[count * 4 + i].w > 0.6) ) y += m * (raised() > 0.0 && int(p.more.z & 255u) < 5 ? min(deep, max(0.0, 0.024 - deep)) : deep); /* who sits: what hangs before the belly lies on the thighs, and the skin it hung over says nothing any more */ y = pressed(i, y, state[count * 4 + i].w, near_hands());
		if (hit) state[count + i].xyz = mix(state[count + i].xyz, y, 0.5);
		state[i] = vec4(y, 0.0);
	}
}
