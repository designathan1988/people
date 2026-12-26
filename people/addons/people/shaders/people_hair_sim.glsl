#[compute]
#version 450
// Hair as threads with weight, the same as studio/src/strand.js. Every guide is a chain of pieces that keep their length. It is pulled down by gravity, slowed by the air, stiff against
// bending away from its own waves, goes with the hair beside it, and lies on head, neck, shoulders, arms and clothes with friction. Nothing draws long hair to a shape made beforehand.
// After Müller, Kim and Chentanez, "Fast Simulation of Inextensible Hair and Fur" (2012). One run is half of a sixtieth of a second for all guides.
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

const int K = 20;
const int KIN = 6;
const float H = 1.0 / 120.0;
const float GRAVITY = 9.81 * H * H;
const float AIR = 1.0 - 9.0 * H;
const float RUB = 0.30;  // friction of hair on cloth and skin
const float BACK = 0.85; // how much of its swing a piece hands on to the one before it
const float FAST = 3.0 * H;
// Hair is a mass of threads that rub on each other. Part of the way of the head, or of the shoulder it lies on, it goes along; what is slower than STILL against that does not move
// at all, nothing is faster than SWING, and when the body is calm no faster than START.
const float ALONG = 0.21;
const float STILL = 0.030 * H;
const float SWING = 1.5 * H;
const float START = 0.24 * H;

layout(set = 0, binding = 0, std430) restrict readonly buffer Rest { vec4 rest[]; }; // its own shape on an upright head, length of the piece before
layout(set = 0, binding = 1, std430) restrict buffer Room { vec4 room[]; };          // x: how far from the head it keeps; y: the guide's length (first point); z: how closely it is pinned; w: how freely it hangs
layout(set = 0, binding = 2, std430) restrict buffer State { vec4 state[]; };        // two stretches of places now (w: how much it lies on the chest), two of places before
layout(set = 0, binding = 3, std430) restrict readonly buffer Begin { vec4 begin[]; }; // how the cut was measured, lying on somebody's shoulders
layout(set = 0, binding = 4, std430) restrict readonly buffer Kin { int kin[]; };
layout(set = 0, binding = 9, std430) restrict buffer Went { uvec2 went[]; };           // how far each point went by itself in the run before, thousandths
layout(set = 0, binding = 5, std140) uniform Person {
	mat4 head_from; // at the beginning of the frame and at its end, rest to person
	mat4 head_to;
	mat4 chest_from;
	mat4 chest_to;
	mat4 carried;   // what the person's own way through the world did to points kept in the person's space, a run
	vec4 head_box;  // lowest corner and the size of a cell
	vec4 worn_box;
	vec4 air;       // wind direction and strength
};
layout(set = 0, binding = 6, rgba32f) uniform restrict writeonly image2D result;
layout(set = 0, binding = 7) uniform sampler3D skull;
layout(set = 0, binding = 8) uniform sampler3D worn;
layout(push_constant, std430) uniform Run {
	float time; float firm; float form; float first; // form: how much stiffer than a single thread its curls make it
	float from; float to; float still; float guides; // the part of the frame; without swing
	float source; float last; float hurry; float spare;
};

float away(sampler3D f, vec4 box, vec3 p, out vec3 dir) {
	dir = vec3(0.0); vec3 n = vec3(textureSize(f, 0)), e = 1.0 / n, u = ((p - box.xyz) / box.w + 0.5) * e;
	if (any(lessThan(u, 0.5 * e)) || any(greaterThan(u, 1.0 - 0.5 * e))) return 9.0;
	float d = textureLod(f, u, 0.0).r; if (d > 0.03) return d;
	dir = normalize(vec3(textureLod(f, u + vec3(e.x, 0, 0), 0.0).r - textureLod(f, u - vec3(e.x, 0, 0), 0.0).r, textureLod(f, u + vec3(0, e.y, 0), 0.0).r - textureLod(f, u - vec3(0, e.y, 0), 0.0).r, textureLod(f, u + vec3(0, 0, e.z), 0.0).r - textureLod(f, u - vec3(0, 0, e.z), 0.0).r) + 1e-7);
	return d;
}

vec3 undo(mat4 m, vec3 p) { return transpose(mat3(m)) * (p - m[3].xyz); }

// Turns v as a is turned to b.
vec3 turned(vec3 v, vec3 a, vec3 b) { float c = dot(a, b); vec3 k = cross(a, b); return v * c + cross(k, v) + k * dot(k, v) / max(1.0 + c, 0.08); }

void main() {
	int g = int(gl_GlobalInvocationID.x), all = int(guides) * K, b = g * K; if (g >= int(guides)) return;
	int src = int(source) * all, dst = (1 - int(source)) * all; float len = room[b].y;
	if (first > 0.5) {
		for (int k = 0; k < K; k++) {
			vec4 p = head_to * vec4(begin[b + k].xyz, 1.0); state[b + k] = state[all + b + k] = state[2 * all + b + k] = state[3 * all + b + k] = vec4(p.xyz, 0.0); went[b + k] = uvec2(0u); imageStore(result, ivec2(k, g), vec4(p.xyz, k == 0 ? len : 1.0));
			vec3 dir; float d = clamp(away(skull, head_box, begin[b + k].xyz, dir), -0.004, 0.010) * (k < 2 ? 1.0 : 0.85); room[b + k].x = k > 3 && room[b + K - 1].z < 0.5 ? max(d, 0.002) : d;
		}
		return;
	}
	mat4 M = head_from * (1.0 - to) + head_to * to, M0 = head_from * (1.0 - from) + head_to * from, C = chest_from * (1.0 - to) + chest_to * to, C0 = chest_from * (1.0 - from) + chest_to * from;
	float w = smoothstep(9.0, 18.0, len) * (1.0 - min(1.0, firm * 2.5)); vec3 gust = air.xyz * air.w * (0.55 + 0.45 * sin(time * 1.7 + float(g) * 0.37) + 0.5 * sin(time * 5.1 + float(g) * 1.9)) * H * H;
	if (w <= 0.0) { for (int k = 0; k < K; k++) { vec4 p = M * vec4(rest[b + k].xyz, 1.0); state[2 * all + dst + b + k] = state[src + b + k]; state[dst + b + k] = vec4(p.xyz, 0.0); if (last > 0.5) imageStore(result, ivec2(k, g), vec4(p.xyz, k == 0 ? len : 1.0)); } return; } // short hair stands as it was cut
	mat4 headway = M * inverse(M0), chestway = C * inverse(C0); vec3 P[K], X[K], O[K], L[K], U[K], D[K]; float lies[K];
	for (int k = 0; k < K; k++) {
		vec3 a = (M * vec4(rest[b + k].xyz, 1.0)).xyz; L[k] = vec3(0.0); U[k] = D[k] = vec3(0.0); lies[k] = 0.0; if (k < 2) { P[k] = X[k] = O[k] = a; continue; }
		vec3 x = state[src + b + k].xyz, o = state[2 * all + src + b + k].xyz; x = mix(x, (carried * vec4(x, 1.0)).xyz, 0.6); o = mix(o, (carried * vec4(o, 1.0)).xyz, 0.6); X[k] = x; float h = float(k) / float(K - 1); lies[k] = state[src + b + k].w; D[k] = vec3(unpackHalf2x16(went[b + k].x), unpackHalf2x16(went[b + k].y).x) * 0.001;
		vec3 u = mix((headway * vec4(x, 1.0)).xyz, (chestway * vec4(x, 1.0)).xyz, lies[k]) - x; U[k] = u; vec3 v = u + mix(x - o - u, vec3(0.0), ALONG) * AIR;
		// with the hair beside it: at its pace, and neither far from it nor in its place
		if (w > 0.0) { vec3 s = vec3(0.0), c = vec3(0.0), here = state[src + b + k].xyz; float many = 0.0; for (int e = 0; e < KIN; e++) { int n = kin[g * KIN + e]; if (n < 0) continue; int j = n * K + k; vec3 q = state[src + j].xyz, d = q - here; float l = length(d) + 1e-6, r = max(0.004, distance(rest[b + k].xyz, rest[j].xyz)); if (r > 0.05) continue; /* a short hair is no neighbour of what a long one is by then */ float t = l > r * 4.0 + 0.03 ? 0.0 : l > r * 1.35 + 0.002 ? (l - r * 1.35 - 0.002) / l : l < min(r * 0.6, 0.006) ? (l - min(r * 0.6, 0.006)) / l : 0.0; many += 1.0; s += q - state[2 * all + src + j].xyz - v; c += d * t; } if (many > 0.0) v += s * 0.12 * w / many + c * min(0.22 * w / many, 0.0004 / max(length(c), 1e-9)); /* it leads, it does not shove */ }
		float speed = length(v); if (speed > FAST) v *= FAST / speed; vec3 n = x + v + gust * h - vec3(0.0, GRAVITY * room[b + k].w, 0.0);
		// short and firm hair, and what is pinned to the head, keeps its cut
		float keep = max(room[b + k].z * 0.5, (1.0 - w) * min(1.0, 0.30 * exp(-h * 4.5) + 0.012 + firm * firm * 0.9)); P[k] = mix(n, a, 1.0 - 1.0 - keep);
	}
	// a hair of 80 thousandths of a millimetre holds up about five centimetres of itself: how far each joint gives way under what hangs from it
	float bend[K]; float tip = 0.0; for (int k = K - 1; k > 0; k--) { float l = max(rest[b + k].w, 1e-4); tip += l; bend[k] = min(0.5, 9.81 / 57600.0 / l * 2.0 * 1.25e-4 * form / (tip * tip * l)); }
	for (int turn = 0; turn < 2; turn++) for (int k = 2; k < K; k++) {
		float l = rest[b + k].w; vec3 d = P[k] - P[k - 1];
		if (turn == 0) { // on from the piece before, bent as it is at rest; near the root it stands off as it grows
			vec3 a = mat3(M) * (rest[b + k - 1].xyz - rest[b + k - 2].xyz), r = mat3(M) * (rest[b + k].xyz - rest[b + k - 1].xyz); float s = float(k - 1) * l;
			d = mix(d, turned(r, normalize(a + 1e-9), normalize(P[k - 1] - P[k - 2] + 1e-9)), max(0.22, 0.5 * exp(-s / 0.018)) * (1.0 - w) + w * max(bend[k], 0.35 * exp(-s / 0.015)));
		}
		vec3 n = P[k - 1] + d * (l / max(length(d), 1e-7)); L[k] += n - P[k]; P[k] = n; O[k] = X[k];
	}
	// the piece behind drags on the one before it, or chains would swing as if they had no weight
	for (int k = 2; k < K - 1; k++) O[k] += BACK * L[k + 1];
	float along = 0.0;
	for (int turn = 0; turn < 3; turn++) { along = rest[b + 1].w; for (int k = 2; k < K; k++) {
		if (turn > 0) { vec3 d = P[k] - P[k - 1]; P[k] = P[k - 1] + d * (rest[b + k].w / max(length(d), 1e-7)); }
		along += rest[b + k].w;
		for (int f = 0; f < 2; f++) {
			mat4 m = f == 0 ? M : C, m0 = f == 0 ? M0 : C0; vec3 p = undo(m, P[k]), dir; float e = f == 0 ? room[b + k].x - away(skull, head_box, p, dir) : min(0.007, 0.0015 + 0.05 * along) - away(worn, worn_box, p, dir); if (f == 1 && turn == 0) lies[k] += ((e > -0.004 ? 1.0 : 0.0) - lies[k]) * 0.15; if (e <= 0.0) continue;
			e = min(e, 0.006); vec3 n = mat3(m) * dir; P[k] += n * e; // what begins deep inside comes out gently
			// friction, against the surface as it moves
			vec3 u = (m * vec4(p, 1.0)).xyz - (m0 * vec4(p, 1.0)).xyz, v = P[k] - O[k] - u; v -= n * dot(v, n); float q = length(v); O[k] = P[k] - u - v * (q > 0.0 ? max(0.0, 1.0 - RUB * min(e, 4.0 * GRAVITY) / q) : 0.0);
		}
	} }
	bool awake = false; float haste = 0.0;
	for (int k = 2; k < K; k++) { // still is still
		vec3 d = P[k] - X[k] - U[k], v = P[k] - O[k] - U[k]; float m = length(d), s = m < STILL ? 0.0 : m < 2.0 * STILL ? 2.0 * (m - STILL) / m : m > SWING ? SWING / m : 1.0; if (m > STILL) awake = true;
		if (dot(d, D[k]) < 0.0) s *= 0.2; // what turns back at every step is caught between two surfaces and trembles
		float gone = m * s, q = length(v); D[k] = d * s; P[k] = X[k] + U[k] + D[k]; O[k] = P[k] - U[k] - v * (q > 1e-9 && m > 1e-9 ? min(1.0, min(s, (gone + GRAVITY) / q)) : 0.0); // no more swing than it really made: a correction is no push
	}
	if (awake) {
		for (int k = 2; k < K; k++) { vec3 d = P[k] - P[k - 1]; float m = max(length(d), 1e-6), l = rest[b + k].w; d *= clamp(m, l * 0.85, l * 1.03) / m - 1.0; P[k] += d; O[k] += d; D[k] += d; haste = max(haste, length(P[k] - X[k] - U[k]) / (START + 1.2 * length(U[k]))); } // whatever happened, it is as long as it is
		if (haste > 1.0 && hurry < 0.5) for (int k = 2; k < K; k++) { vec3 at = X[k] + U[k], v = P[k] - O[k] - U[k]; P[k] = at + (P[k] - at) / haste; O[k] = P[k] - U[k] - v / haste; D[k] /= haste; } // a calm body has calm hair: the whole thread takes its new shape no faster than that
	}
	float whole = 0.0; for (int k = 1; k < K; k++) whole += rest[b + k].w; bool lost = !(distance(P[K - 1], P[0]) < whole * 1.2);
	if (lost) for (int k = 0; k < K; k++) { P[k] = O[k] = (M * vec4(rest[b + k].xyz, 1.0)).xyz; D[k] = vec3(0.0); } // a thread longer than itself is put back as it was cut
	for (int k = 0; k < K; k++) went[b + k] = uvec2(packHalf2x16(D[k].xy * 1000.0), packHalf2x16(vec2(D[k].z * 1000.0, 0.0)));
	for (int k = 0; k < K; k++) { state[dst + b + k] = vec4(P[k], lies[k]); state[2 * all + dst + b + k] = vec4(still > 0.5 ? P[k] : O[k], 0.0); if (last > 0.5) imageStore(result, ivec2(k, g), vec4(P[k], k == 0 ? len : 1.0)); }
}
