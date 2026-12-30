#[compute]
#version 450
// Hair as elastic rods, the same as studio/src/rods.js and hair.js. After Jolt Physics' hair (Copyright 2026 Jorrit Rouwe, MIT licence, https://github.com/jrouwe/JoltPhysics, Jolt/Shaders/Hair*.hlsl), which
// follows Kugelstadt and Schoemer, "Position and Orientation Based Cosserat Rods" (2016): every guide is a chain of rods that keep their length, bend and twist, with a longest reach from the root, worked out in
// the head's own space, so what stands still is still. The haircut as it is combed is where weight and stiffness balance. All runs of a picture are made in one go; before it, a short pass takes the pace of
// the hair beside each point.
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

const int K = 20;
const int KIN = 6;
const float G = 9.81;
const float FELT = 0.3;
const float BORNE = 0.85; // of a lock that lies on the body so much of its weight is carried by the body, not by its own stiffness: it falls when the body goes from beneath it (the same in hair.js)
const float INERTIA = 10.0;
const float FRICTION = 0.30;
const float FAST = 4.0;
const float WHIRL = 50.0;

layout(set = 0, binding = 0, std430) restrict readonly buffer Rest { vec4 rest[]; };  // the haircut as it is combed, on an upright head
layout(set = 0, binding = 1, std430) restrict buffer Room { vec4 room[]; };           // x: how far from the head it keeps; y: the guide's length (first point), whether it is bound (second) or braided (third), combed by hand (fourth), how much of it the body carries (fifth), bone and share of the skin at its root (sixth to ninth); z: pinned; w: how firmly it lies where it lies on the head
layout(set = 0, binding = 2, std430) restrict buffer Place { vec4 place[]; };         // in the head's space
layout(set = 0, binding = 3, std430) restrict buffer Speed { vec4 speed[]; };
layout(set = 0, binding = 4, std430) restrict readonly buffer Kin { int kin[]; };
layout(set = 0, binding = 9, std430) restrict buffer Turn { vec4 turn[]; };           // the rods' frames
layout(set = 0, binding = 10, std430) restrict buffer Spin { vec4 spin[]; };
layout(set = 0, binding = 11, std430) restrict buffer Mean { vec4 mean[]; };          // the pace of the hair beside each point
layout(set = 0, binding = 5, std140) uniform Person {
	mat4 head;      // rest to person
	mat4 back;      // where the head came from, seen from where it is
	mat4 chest;     // rest to person, now and a picture before
	mat4 chest_was;
	mat4 tilt;      // from upright, turned as the head is turned, to the head's space
	mat4 undone;    // person to the head's space, a picture before
	vec4 head_box;  // lowest corner and the size of a cell
	vec4 worn_box;
	vec4 gust;      // what wind and a start or stop of the walk do to it, in the head's space: metres a second, each second
	vec4 kick;
};
layout(set = 0, binding = 6, rgba32f) uniform restrict writeonly image2D result;
layout(set = 0, binding = 7) uniform sampler3D skull;
layout(set = 0, binding = 8) uniform sampler3D worn;
layout(set = 0, binding = 12, std140) uniform Bones { vec4 bones[159]; };             // every bone, rest to person, by rows
layout(push_constant, std430) uniform Run {
	float pass; float firm; float dt; float runs;
	float guides; float first; float spare; float spare2;
};

float slope; // how much faster than the way itself the number grows there
float away(sampler3D f, vec4 box, vec3 p, out vec3 dir) {
	dir = vec3(0.0); slope = 1.0; vec3 n = vec3(textureSize(f, 0)), e = 1.0 / n, u = ((p - box.xyz) / box.w + 0.5) * e;
	if (any(lessThan(u, 0.5 * e)) || any(greaterThan(u, 1.0 - 0.5 * e))) return 9.0;
	float d = textureLod(f, u, 0.0).r; if (d > 0.04) return d;
	dir = vec3(textureLod(f, u + vec3(e.x, 0, 0), 0.0).r - textureLod(f, u - vec3(e.x, 0, 0), 0.0).r, textureLod(f, u + vec3(0, e.y, 0), 0.0).r - textureLod(f, u - vec3(0, e.y, 0), 0.0).r, textureLod(f, u + vec3(0, 0, e.z), 0.0).r - textureLod(f, u - vec3(0, 0, e.z), 0.0).r); slope = max(1.0, length(dir) / (2.0 * box.w)); dir = normalize(dir + 1e-7);
	return d;
}

vec3 undo(mat4 m, vec3 p) { return transpose(mat3(m)) * (p - m[3].xyz); }
vec4 mul(vec4 a, vec4 b) { return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
vec4 inv(vec4 q) { return vec4(-q.xyz, q.w); }
vec3 axis(vec4 q) { return vec3(2.0 * (q.x * q.z + q.w * q.y), 2.0 * (q.y * q.z - q.w * q.x), 1.0 - 2.0 * (q.x * q.x + q.y * q.y)); }
vec4 between(vec3 a, vec3 b) { float w = 1.0 + dot(a, b); return w < 1e-4 ? vec4(1.0, 0.0, 0.0, 0.0) : normalize(vec4(cross(a, b), w)); }

vec3 X[K], V[K], S[K], O[K], D0[K]; vec4 R[K], OR[K], B0[K]; float L[K], soft[K], far_[K]; bool pinned[K];

void pull(int k, float stretch) {
	float w0 = pinned[k] ? 0.0 : 1.0, w1 = pinned[k + 1] ? 0.0 : 1.0; if (w0 + w1 == 0.0) return; float m = min(w0, w1) / INERTIA, l = L[k];
	vec3 d = (X[k + 1] - X[k] - axis(R[k]) * l) / (w0 + w1 + 4.0 * m + stretch); X[k] += w0 * d; X[k + 1] -= w1 * d; if (m == 0.0) return;
	vec4 q = R[k]; R[k] = normalize(q + 2.0 * m / l * mul(vec4(d, 0.0), vec4(-q.y, q.x, -q.w, q.z)));
}

void bend(int k, float steep) {
	float w1 = pinned[k] || pinned[k + 1] ? 0.0 : 1.0 / (INERTIA * L[k] * L[k]), w2 = pinned[k + 1] && pinned[k + 2] ? 0.0 : 1.0 / (INERTIA * L[k + 1] * L[k + 1]); if (w1 + w2 == 0.0) return;
	vec4 a = R[k], b = R[k + 1], o = mul(inv(a), b), plus = o + B0[k], minus = o - B0[k], d = (dot(plus, plus) < dot(minus, minus) ? plus : minus) / (w1 + w2 + soft[k] * steep); d.w = 0.0;
	if (w1 > 0.0) R[k] = normalize(a + w1 * mul(b, d)); if (w2 > 0.0) R[k + 1] = normalize(b - w2 * mul(a, d));
}

// The skin of nape and temples goes with the neck as well as with the head, and every hair with the skin it grows from: else a head that leans back draws its nape over the short hair there. The same in hair.js.
vec3 slip(int b) {
	vec4 r = vec4(rest[b].xyz, 1.0); vec3 at = vec3(0.0); float sum = 0.0;
	for (int e = 0; e < 4; e++) { float q = room[b + 5 + e].y, s = fract(q); int o = int(q) * 3; if (s <= 0.0) continue; at += s * vec3(dot(bones[o], r), dot(bones[o + 1], r), dot(bones[o + 2], r)); sum += s; }
	return sum > 0.0 ? at / sum - (head * r).xyz : vec3(0.0);
}
float with(float own) { return exp(-max(0.0, own - 0.012) / 0.03); }

void main() {
	int g = int(gl_GlobalInvocationID.x), b = g * K; if (g >= int(guides)) return; float len = room[b].y, swing = smoothstep(9.0, 18.0, len) * (1.0 - min(1.0, firm * 2.5)); bool bound = room[b + 1].y > 0.5, braided = room[b + 2].y > 0.5;
	if (pass < 0.5) {
		for (int k = 2; k < K; k++) { vec3 s = vec3(0.0); float n = 0.0; for (int e = 0; e < KIN; e++) { int o = kin[g * KIN + e]; if (o < 0) continue; s += speed[o * K + k].xyz; n += 1.0; } mean[b + k] = vec4(n > 0.0 ? s / n : speed[b + k].xyz, 0.0); }
		return;
	}
	// the rods of the shape at rest: frames turned as little as possible from one to the next, and what each is turned against the one before
	vec4 Q = vec4(0.0); vec3 was = vec3(0.0, 0.0, 1.0); float whole = 0.0;
	for (int k = 0; k < K - 1; k++) {
		vec3 d = rest[b + k + 1].xyz - rest[b + k].xyz; float l = length(d); d = l > 1e-7 ? d / l : was; L[k] = max(l, 1e-4); D0[k] = d; vec4 q = k == 0 ? between(vec3(0.0, 0.0, 1.0), d) : normalize(mul(between(was, d), Q)); if (k > 0) B0[k - 1] = mul(inv(Q), q); Q = q; was = d; whole += L[k];
		if (first > 0.5) turn[b + k] = q;
	}
	vec3 gone = slip(b);
	if (first > 0.5) {
		float way = 0.0; for (int k = 0; k < K; k++) { vec3 dir, p = rest[b + k].xyz; place[b + k] = vec4(p, 1.0); speed[b + k] = spin[b + k] = mean[b + k] = vec4(0.0); float d = clamp(away(skull, head_box, p, dir), -0.004, 0.010) * (k < 2 ? 1.0 : 0.85); room[b + k].x = k > 3 && !bound ? max(d, 0.002) : d; room[b + k].w = (braided ? 0.03 : 0.006) * (1.0 - smoothstep(0.014, 0.032, away(skull, head_box, p, dir))); imageStore(result, ivec2(k, g), vec4((head * vec4(p, 1.0)).xyz + gone * with(way), k == 0 ? len : 1.0)); if (k < K - 1) way += L[k]; }
		// how much of its form is the body's doing and not the haircut's: it lies on shoulders, back or chest, and leans away from the plumb line further than it could by itself (leans in hair.js)
		vec3 a = rest[b + 8].xyz, e = rest[b + K - 1].xyz, dir; float near = 9.0; for (int k = 9; k < K; k++) near = min(near, away(worn, worn_box, rest[b + k].xyz, dir));
		room[b + 4].y = room[b + 3].y > 0.5 ? 0.0 : smoothstep(16.0, 26.0, len) * smoothstep(0.0, 0.015, 0.035 - near) * smoothstep(0.08, 0.30, length(e.xz - a.xz) / max(a.y - e.y, 0.04));
		turn[b + K - 1] = Q; return;
	}
	if (swing <= 0.0) { float way = 0.0; for (int k = 0; k < K; k++) { imageStore(result, ivec2(k, g), vec4((head * vec4(rest[b + k].xyz, 1.0)).xyz + gone * with(way), k == 0 ? len : 1.0)); if (k < K - 1) way += L[k]; } return; } // short hair stands as it was cut
	float hold = 1.0 - BORNE * room[b + 4].y; int many = int(runs); float h = dt / runs, damp = exp(-6.0 * h), pace = 1.0 - exp(-12.0 * dt), steep = 1.0 / (h * h), ease = h * 360.0, stretch = 1e-8 * steep; vec3 grav = -tilt[1].xyz * G, wind = gust.xyz * (0.5 + 0.4 * sin(gust.w * 1.7) + 0.3 * sin(gust.w * 4.3));
	vec3 side = vec3(0.0); vec4 surface[2 * K]; vec3 carried[2 * K]; float own = 0.0, limp = max(1e-4, pow(whole / float(K - 1), 2.0) / (4.0 * 1.25e-4 * G * (braided ? 40.0 : 3.0))); // a lock three times as stiff as a hair of 80 thousandths of a millimetre
	for (int k = 0; k < K; k++) {
		float f = float(k) / float(K - 1); pinned[k] = k < 2 || room[b + k].z > 0.5; soft[k] = limp; X[k] = place[b + k].xyz; V[k] = speed[b + k].xyz; R[k] = turn[b + k]; S[k] = spin[b + k].xyz; surface[k] = surface[K + k] = vec4(0.0); if (k > 0) own += L[k - 1]; far_[k] = own;
		if (pinned[k]) { X[k] = rest[b + k].xyz; V[k] = vec3(0.0); continue; }
		X[k] += ((back * vec4(X[k], 1.0)).xyz - X[k]) * f * FELT; V[k] += (mean[b + k].xyz - V[k]) * pace + kick.xyz * f * FELT; // how much of the way of the head is felt: nothing at the root, most at the tips (Jolt's WorldTransformInfluence); all of it whipped them up before the face at a run
		// what it can touch in this picture: which way is out, how far out it stays, how that moves
		vec3 dir, x = X[k]; float d = away(skull, head_box, x, dir), keep = room[b + k].x; if (d - keep < 0.02) surface[k] = vec4(dir, dot(dir, x) + (keep - d) / slope); carried[k] = carried[K + k] = vec3(0.0);
		vec3 u = undo(chest, (head * vec4(x, 1.0)).xyz); d = away(worn, worn_box, u, dir); keep = min(0.007, 0.0015 + 0.05 * own); if (d - keep < 0.02) { vec3 n = transpose(mat3(head)) * (mat3(chest) * dir); bool other = d < -0.004 && dot(n, side) < 0.0; if (other) n = side; else side = n; /* a hair leaves a body on the side where the hair above it lies */ surface[K + k] = vec4(n, dot(n, x) + (other ? 0.02 : (keep - d) / slope)); carried[K + k] = (x - (undone * (chest_was * vec4(u, 1.0))).xyz) / dt; }
	}
	for (int k = 1; k < K - 1; k++) D0[k] = mat3(tilt) * D0[k]; // which way each rod points where it is at rest
	for (int run = 0; run < many; run++) {
		for (int k = 1; k < K; k++) {
			O[k] = X[k]; OR[k] = R[k];
			if (!pinned[k]) { // moved from where weight and stiffness balance, a rod is drawn back by its weight
				vec3 t = axis(R[k - 1]), u = k > 1 ? D0[k - 1] : t; float c = dot(u, t); vec3 a = cross(u, t), held = grav * c + cross(a, grav) + a * dot(a, grav) / max(1.0 + c, 0.05); V[k] = (V[k] + ((grav - hold * held) * (1.0 - 0.4 * hold) + wind * float(k) / float(K - 1)) * h) * damp; X[k] += V[k] * h;
			}
			if (k < K - 1 && !(pinned[k] && pinned[k + 1])) { S[k] *= damp; R[k] = normalize(R[k] + 0.5 * h * mul(vec4(S[k], 0.0), R[k])); }
		}
		float far = 0.0; for (int k = 1; k < K; k++) { far += L[k - 1]; if (pinned[k]) continue; vec3 d = X[k] - X[0]; float m = length(d); if (m > far) X[k] = X[0] + d * (far / m); } // no further from the root than the hair between
		for (int k = 2; k < K; k++) { pull(k - 1, stretch); pull(k - 2, stretch); bend(k - 2, steep); }
		R[K - 1] = R[K - 2];
		for (int k = 1; k < K; k++) {
			if (!pinned[k]) {
				float f = float(k) / float(K - 1), p = min(1.0, min(0.5, max(room[b + k].w, 0.02 * max(0.0, 1.0 - far_[k] / 0.025)) + (0.10 * firm * firm + 0.06) * (1.0 - smoothstep(9.0, 18.0, len))) * ease); X[k] += (rest[b + k].xyz - X[k]) * p; vec3 v = (X[k] - O[k]) / h;
				for (int s = 0; s < 2; s++) {
					vec4 q = surface[s * K + k]; if (q.xyz == vec3(0.0)) continue; float deep = q.w - dot(q.xyz, X[k]); if (deep <= 0.0) continue; float out_ = min(deep, 0.0015 * ease); X[k] += q.xyz * out_; vec3 r = v - carried[s * K + k]; float n = dot(r, q.xyz); if (n >= 0.0) continue; vec3 t = r - n * q.xyz; float m = length(t); v -= t * (m > 0.0 ? min(1.0, FRICTION * out_ / (m * h)) : 0.0) + n * q.xyz;
				}
				float m = length(v); V[k] = m > FAST ? v * (FAST / m) : v;
			}
			if (k < K - 1) { vec3 s = mul(R[k], inv(OR[k])).xyz * 2.0 / h; float m = length(s); S[k] = m > WHIRL ? s * (WHIRL / m) : s; }
		}
	}
	bool lost = !(distance(X[K - 1], X[0]) < whole * 1.2);
	for (int k = 0; k < K; k++) { if (lost) { X[k] = rest[b + k].xyz; V[k] = S[k] = vec3(0.0); } place[b + k] = vec4(X[k], 1.0); speed[b + k] = vec4(V[k], 0.0); turn[b + k] = R[k]; spin[b + k] = vec4(S[k], 0.0); imageStore(result, ivec2(k, g), vec4((head * vec4(X[k], 1.0)).xyz + gone * with(far_[k]), k == 0 ? len : 1.0)); }
	if (lost) { vec4 q = between(vec3(0.0, 0.0, 1.0), normalize(rest[b + 1].xyz - rest[b].xyz + 1e-9)); turn[b] = q; for (int k = 1; k < K - 1; k++) { q = mul(q, B0[k - 1]); turn[b + k] = q; } turn[b + K - 1] = q; }
}
