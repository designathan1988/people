#[compute]
#version 450
// Where skin and simulated clothes are in this moment, as distances round the chest: what hair falls on. The same as Worn.stand in studio/src/worn.js.
layout(local_size_x = 8, local_size_y = 8, local_size_z = 4) in;
layout(set = 0, binding = 0, std430) restrict readonly buffer Points { uint raw[]; }; // six numbers a point: place at rest, way out, bones, shares; skin first, then clothes that are not simulated
layout(set = 0, binding = 1, std430) restrict buffer At { uvec4 at[]; };             // place now; way out, packed: whole numbers, for as decimals some would be flushed to nothing
layout(set = 0, binding = 2, std430) restrict buffer Cells { uint cells[]; };        // nearest skin, nearest cloth: distance in the high bits, which point in the low ones
layout(set = 0, binding = 3, r16f) uniform restrict image3D field;
layout(set = 0, binding = 4, std140) uniform Bones { vec4 bones[159]; };             // three rows a bone, rest to person
layout(set = 0, binding = 5) uniform sampler2D place;
layout(set = 0, binding = 6) uniform sampler2D outward;
layout(push_constant, std430) uniform Run { int mode; int skin; int cloth; int draped; vec4 low; float top; float spare_a; float spare_b; float spare_c; }; // lowest corner and the size of a cell
const float BAND = 0.032;
const uint NONE = 0xffffffffu;
const int CHEST = 42 * 3;

vec3 round_chest(vec3 p) { p -= vec3(bones[CHEST].w, bones[CHEST + 1].w, bones[CHEST + 2].w); return bones[CHEST].xyz * p.x + bones[CHEST + 1].xyz * p.y + bones[CHEST + 2].xyz * p.z; }
vec3 turned_back(vec3 n) { return bones[CHEST].xyz * n.x + bones[CHEST + 1].xyz * n.y + bones[CHEST + 2].xyz * n.z; }

void main() {
	ivec3 size = imageSize(field); int all = size.x * size.y * size.z;
	if (mode == 1) {
		int i = int(gl_WorkGroupID.x * 256u + gl_LocalInvocationIndex); if (i >= skin + cloth) return;
		vec3 p, n; int layer = i < skin ? 0 : 1;
		if (layer == 1 && draped == 1) { int c = i - skin; ivec2 t = ivec2(c % 128, c / 128); p = texelFetch(place, t, 0).xyz; n = texelFetch(outward, t, 0).xyz; }
		else {
			int r = i * 6; vec4 q = vec4(uintBitsToFloat(raw[r]), uintBitsToFloat(raw[r + 1]), uintBitsToFloat(raw[r + 2]), 1.0); vec3 m = unpackSnorm4x8(raw[r + 3]).xyz; vec4 s = unpackUnorm4x8(raw[r + 5]); s /= dot(s, vec4(1.0)) + 1e-6; p = n = vec3(0.0);
			for (int k = 0; k < 4; k++) { int b = int((raw[r + 4] >> (8 * k)) & 255u) * 3; if (s[k] <= 0.0) continue; p += s[k] * vec3(dot(bones[b], q), dot(bones[b + 1], q), dot(bones[b + 2], q)); n += s[k] * vec3(dot(bones[b].xyz, m), dot(bones[b + 1].xyz, m), dot(bones[b + 2].xyz, m)); }
		}
		p = round_chest(p); n = normalize(turned_back(n) + 1e-7); at[i] = uvec4(floatBitsToUint(p), packSnorm4x8(vec4(n, 0.0)));
		vec3 a = (p - low.xyz) / low.w; float r = BAND / low.w; ivec3 lo = max(ivec3(ceil(a - r)), ivec3(0)), hi = min(ivec3(floor(a + r)), size - 1);
		for (int z = lo.z; z <= hi.z; z++) for (int y = lo.y; y <= hi.y; y++) for (int x = lo.x; x <= hi.x; x++) { float d = length((vec3(x, y, z) - a) * low.w); if (d < BAND) atomicMin(cells[layer * all + (z * size.y + y) * size.x + x], uint(d / BAND * 16383.0) << 18 | uint(i)); }
		return;
	}
	ivec3 c = ivec3(gl_GlobalInvocationID); if (any(greaterThanEqual(c, size))) return; int e = (c.z * size.y + c.y) * size.x + c.x;
	if (mode == 0) { cells[e] = NONE; cells[all + e] = NONE; return; }
	if (mode == 2) {
		float best = 9.0; vec3 p = low.xyz + vec3(c) * low.w;
		for (int l = 0; l < 2; l++) { uint k = cells[l * all + e]; if (k == NONE) continue; uvec4 q = at[k & 0x3ffffu]; vec3 d = p - uintBitsToFloat(q.xyz); float m = length(d), w = dot(d, unpackSnorm4x8(q.w).xyz); best = min(best, w < 0.0 ? -min(m, -w * 1.2) : max(w, m * 0.75)); }
		imageStore(field, c, vec4(best)); return;
	}
	// further off the distance grows cell by cell, inside as well as outside: nothing falls through a chest
	if (imageLoad(field, c).r < 8.5) return; float best = 9.0;
	for (int s = 0; s < 6; s++) { ivec3 o = c; o[s % 3] += s < 3 ? 1 : -1; if (any(lessThan(o, ivec3(0))) || any(greaterThanEqual(o, size))) continue; float v = imageLoad(field, o).r; if (v > 8.5 || v < 0.0 && low.y + float(c.y) * low.w > top) continue; /* the neck is open above: there the head has a surface of its own */ v += v < 0.0 ? -low.w : low.w; if (abs(v) < abs(best)) best = v; }
	imageStore(field, c, vec4(best));
}
