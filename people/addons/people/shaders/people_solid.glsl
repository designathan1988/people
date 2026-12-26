#[compute]
#version 450
// The head by itself as a field of distances: face, ears, scalp and the top of the neck. Worked out once for a person; it moves with the head. The same as Worn.head in studio/src/worn.js.
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) restrict readonly buffer Points { vec4 point[]; }; // place; the way out
layout(set = 0, binding = 1, r16f) uniform restrict writeonly image3D field;
layout(push_constant, std430) uniform Run { vec4 low; vec4 middle; int count; int slice; int spare_a; int spare_b; }; // and the size of a cell; the head's middle and size

void main() {
	ivec3 at = ivec3(gl_GlobalInvocationID.xy, slice); if (any(greaterThanEqual(at, imageSize(field)))) return;
	vec3 p = low.xyz + vec3(at) * low.w; float near = 9.0; int which = -1; for (int i = 0; i < count; i++) { vec3 d = p - point[i * 2].xyz; float q = dot(d, d); if (q < near) { near = q; which = i; } }
	float m = sqrt(near), best; if (which < 0 || m > low.w * 6.0) best = length((p - middle.xyz) * vec3(1.0, 0.8, 0.9)) < 0.045 * middle.w && at.y > 9 ? -0.03 : 0.04; // what no point reaches is inside in the middle, else outside
	else { float w = dot(p - point[which * 2].xyz, point[which * 2 + 1].xyz); best = w < 0.0 ? -min(m, -w * 1.15) : max(w, m * 0.6); }
	imageStore(field, at, vec4(best));
}
