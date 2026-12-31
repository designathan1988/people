// Shared by every shader of a person: noise, relief without tangents, and the sizes of the head.
uvec3 pcg(uvec3 v) {
	v = v * 1664525u + 1013904223u;
	v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
	v ^= v >> 16u;
	v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
	return v;
}

vec3 hash3(ivec3 c) {
	return vec3(pcg(uvec3(c + ivec3(40000)))) / 4294967295.0;
}

float value_noise(vec3 p) {
	ivec3 i = ivec3(floor(p));
	vec3 f = fract(p);
	vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
	float r = 0.0;
	for (int k = 0; k < 8; k++) {
		ivec3 o = ivec3(k & 1, (k >> 1) & 1, k >> 2);
		vec3 w = mix(1.0 - u, u, vec3(o));
		r += w.x * w.y * w.z * hash3(i + o).x;
	}
	return r;
}

float fbm(vec3 p, int n) {
	float s = 0.0;
	float a = 0.5;
	for (int i = 0; i < n; i++) {
		s += a * (value_noise(p) - 0.5);
		p = p * 2.03 + 17.1;
		a *= 0.5;
	}
	return s;
}

// The directions in which u and v grow over the surface.
void surface_frame(vec3 n, vec3 dpx, vec3 dpy, vec2 dux, vec2 duy, out vec3 t, out vec3 b) {
	vec3 px = cross(dpy, n);
	vec3 py = cross(n, dpx);
	t = px * dux.x + py * duy.x;
	b = px * dux.y + py * duy.y;
	float m = inversesqrt(max(max(dot(t, t), dot(b, b)), 1e-30)) * (dot(dpx, px) < 0.0 ? -1.0 : 1.0);
	t *= m;
	b *= m;
}

// A relief picture (Y up) laid on the surface by the picture's own directions, so no tangents travel with the mesh.
vec3 bumped(vec3 n, vec3 dpx, vec3 dpy, vec2 dux, vec2 duy, vec3 m) {
	vec3 t;
	vec3 b;
	surface_frame(n, dpx, dpy, dux, duy, t, b);
	vec3 across = dpx * duy.y - dpy * dux.y;
	vec3 along_ = dpy * dux.x - dpx * duy.x;
	float l = length(across);
	float k = length(along_);
	m.xy *= smoothstep(0.08, 0.25, min(l, k) / max(max(l, k), 1e-20)); // in a face as thin as a needle the picture runs nowhere
	return normalize(t * m.x + b * m.y + n * m.z);
}

// The order of the layers: skin, trousers, shirt, jacket. What is worn beneath is drawn as if it lay further from the eye (by minus `by` metres), at the same place of the picture: so cloth wins over what it covers, in every pose. In a shadow
// things only step back. The same as LAYERED in studio/src/scene.glsl.js.
vec4 layered(vec3 seen, mat4 lens, float by) {
	bool flat_ = lens[3][3] > 0.5;
	vec4 at = lens * vec4(seen, 1.0);
	vec4 there = lens * vec4(seen - (flat_ ? vec3(0.0, 0.0, -1.0) : normalize(seen)) * (flat_ ? min(by, 0.0) : by), 1.0);
	return vec4(at.xy, there.z / there.w * at.w, at.w);
}
