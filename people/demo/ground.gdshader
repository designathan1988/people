shader_type spatial;
// Pavement slabs (kind 0) or asphalt (kind 1).
uniform float kind = 0.0;
uniform vec3 size = vec3(1.0);
varying vec3 at;

float hash(vec2 p) {
	vec3 q = fract(vec3(p.xyx) * 0.1031);
	q += dot(q, q.yzx + 33.33);
	return fract((q.x + q.y) * q.z);
}

float noise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}

void vertex() {
	at = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	float wide = fwidth(at.x) + fwidth(at.z);
	float fine = clamp(1.0 - wide * 60.0, 0.0, 1.0);
	float stain = noise(at.xz * 0.6) * 0.5 + noise(at.xz * 2.7) * 0.3 + noise(at.xz * 11.0) * 0.2;
	float grain = (noise(at.xz * 160.0) - 0.5) * fine;
	if (kind < 0.5) {
		vec2 slab = at.xz / 0.5;
		vec2 edge = abs(fract(slab) - 0.5);
		float joint = smoothstep(0.488 - wide, 0.494, max(edge.x, edge.y)) * clamp(1.0 - wide * 8.0, 0.0, 1.0);
		float own = hash(floor(slab)) - 0.5;
		ALBEDO = vec3(0.36, 0.345, 0.32) * (0.82 + 0.3 * stain + 0.10 * own + 0.16 * grain) * (1.0 - 0.45 * joint);
		ROUGHNESS = 0.88;
	} else {
		float line = step(abs(at.z + 10.0), 0.06) * step(fract(at.x / 6.0), 0.5);
		ALBEDO = mix(vec3(0.085, 0.085, 0.09) * (0.8 + 0.4 * stain + 0.5 * grain), vec3(0.6), line * 0.8);
		ROUGHNESS = 0.92;
	}
	SPECULAR = 0.3;
}
