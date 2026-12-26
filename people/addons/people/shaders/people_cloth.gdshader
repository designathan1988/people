shader_type spatial;
render_mode cull_disabled;
// The light on it is CLOTH_F of scene.glsl.js.
#include "people_common.gdshaderinc"
#include "people_legs.gdshaderinc"

uniform sampler2D fold : filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D info : filter_linear_mipmap_anisotropic, repeat_disable; // shade, distance to a seam, zone, metal
uniform sampler2D weave : filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec3 colour = vec3(0.5);
uniform vec3 colour_2 = vec3(0.5);
uniform vec3 colour_3 = vec3(0.5);
uniform vec3 colour_print = vec3(0.5);
uniform float print_size = 1.0;
uniform vec2 scale = vec2(60.0, 1.0); // weave tiles across the picture, metres across the picture
uniform float rough = 0.8;
uniform float fuzz = 0.2;
uniform float worn = 0.0;
uniform bool stitched = false;
uniform bool is_shoe = false;
uniform vec3 legs[6]; // where the hips, knees and ankles are now
uniform float lap = 0.0; // metres a skirt keeps from the legs; 0 where there is none
uniform int pattern = 0; // 0 none, 1 stripes, 2 pinstripe, 3 plaid, 4 dots, 5 flowers, 6 leaves

float cell(vec2 p) {
	return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

float petal(vec2 q, float n, float r) {
	return smoothstep(0.003, -0.001, length(q) - r * (0.62 + 0.38 * abs(cos(atan(q.y, q.x) * n * 0.5))));
}

float printed(vec2 m, int k) {
	if (k == 1) {
		return smoothstep(-0.12, 0.12, sin(m.y * TAU / 0.030));
	}
	if (k == 2) {
		return smoothstep(0.93, 0.99, cos(m.x * TAU / 0.016)) * 0.55;
	}
	if (k == 3) {
		vec2 s = smoothstep(-0.1, 0.1, sin(m * TAU / 0.055));
		vec2 t = smoothstep(0.96, 0.99, cos(m * TAU / 0.055 + 0.9));
		return clamp((s.x + s.y) * 0.36 + (t.x + t.y) * 0.3, 0.0, 1.0);
	}
	if (k == 4) {
		vec2 g = m / 0.022;
		g.x += 0.5 * mod(floor(g.y), 2.0);
		return smoothstep(0.0042, 0.0036, length((fract(g) - 0.5) * 0.022));
	}
	float o = 0.0;
	for (int layer = 0; layer < 2; layer++) {
		float z = layer == 0 ? 0.052 : 0.031;
		vec2 g = m / z + float(layer) * 3.7;
		vec2 i = floor(g);
		for (int y = -1; y <= 1; y++) {
			for (int x = -1; x <= 1; x++) {
				vec2 c = i + vec2(float(x), float(y));
				float a = cell(c + float(layer) * 17.0);
				float b = cell(c + 31.0 + float(layer) * 9.0);
				vec2 q = (g - c - vec2(0.25 + 0.5 * a, 0.25 + 0.5 * b)) * z;
				float t = a * TAU;
				q = mat2(vec2(cos(t), sin(t)), vec2(-sin(t), cos(t))) * q;
				if (k == 5) {
					float f = petal(q, 5.0, z * (0.24 + 0.16 * b));
					o = max(o, f * (1.0 - 0.75 * smoothstep(z * 0.075, z * 0.06, length(q))));
				} else {
					float w = z * 0.16 * sin(clamp((q.x / z + 0.42) / 0.84, 0.0, 1.0) * PI) * (0.75 + 0.5 * b);
					float r = smoothstep(0.0006, -0.0004, abs(q.y) - w) * step(abs(q.x), z * 0.42);
					o = max(o, r * (1.0 - 0.8 * smoothstep(0.0007, 0.0002, abs(q.y))));
				}
			}
		}
	}
	return o;
}

// TANGENT is the way out of the body, turned with it; UV2.x how much the legs matter here.
uniform bool draped = false; // its places come from people_drape.glsl
uniform sampler2D drape_place : filter_nearest, repeat_disable;
uniform sampler2D drape_way : filter_nearest, repeat_disable;

void vertex() {
	if (draped) {
		ivec2 at = ivec2(VERTEX_ID % 128, VERTEX_ID / 128);
		VERTEX = texelFetch(drape_place, at, 0).xyz;
		NORMAL = texelFetch(drape_way, at, 0).xyz;
	} else if (lap > 0.0 && UV2.x > 0.0) {
		VERTEX = outside_legs(VERTEX, normalize(TANGENT), UV2.x, legs, lap);
	}
	// between their points cloth and skin cross: cloth goes first, by two and a half millimetres of depth
	vec3 seen = (MODELVIEW_MATRIX * vec4(VERTEX, 1.0)).xyz;
	vec4 at = PROJECTION_MATRIX * vec4(seen, 1.0);
	vec4 nearer = PROJECTION_MATRIX * vec4(seen - (PROJECTION_MATRIX[3][3] > 0.5 ? vec3(0.0, 0.0, -1.0) : normalize(seen)) * 0.0025, 1.0);
	POSITION = vec4(at.xy, nearer.z / nearer.w * at.w, at.w);
}

// from some metres off a print is finer than the points of the screen: four looks at each instead of one
float printed_far(vec2 m, int k) {
	vec2 a = dFdx(m) * 0.25;
	vec2 b = dFdy(m) * 0.25;
	if (dot(a, a) + dot(b, b) < 0.0000003) {
		return printed(m, k);
	}
	return (printed(m + a + 0.4 * b, k) + printed(m - a - 0.4 * b, k) + printed(m + b - 0.4 * a, k) + printed(m - b + 0.4 * a, k)) * 0.25;
}

void fragment() {
	vec2 u = vec2(UV.x, 1.0 - UV.y);
	vec4 i = texture(info, UV);
	vec3 m = texture(fold, UV).xyz * 2.0 - 1.0;
	m.z = sqrt(max(1.0 - dot(m.xy, m.xy), 0.04));
	// a crease that folds over itself stays the outside: only what looks away from us is the inside
	bool back = !FRONT_FACING && dot(NORMAL, VIEW) > -0.05;
	vec3 way = FRONT_FACING || back ? NORMAL : -NORMAL;
	if (back) {
		m.xy = -m.xy;
	}
	vec2 metres = u * scale.y;
	vec3 w = texture(weave, vec2(u.x, -u.y) * scale.x).xyz;
	float z = textureLod(info, UV, 0.0).b * 2.0; // read sharp: from afar the white of a shirt would run over the edges of the jacket's pieces
	float sole = is_shoe ? smoothstep(0.25, 0.75, z) * (1.0 - smoothstep(1.25, 1.75, z)) : 0.0;
	float metal = smoothstep(0.25, 0.6, i.a);
	float seam = i.g * 0.025;
	float far = clamp(length(fwidth(u * scale.x)) * 1.6, 0.0, 1.0);
	m.xy += (w.xy * 2.0 - 1.0) * (1.0 - metal) * (1.0 - sole) * (1.0 - far) * 1.15;
	vec3 n = bumped(way, dFdx(VERTEX), dFdy(VERTEX), dFdx(u), dFdy(u), normalize(m));
	vec3 c = pattern > 0 ? mix(colour, colour_print, printed_far(metres / print_size, pattern) * (1.0 - smoothstep(0.2, 0.6, z))) : colour;
	c = mix(c, colour_2, smoothstep(0.25, 0.75, z) * (1.0 - smoothstep(1.25, 1.75, z)));
	c = mix(c, colour_3, smoothstep(1.25, 1.75, z));
	// worn cloth pales on what stands out and along its seams; the thread of the seams shows
	if (worn > 0.0) {
		float k = worn * (smoothstep(-0.05, 0.22, i.r - 0.8) * 0.45 + 0.35 * smoothstep(0.0045, 0.001, abs(seam - 0.0035)) + 0.35 * (fbm(metres.xyy * vec3(9.0, 5.0, 3.0), 3) * 0.5 + 0.25));
		c = mix(c, c * 1.7 + vec3(0.045, 0.05, 0.055), clamp(k, 0.0, 0.8));
	}
	if (stitched) {
		float px = length(fwidth(metres));
		float k = smoothstep(0.0013 + px, 0.0004, abs(seam - 0.0050)) * mix(smoothstep(0.2, 0.4, fract((metres.x + metres.y) * 210.0)), 0.7, clamp(px * 300.0, 0.0, 1.0));
		c = mix(c, colour_2 * 1.1, k * 0.6 * clamp(1.3 - px * 350.0, 0.0, 1.0));
	}
	c *= mix(1.0, w.z * 2.0, (1.0 - metal * 0.9) * (1.0 - sole)) * mix(0.72, 1.06, smoothstep(0.45, 0.95, i.r));
	ALBEDO = mix(c, mix(vec3(0.62, 0.60, 0.56), colour_2, 0.35), metal);
	METALLIC = metal;
	ROUGHNESS = mix(clamp(mix(rough + (0.5 - w.z) * 0.2, 0.62, sole), 0.12, 1.0), 0.34, metal);
	SPECULAR = 0.27 * (1.0 - 0.3 * fuzz); // for the sky alone: threads mirror little of it, even seen from the side; lamps are in light()
	LIGHT_VERTEX = VERTEX + way * 0.006; // so that a coarse collar does not lie in its own shadow
	NORMAL = n;
	AO = mix(0.55, 1.0, smoothstep(0.35, 0.85, i.r)) * (back ? 0.55 : 1.0);
	AO_LIGHT_AFFECT = 0.2;
}

void light() {
	float facing = dot(NORMAL, LIGHT);
	float wrap = 0.12 * fuzz * (1.0 - METALLIC);
	DIFFUSE_LIGHT += LIGHT_COLOR / PI * ATTENUATION * max((facing + wrap) / (1.0 + wrap), 0.0);
	float nl = max(facing, 0.0);
	float nv = max(dot(NORMAL, VIEW), 0.001);
	vec3 h = normalize(VIEW + LIGHT);
	float a2 = max(pow(ROUGHNESS, 4.0), 0.0006);
	float d = pow(max(dot(NORMAL, h), 0.0), 2.0) * (a2 - 1.0) + 1.0;
	float gloss = a2 / (PI * d * d) * 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2) + 0.00001) * nl;
	vec3 mirrored = mix(vec3(0.034), ALBEDO, METALLIC);
	SPECULAR_LIGHT += LIGHT_COLOR * ATTENUATION * gloss * (mirrored + (1.0 - mirrored) * pow(1.0 - max(dot(LIGHT, h), 0.0), 5.0));
	// loose fibres catch the light at the edges
	SPECULAR_LIGHT += LIGHT_COLOR * ATTENUATION * 0.3 / PI * max(facing + 0.3, 0.0) * pow(1.0 - nv, 3.5) * fuzz * (1.0 - METALLIC) * (ALBEDO * 0.7 + 0.03);
}
