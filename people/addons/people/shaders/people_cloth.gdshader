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

// one motif to a place, with sharp edges, none over another; e: metres of one point of the screen
float edge(float d, float e) {
	return clamp(0.5 - d / e, 0.0, 1.0);
}

float flower(vec2 q, float r, float e) {
	float l = length(q);
	float k = abs(cos(atan(q.y, q.x) * 2.5));
	float f = edge(l - r * (0.50 + 0.50 * pow(k, 0.55)), e);
	f *= 1.0 - 0.34 * edge(abs(k * l) - r * 0.055, e + r * 0.05) * step(r * 0.26, l) - 0.16 * smoothstep(r * 0.25, r * 0.6, l);
	return mix(f, 0.12 + 0.88 * edge(l - r * 0.10, e), edge(l - r * 0.24, e));
}

float leaf(vec2 q, float r, float e) {
	float t = q.x / r;
	float y = abs(q.y);
	float w = r * 0.34 * pow(max(1.0 - t * t, 0.0), 0.75) * (1.0 - 0.25 * t);
	float f = edge(y - w + max(abs(t) - 0.97, 0.0) * r, e) * (1.0 - 0.70 * edge(y - r * 0.018, e));
	float v = abs(fract((q.x - y * 0.9) / (r * 0.26)) - 0.5) * r * 0.26;
	return max(f * (1.0 - 0.38 * edge(v - r * 0.012, e)), edge(max(y - r * 0.016, abs(t + 1.12) * r - r * 0.16), e));
}

vec2 turned(vec2 q, float a) {
	return mat2(vec2(cos(a), sin(a)), vec2(-sin(a), cos(a))) * q;
}

float printed(vec2 m, int k, float e) {
	if (k == 1) {
		return edge(-asin(sin(m.y * TAU / 0.030)) * 0.030 / TAU, e);
	}
	if (k == 2) {
		return edge(abs(fract(m.x / 0.016) - 0.5) * 0.016 - 0.00045, e) * 0.6;
	}
	if (k == 3) {
		float s = edge(-asin(sin(m.x * TAU / 0.055)) * 0.055 / TAU, e) + edge(-asin(sin(m.y * TAU / 0.055)) * 0.055 / TAU, e);
		float t = edge(abs(fract(m.x / 0.055 + 0.14) - 0.5) * 0.055 - 0.0016, e) + edge(abs(fract(m.y / 0.055 + 0.14) - 0.5) * 0.055 - 0.0016, e);
		return clamp(s * 0.36 + t * 0.3, 0.0, 1.0);
	}
	if (k == 4) {
		vec2 g = m / 0.022;
		g.x += 0.5 * mod(floor(g.y), 2.0);
		return edge(length((fract(g) - 0.5) * 0.022) - 0.0039, e);
	}
	float z = k == 5 ? 0.040 : 0.039;
	vec2 g = m / z;
	g.x += 0.5 * mod(floor(g.y), 2.0);
	vec2 i = floor(g);
	float a = cell(i);
	float b = cell(i + 31.0);
	vec2 q = (g - i - 0.5) * z - (vec2(b, cell(i + 57.0)) - 0.5) * z * 0.10;
	q = turned(q, a * TAU);
	float o = k == 5 ? flower(q, z * (0.27 + 0.09 * b), e) : leaf(q, z * (0.40 + 0.05 * b), e);
	// small ones where four of them meet
	vec2 h = vec2(m.x / z + 0.5 * mod(floor(m.y / z + 0.5), 2.0) + 0.25, m.y / z + 0.5);
	vec2 p = turned((fract(h) - 0.5) * z, cell(floor(h) + 11.0) * TAU);
	return max(o, k == 5 ? flower(p, z * 0.11, e) * 0.85 : leaf(p, z * 0.15, e) * 0.8);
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
	float e = max(length(fwidth(m)) * 0.8, 0.00025);
	if (dot(a, a) + dot(b, b) < 0.0000003) {
		return printed(m, k, e);
	}
	return (printed(m + a + 0.4 * b, k, e) + printed(m - a - 0.4 * b, k, e) + printed(m + b - 0.4 * a, k, e) + printed(m - b + 0.4 * a, k, e)) * 0.25;
}

// How much of the second and of the third colour: each of the four nearest points of the picture is read by itself,
// so between the first and the third the second never shows as a fringe.
vec2 zones(vec2 u) {
	vec2 n = vec2(textureSize(info, 0));
	vec2 p = u * n - 0.5;
	vec2 i = floor(p);
	vec2 f = p - i;
	vec2 r = vec2(0.0);
	for (int k = 0; k < 4; k++) {
		vec2 o = vec2(float(k & 1), float(k >> 1));
		vec2 w = mix(1.0 - f, f, o);
		float z = texelFetch(info, ivec2(clamp(i + o, vec2(0.0), n - 1.0)), 0).b * 2.0;
		r += w.x * w.y * vec2(smoothstep(0.25, 0.75, z) * (1.0 - smoothstep(1.25, 1.75, z)), smoothstep(1.25, 1.75, z));
	}
	return clamp((r - 0.5) / clamp(length(fwidth(p)), 0.4, 1.0) + 0.5, 0.0, 1.0);
}

// A button: a rim, a shallow dish, four holes and two bars of thread. q in radii from its middle; the way its face leans, and how much of hole and thread there is.
vec4 button(vec2 q, float e, bool metal) {
	float l = length(q);
	vec2 h = abs(q) - 0.25;
	vec2 o = q / max(l, 0.001);
	float lean = -1.1 * smoothstep(0.52, 0.64, l) * smoothstep(0.76, 0.68, l) + 1.3 * smoothstep(0.84, 0.98, l);
	if (metal) {
		return vec4(o * (lean + 1.2 * smoothstep(0.18, 0.26, l) * smoothstep(0.38, 0.30, l)), 0.0, 0.0);
	}
	float hole = smoothstep(0.125 + e, 0.125 - e, length(h));
	float bar = max(abs(q.x) - 0.27, abs(abs(q.y) - 0.25) - 0.075);
	float thread = smoothstep(e, -e, bar);
	return vec4(o * lean + vec2(0.0, sign(h.y) * 1.4 * thread * smoothstep(0.02, 0.07, abs(h.y))), hole * (1.0 - thread), thread);
}

varying float mirroring; // how much the threads mirror, from sweatshirt (0) to leather (1)
varying float loose; // loose fibres
varying float inside; // 1 where the inner side is seen: light comes through thin cloth, whatever it lies behind

void fragment() {
	vec2 u = vec2(UV.x, 1.0 - UV.y);
	vec4 i = texture(info, UV);
	vec2 zone = zones(UV);
	vec3 flat_fold = textureLod(fold, UV, 0.0).xyz;
	vec3 m = texture(fold, UV).xyz * 2.0 - 1.0;
	m.z = sqrt(max(1.0 - dot(m.xy, m.xy), 0.04));
	bool knob = flat_fold.z < 0.25; // a button: there two channels tell the place on it
	vec2 q = (textureLod(info, UV, 0.0).ga - 0.5) * 3.0;
	if (knob) {
		i.g = 1.0;
		i.a = step(0.75, flat_fold.x);
	}
	// a crease that folds over itself stays the outside: only what looks away from us is the inside
	bool back = !FRONT_FACING && dot(NORMAL, VIEW) > -0.40;
	vec3 way = FRONT_FACING || back ? NORMAL : -NORMAL;
	vec2 metres = u * scale.y;
	vec4 w = texture(weave, vec2(u.x, -u.y) * scale.x);
	// the fourth channel: metal; below it on shoes what is a sock, on denim where it is washed out
	float mark = i.a * (1.0 - smoothstep(0.20, 0.26, i.a));
	float knit = is_shoe ? smoothstep(0.05, 0.09, mark) : 0.0;
	float fade = is_shoe ? 0.0 : mark * 5.0;
	float sole = is_shoe ? zone.x * (1.0 - knit) : 0.0;
	float metal = smoothstep(0.25, 0.6, i.a);
	float seam = i.g * 0.025;
	float lace = is_shoe ? zone.y : 0.0;
	float own = (1.0 - metal) * (1.0 - sole) * (1.0 - knit) * (1.0 - lace);
	vec4 trim = vec4(0.0);
	if (knob) {
		float e = length(fwidth(q)) * 0.6;
		trim = button(q, max(e, 0.02), i.a > 0.5) * (1.0 - smoothstep(0.25, 0.7, e));
		m = vec3(trim.xy, 1.0);
		own = 0.0;
	}
	float tilt = length(m.xy);
	if (!is_shoe && !knob && tilt > 0.42) {
		m.xy *= (0.42 + (tilt - 0.42) * 0.5) / tilt; // cloth leans no steeper in its small folds
	}
	inside = back ? 1.0 : 0.0;
	if (back) {
		m.xy = -m.xy;
	}
	float far = clamp(length(fwidth(u * scale.x)) * 1.6, 0.0, 1.0);
	m.xy += (w.xy * 2.0 - 1.0) * own * (1.0 - far) * 1.15;
	vec3 n = bumped(way, dFdx(VERTEX), dFdy(VERTEX), dFdx(u), dFdy(u), normalize(m));
	float lean = dot(n, VIEW);
	if (lean < 0.12) {
		n = normalize(n + VIEW * (0.12 - lean)); // what leans away from us would shine like glass
	}
	vec3 c = pattern > 0 ? mix(colour, colour_print, printed_far(metres / print_size, pattern) * (1.0 - clamp(zone.x + zone.y, 0.0, 1.0))) : colour;
	c = mix(mix(c, colour_2, zone.x), colour_3, zone.y);
	// worn cloth pales on what stands out, along its seams and where it was washed out; the thread of the seams shows
	float px = length(fwidth(metres));
	if (stitched && !knob) { // no two threads took the same dye
		c *= 1.0 + (1.0 - metal) * (1.0 - smoothstep(0.0004, 0.0030, px)) * 0.46 * fbm(vec3(metres.x * 900.0, metres.y * 28.0, 1.0), 2);
	}
	if (worn > 0.0) {
		float k = worn * (smoothstep(-0.02, 0.24, i.r - 0.8) * 0.24 + 0.35 * smoothstep(0.0045, 0.001, abs(seam - 0.0035)) + 0.24 * (fbm(metres.xyy * vec3(9.0, 5.0, 3.0), 3) * 0.5 + 0.12) + 0.86 * fade);
		c = mix(c, c * 1.6 + vec3(0.075, 0.080, 0.085), clamp(k, 0.0, 0.94));
	}
	if (stitched) {
		float k = smoothstep(0.0013 + px, 0.0004, abs(seam - 0.0050)) * mix(smoothstep(0.2, 0.4, fract((metres.x + metres.y) * 210.0)), 0.7, clamp(px * 300.0, 0.0, 1.0));
		c = mix(c, colour_2 * 1.1, k * 0.6 * clamp(1.3 - px * 350.0, 0.0, 1.0));
	}
	// what is pale stays pale in its hollows: light comes there off the cloth itself, not off sky and ground
	float pale = smoothstep(0.22, 0.60, dot(c, vec3(0.2126, 0.7152, 0.0722)));
	c *= mix(1.0, w.z * 2.0, own) * mix(mix(0.76, 1.0, pale), mix(1.06, 1.0, pale), smoothstep(0.45, 0.95, i.r));
	if (knob) {
		if (zone.x + zone.y < 0.5 && metal < 0.5) {
			c = c * 0.35 + vec3(0.016, 0.010, 0.007); // horn, where it has no colour of its own
		}
		c = mix(mix(c, c * 0.12, trim.z), colour * 0.82, trim.w);
	}
	// each cloth shines in its own way: the weave's fourth channel says how
	mirroring = knob ? 0.7 : mix(mix(mix(w.a, 0.30, sole), 0.04, knit), 0.20, lace);
	loose = mix(fuzz, 0.45, step(0.5, knit));
	float r = mix(mix(rough * (1.10 - 0.38 * mirroring) + (0.5 - w.z) * 0.2 * own, 0.58, sole), 0.95, knit);
	r = mix(r, 0.72, lace);
	if (knob) {
		r = mix(0.40, 0.8, trim.w);
	}
	float turn = length(fwidth(n));
	r = sqrt(r * r + min(turn * turn * 0.6, 0.16)); // fine grain does not glitter
	ALBEDO = mix(c, mix(vec3(0.62, 0.60, 0.56), colour_2, 0.35), metal);
	METALLIC = metal;
	ROUGHNESS = mix(clamp(r, 0.12, 1.0), 0.34, metal);
	SPECULAR = mix(0.18, 0.55, mirroring) * (1.0 - 0.3 * loose); // for the sky alone: lamps are in light()
	LIGHT_VERTEX = VERTEX + way * 0.006; // so that a coarse collar does not lie in its own shadow
	NORMAL = n;
	AO = mix(mix(0.55, 0.74, pale), 1.0, smoothstep(0.35, 0.85, i.r)) * (back ? 0.85 : 1.0); // light comes through thin cloth
	AO_LIGHT_AFFECT = 0.2;
}

void light() {
	float facing = dot(NORMAL, LIGHT);
	float wrap = 0.12 * loose * (1.0 - METALLIC);
	DIFFUSE_LIGHT += LIGHT_COLOR / PI * (ATTENUATION * max((facing + wrap) / (1.0 + wrap), 0.0) + inside * 0.16 * abs(facing));
	float nl = max(facing, 0.0);
	float nv = max(dot(NORMAL, VIEW), 0.001);
	vec3 h = normalize(VIEW + LIGHT);
	float a2 = max(pow(ROUGHNESS, 4.0), 0.0006);
	float d = pow(max(dot(NORMAL, h), 0.0), 2.0) * (a2 - 1.0) + 1.0;
	float gloss = a2 / (PI * d * d) * 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2) + 0.00001) * nl;
	vec3 mirrored = mix(vec3(0.018 + 0.030 * mirroring), ALBEDO, METALLIC);
	SPECULAR_LIGHT += LIGHT_COLOR * ATTENUATION * gloss * (mirrored + (1.0 - mirrored) * pow(1.0 - max(dot(LIGHT, h), 0.0), 5.0));
	// loose fibres catch the light at the edges
	SPECULAR_LIGHT += LIGHT_COLOR * ATTENUATION * 0.3 / PI * max(facing + 0.3, 0.0) * pow(1.0 - nv, 3.5) * loose * (1.0 - METALLIC) * (ALBEDO * 0.7 + 0.03);
}
