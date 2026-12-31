shader_type spatial;
render_mode sss_mode_skin, diffuse_burley, specular_schlick_ggx;
#include "people_common.gdshaderinc"

uniform sampler2D beard_map : filter_linear_mipmap, repeat_disable, hint_default_black; // how much of the skin the beard covers
uniform vec3 beard_seen = vec3(0.02);
uniform sampler2D pigment_young : filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D pigment_old : filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D relief_young : filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D relief_old : filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D marks : filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D photo : filter_linear_mipmap_anisotropic, repeat_disable, hint_default_black; // what this person's own skin has more or less of melanin and blood
uniform bool is_face = true;
uniform vec2 tone = vec2(0.55, 0.85);
uniform float freckles = 0.0;
uniform float aged = 0.1;
uniform float pores = 0.8;
uniform float oil = 0.35;
uniform float stubble = 0.0;
uniform float gloss = 0.0;
uniform float lipstick = 0.0;
uniform float blush = 0.0;
uniform float eye_shadow = 0.0;
uniform float scalp = 0.0;
uniform vec3 lip_colour = vec3(0.25, 0.03, 0.035);
uniform vec3 shadow_colour = vec3(0.07, 0.03, 0.025);
uniform vec3 beard_colour = vec3(0.02);
uniform vec3 hair_colour = vec3(0.02);
// how deep the skin folds as the face moves: the smile's line, the corner of the eye, the forehead, between the brows; and the bridge of the nose
instance uniform vec4 fold = vec4(0.0);
instance uniform float sneer = 0.0;

vec3 pigment(float melanin, float blood) {
	blood /= 1.0 + 0.45 * max(melanin - 0.4, 0.0);
	return vec3(0.875, 0.774, 0.672) * exp(-melanin * vec3(0.56, 0.82, 1.06) - blood * vec3(0.045, 0.42, 0.34));
}

float spot(vec2 s, vec2 at, vec2 size) {
	vec2 d = (s - at) / size;
	return exp(-dot(d, d));
}

// Places round the eye and in the nose, centimetres of the neutral head and the drawing. The same lines are in PLACES, studio/src/scene.glsl.js.
// The upper lid from its edge to over its fold: a closed lid is drawn smooth, its fold is in its shape.
float lid_of(vec2 p) {
	p.x = abs(p.x);
	float h = p.y - 3.99 + 0.36 * (p.x - 3.25) * (p.x - 3.25);
	return smoothstep(-0.12, 0.02, h) * (1.0 - smoothstep(0.55, 0.95, h)) * (1.0 - smoothstep(1.30, 1.62, abs(p.x - 3.2)));
}

// The red flesh in the inner corner of the eye.
float flesh_of(vec2 p) {
	vec2 q = (vec2(abs(p.x), p.y) - vec2(1.98, 3.35)) / vec2(0.24, 0.18);
	float d = dot(q, q);
	return exp(-d * d);
}

// How deep in a nostril.
float nostril_of(vec2 u) {
	return 1.0 - smoothstep(0.0035, 0.0115, length(vec2(abs(u.x - 0.4) - 0.0335, u.y - 0.645)));
}

// `soft`: where the drawing is laid smooth; `ear`: its blood shows less than its thin skin glows
vec3 skin_colour(vec3 a, vec4 b, vec2 u, float hollow, float soft, float ear) {
	float fair = smoothstep(1.6, 0.3, tone.x); // fair skin hides nothing: its patches show more
	float melanin = tone.x * a.r * 2.0 + (a.r - 0.53) * 0.45 * fair;
	float blood = tone.y * (a.g + (a.g - 0.285) * 1.1 * fair) * 3.0;
	float lip = is_face ? b.r : 0.0;
	melanin += smoothstep(1.0 - freckles, 1.25 - freckles, b.g * 1.15) * step(0.001, freckles) * (0.38 + 0.25 * tone.x);
	blood = mix(blood, tone.y * (0.55 + a.g * 2.7) + 0.45, lip * 0.9);
	melanin = mix(melanin, tone.x * (0.62 + a.r * 0.62) + 0.17, lip);
	if (is_face) {
		vec2 at = vec2(u.x, 1.0 - u.y);
		vec2 own = mix(texture(photo, at).rg, textureLod(photo, at, 4.5).rg, soft) - 0.50196;
		own.y *= 1.0 - 0.62 * ear;
		melanin += tone.x * own.x * 4.0;
		blood += tone.y * own.y * 4.0;
	} else {
		melanin = mix(melanin, 0.10 + tone.x * 0.22, b.r);
	}
	vec3 c = pigment(max(melanin, 0.0), max(blood, 0.0));
	if (is_face) {
		vec2 q = (u - vec2(0.0, 0.2)) / 0.8;
		vec2 s = vec2(abs(q.x - 0.5), q.y);
		c = mix(c, c * vec3(1.02, 0.66, 0.66), spot(s, vec2(0.215, 0.585), vec2(0.085, 0.055)) * blush);
		c = mix(c, shadow_colour, smoothstep(0.0, 0.35, spot(s, vec2(0.148, 0.742), vec2(0.062, 0.024))) * eye_shadow * 0.65);
		c = mix(c, lip_colour * (0.55 + 0.5 * hollow), lip * lipstick * 0.88);
		c = mix(c, mix(c * vec3(0.80, 0.82, 0.86), beard_colour, 0.35 + 0.5 * max(smoothstep(0.5, 0.9, b.b), clamp(stubble - 1.0, 0.0, 1.0))), clamp(b.b * stubble, 0.0, 1.0) * (0.75 + 0.10 * clamp(stubble - 1.0, 0.0, 1.0)));
		c = mix(c, mix(c * 0.45, hair_colour * 0.75 + c * 0.06 * (2.0 - max(scalp, 1.0)), 0.80 + 0.18 * max(scalp - 1.0, 0.0)), smoothstep(0.06, 0.60, b.a) * min(scalp, 1.0));
	}
	return c;
}

// a fold along a line: deepest in the middle, running out at both ends
float crease(vec2 p, vec2 a, vec2 b, float w) {
	vec2 q = b - a;
	float t = dot(p - a, q) / dot(q, q);
	float e = clamp(t, 0.0, 1.0);
	float d = length(p - a - q * e);
	return exp(-d * d / (w * w)) * smoothstep(0.0, 0.30, e) * (1.0 - smoothstep(0.62, 1.0, e));
}

float along(vec2 p, vec2 a, vec2 b) {
	vec2 q = b - a;
	return length(p - a - q * clamp(dot(p - a, q) / dot(q, q), 0.0, 1.0));
}

// Depth of the folds at a place of the neutral head, centimetres. The same lines are in FOLDS, studio/src/scene.glsl.js.
float folds(vec2 at) {
	vec2 p = vec2(abs(at.x), at.y) + 0.05 * vec2(sin(at.y * 3.1 + at.x * 1.3), sin(at.x * 2.7 - at.y * 1.9));
	float h = 0.0;
	float d = min(min(along(p, vec2(1.95, -0.50), vec2(2.60, -1.7)), along(p, vec2(2.60, -1.7), vec2(3.20, -3.0))), along(p, vec2(3.20, -3.0), vec2(3.60, -4.5)));
	float win = (1.0 - smoothstep(-1.6, -0.3, p.y)) * smoothstep(-5.2, -3.3, p.y);
	h -= fold.x * win * (0.095 * exp(-d * d / 0.085) - 0.075 * exp(-pow((d - 0.75) / 0.50, 2.0)) * smoothstep(-0.1, 0.4, p.x - 1.95 - (-0.5 - p.y) * 0.40));
	for (int i = 0; i < 4; i++) {
		float a = 0.62 - float(i) * 0.42;
		vec2 c = vec2(5.0, 3.35);
		h -= fold.y * 0.020 * crease(p, c, c + vec2(cos(a), sin(a)) * (1.7 - 0.15 * float(i)), 0.10);
	}
	d = abs(p.y - (1.72 + 0.11 * (p.x - 3.0) * (p.x - 3.0)));
	h -= fold.y * 0.022 * exp(-d * d / 0.022) * smoothstep(1.5, 2.4, p.x) * (1.0 - smoothstep(3.7, 4.8, p.x));
	for (int i = 0; i < 3; i++) {
		float k = float(i);
		d = abs(at.y - (6.95 + k * 0.92 + 0.12 * sin(at.x * 1.15 + k * 1.7) - 0.035 * p.x * p.x * (0.5 + 0.2 * k)));
		h -= fold.z * (0.034 - 0.006 * k) * exp(-d * d / 0.030) * (1.0 - smoothstep(2.0, 4.4, p.x)) * (0.7 + 0.3 * sin(at.x * 2.3 + k * 2.0));
	}
	h -= fold.w * (0.040 * crease(p, vec2(0.46, 4.45), vec2(0.78, 6.6), 0.17) + 0.030 * crease(p, vec2(1.05, 5.5), vec2(1.35, 6.7), 0.15) + 0.018 * crease(at, vec2(-0.8, 4.25), vec2(0.8, 4.25), 0.13));
	h -= sneer * 0.022 * (crease(p, vec2(0.62, 3.15), vec2(1.40, 2.25), 0.10) + crease(p, vec2(0.64, 2.55), vec2(1.48, 1.60), 0.10));
	return h * (1.0 + 0.9 * aged);
}

// turns the normal by a height in metres
vec3 creased(vec3 n, vec3 dpx, vec3 dpy, float h) {
	vec3 r = cross(dpy, n);
	vec3 s = cross(n, dpx);
	float d = dot(dpx, r);
	return normalize(abs(d) * n - sign(d) * (dFdx(h) * r + dFdy(h) * s));
}

void vertex() {
	POSITION = layered((MODELVIEW_MATRIX * vec4(VERTEX, 1.0)).xyz, PROJECTION_MATRIX, 0.018 - 0.066 * COLOR.g); // FORE and VEIL in people_composer.gd
}

void fragment() {
	vec2 u = vec2(UV.x, 1.0 - UV.y);
	vec4 b = texture(marks, UV);
	vec3 a = mix(texture(pigment_young, UV).rgb, texture(pigment_old, UV).rgb, aged);
	vec3 r = mix(texture(relief_young, UV).rgb, texture(relief_old, UV).rgb, aged);
	vec2 place = (UV2 - 0.5) * 20.0; // centimetres of the neutral head
	bool front = is_face && u.y > 0.2; // below lies the back of the head
	float soft_lid = 0.0;
	float flesh = 0.0;
	float ear = is_face ? smoothstep(6.7, 7.3, abs(place.x)) : 0.0;
	a.g = mix(a.g, 0.285 + (a.g - 0.285) * 0.4, ear);
	if (front) {
		soft_lid = lid_of(place);
		flesh = flesh_of(place);
		// only the pores stay
		a = mix(a, mix(textureLod(pigment_young, UV, 6.5).rgb, textureLod(pigment_old, UV, 6.5).rgb, aged) + (a - mix(textureLod(pigment_young, UV, 1.6).rgb, textureLod(pigment_old, UV, 1.6).rgb, aged)) * 0.3 + vec3(0.0, 0.04, 0.0), soft_lid * 0.9);
		r.xy = mix(r.xy, 0.5 + (r.xy - mix(textureLod(relief_young, UV, 1.6).rg, textureLod(relief_old, UV, 1.6).rg, aged)) * 0.2, soft_lid);
		r.z = mix(r.z, 1.0, soft_lid * 0.9);
		r.z = min(r.z, 1.0 - 0.98 * nostril_of(u));
	}
	vec3 m = vec3((r.xy * 2.0 - 1.0) * pores, 1.0);
	// half of the relief as the eye sees it, half as the light that creeps under the skin evens it: a glance along the skin must not glitter on every pore
	vec2 soft = (mix(textureLod(relief_young, UV, 3.0).rg, textureLod(relief_old, UV, 3.0).rg, aged) * 2.0 - 1.0) * pores * (1.0 - soft_lid);
	m.xy = mix(soft, m.xy, 0.5 + 0.2 * (is_face ? b.r : 0.0));
	m.z = sqrt(max(1.0 - dot(m.xy, m.xy), 0.05));
	vec3 n = bumped(NORMAL, dFdx(VERTEX), dFdy(VERTEX), dFdx(u), dFdy(u), m);
	float deep = 0.0;
	if (is_face && dot(fold, vec4(1.0)) + sneer > 0.0) {
		deep = front ? folds(place) : 0.0;
		n = creased(n, dFdx(VERTEX), dFdy(VERTEX), deep * 0.0096);
	}
	if (flesh > 0.01) {
		n = creased(n, dFdx(VERTEX), dFdy(VERTEX), flesh * (0.050 + 0.0022 * sin(place.x * 71.0 + 2.0 * sin(place.y * 39.0)) * sin(place.y * 83.0 + place.x * 31.0)) * 0.0096);
	}
	float lip = is_face ? b.r : 0.0;
	float dark = min(-deep * 3.6, 0.24);
	ALBEDO = skin_colour(a, b, u, r.z, soft_lid * 0.9, ear) * smoothstep(-0.05, 0.5, r.z) * (deep < 0.0 ? 1.0 - dark * vec3(0.7, 1.0, 1.0) : vec3(1.0));
	float point = abs(2.0 / (PROJECTION_MATRIX[1][1] * VIEWPORT_SIZE.y)) * (PROJECTION_MATRIX[3][3] > 0.5 ? 1.0 : -VERTEX.z); // metres in one point of the screen
	if (is_face) { // from some metres off the hairs of a beard are finer than a point: the skin shows them
		ALBEDO = mix(ALBEDO, beard_seen, texture(beard_map, UV).r * smoothstep(0.0010, 0.0035, point));
	}
	float wet = is_face ? smoothstep(0.35, 0.75, COLOR.r) : 0.0; // the edge of the lids: COLOR.r is 1 at 1.4 cm from the middle of the eye, 0 at 1.8
	ALBEDO = mix(ALBEDO, mix(ALBEDO * vec3(0.62, 0.36, 0.34), vec3(0.25, 0.075, 0.065) * mix(1.0, 0.5, smoothstep(1.0, 2.8, tone.x)), 0.72), wet * mix(0.88, 0.62, smoothstep(3.45, 3.75, place.y)));
	ALBEDO = mix(ALBEDO, vec3(0.48, 0.135, 0.115) * mix(1.0, 0.50, smoothstep(0.8, 2.8, tone.x)), flesh * 0.85);
	float rough = clamp(a.b - oil * 0.13 + 0.05 * (1.0 - oil), 0.2, 0.9);
	rough = mix(rough, 0.34, max(wet, flesh) * 0.8);
	rough = mix(rough, rough * mix(1.0, 0.45, gloss), lip);
	rough *= mix(1.0, 0.55, mix(0.3, 0.45, lip * gloss)); // skin shines twice, once sharper; the engine has one shine for both
	rough = is_face ? mix(rough, 0.80, smoothstep(0.06, 0.60, b.a) * min(scalp, 1.0)) : mix(rough, 0.24, b.r);
	float bend = length(fwidth(n));
	ROUGHNESS = clamp(sqrt(rough * rough + min(bend * bend * 0.9, 0.22)), 0.16, 1.0);
	SPECULAR = (0.42 + 0.1 * lip) * smoothstep(0.1, 0.55, r.z);  // nothing shines inside a nostril
	NORMAL = n;
	AO = mix(0.15, 1.0, r.z);
	AO_LIGHT_AFFECT = mix(1.0, 0.3, smoothstep(0.1, 0.55, r.z));
	if (front) { // light comes through what is thin, the ears; more of it through fair skin
		float thin = smoothstep(7.4, 8.6, abs(place.x)) * (1.0 - smoothstep(4.8, 6.2, place.y)) * smoothstep(-3.2, -1.6, place.y);
		BACKLIGHT = vec3(0.09, 0.024, 0.014) * thin * mix(1.0, 0.35, smoothstep(0.8, 2.6, tone.x));
	}
	SSS_STRENGTH = (is_face ? 0.40 : 0.30) * smoothstep(0.1, 0.55, r.z) * (1.0 - smoothstep(0.0011, 0.0021, point)); // from some metres off light creeps less than a point, and the engine draws stripes instead
}
