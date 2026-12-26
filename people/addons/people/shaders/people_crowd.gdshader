shader_type spatial;
render_mode cull_disabled, specular_schlick_ggx, alpha_to_coverage;
// A whole person in one draw. The movement comes from two pictures: how each bone is turned, and where it is.
// INSTANCE_CUSTOM: row of the clip, row of the next clip, blend between them, how much of the person is there while the level changes.

#include "people_legs.gdshaderinc"

uniform sampler2D picture : source_color, filter_linear_mipmap, repeat_disable;
uniform sampler2D turns : filter_nearest, repeat_disable;
uniform sampler2D places : filter_nearest, repeat_disable;
uniform vec3 joints[20];
uniform float tall = 1.0; // this person's joints against those of the movement's body

// hair: what its strands look like laid out round the head (studio/generator/build_hair_far.py): light, cover, twice the angle they run at
uniform sampler2D strands : filter_linear_mipmap_anisotropic, repeat_enable;
uniform float strands_deep = 30.0; // centimetres from the crown to the lower edge of that picture
uniform float strands_rough = 0.2; // how far curls and locks stand out, centimetres
uniform float hair_flip = 1.0; // -1: worn as in a mirror
uniform float hair_length = 1.0;
uniform vec3 hair_root = vec3(0.02);
uniform vec3 hair_tip = vec3(0.03);
uniform float hair_grey = 0.0;

// a print too fine for the small picture: drawn here; the picture's own alpha says how much of it lies where
uniform int pattern = 0;
uniform vec3 print_more = vec3(0.0); // colour of the print less that of the cloth
uniform vec4 print_box = vec4(0.0); // where the garment lies in the picture: corner and size
uniform float print_metres = 1.0;

// where these bones stand in the pictures (KEEP in studio/generator/build_crowd.py)
const int PELVIS = 12;
const int THIGH = 16;
const int LEG[6] = { 16, 0, 4, 17, 1, 5 };

varying flat float is_hair;
varying flat float there;
varying vec3 at_rest; // hair: its place on the neutral head, centimetres
varying float tipped; // and how far along its strands that is
varying vec3 head_x;
varying vec3 head_y;

vec4 turn_at(int bone, int row) {
	return texelFetch(turns, ivec2(bone + (row % 50) * 20, row / 50), 0);
}

vec3 place_at(int bone, int row) {
	return texelFetch(places, ivec2(bone + (row % 50) * 20, row / 50), 0).xyz;
}

void bone_at(int bone, float row, out vec4 q, out vec3 p) {
	int i = int(row);
	float f = row - float(i);
	vec4 a = turn_at(bone, i);
	vec4 b = turn_at(bone, i + 1);
	q = normalize(mix(a, dot(a, b) < 0.0 ? -b : b, f));
	p = mix(place_at(bone, i), place_at(bone, i + 1), f);
}

vec3 rotated(vec4 q, vec3 v) {
	return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

void bone_now(int bone, vec4 row, out vec4 q, out vec3 p) {
	bone_at(bone, row.x, q, p);
	if (row.z > 0.001) {
		vec4 q2;
		vec3 p2;
		bone_at(bone, row.y, q2, p2);
		q = normalize(mix(q, dot(q, q2) < 0.0 ? -q2 : q2, row.z));
		p = mix(p, p2, row.z);
	}
}

void vertex() {
	vec3 v = vec3(0.0);
	vec3 n = vec3(0.0);
	vec3 e = vec3(VERTEX.x, 0.0, VERTEX.z - joints[PELVIS].z);
	vec3 out_ = vec3(0.0);
	bool hair = CUSTOM0.w == 1.0;
	vec3 hx = vec3(0.0);
	vec3 hy = vec3(0.0);
	bool skirted = CUSTOM0.w > 1.5; // a skirt, a dress or a coat, 2 and the metres it keeps from the legs: these hang from four bones, all else from two
	vec4 shares = vec4(CUSTOM0.z, 1.0 - CUSTOM0.z, 0.0, 0.0);
	vec4 bones = vec4(CUSTOM0.xy, 0.0, 0.0);
	if (skirted) {
		shares = vec4(shares.xy * (1.0 - CUSTOM1.z - CUSTOM1.w), CUSTOM1.zw);
		bones.zw = CUSTOM1.xy;
	}
	for (int k = 0; k < (skirted ? 4 : 2); k++) {
		float share = shares[k];
		if (share < 0.01) {
			continue;
		}
		int bone = int(bones[k] + 0.5);
		vec4 q;
		vec3 p;
		bone_now(bone, INSTANCE_CUSTOM, q, p);
		v += share * (p * tall + rotated(q, VERTEX - joints[bone]));
		n += share * rotated(q, NORMAL);
		out_ += share * rotated(q, e);
		if (hair) {
			hx += share * rotated(q, vec3(hair_flip, 0.0, 0.0));
			hy += share * rotated(q, vec3(0.0, 1.0, 0.0));
		}
	}
	if (skirted) {
		float hip = joints[THIGH].y;
		float on = 1.0 - smoothstep(hip - 0.119 * hip, hip + 0.018 * hip, VERTEX.y);
		if (on > 0.0) {
			vec3 legs[6];
			for (int i = 0; i < 6; i++) {
				vec4 q;
				bone_now(LEG[i], INSTANCE_CUSTOM, q, legs[i]);
				legs[i] *= tall;
			}
			v = outside_legs(v, normalize(out_), on, legs, CUSTOM0.w - 2.0);
		}
	}
	if (IN_SHADOW_PASS && !hair) {
		v -= normalize(n) * 0.010; // the simpler body that throws the shadow stays inside the one that is seen: where it stands out it would stain it
	}
	VERTEX = v;
	NORMAL = normalize(n + (UV.x < 0.75 && UV.y < 0.4375 && CUSTOM0.w != 1.0 ? vec3(0.0, 0.22, 0.0) : vec3(0.0))); // light goes round in skin: no hard shade below a chin
	is_hair = hair ? 1.0 : 0.0;
	there = INSTANCE_CUSTOM.w;
	at_rest = CUSTOM1.xyz;
	tipped = CUSTOM1.w;
	head_x = (MODELVIEW_MATRIX * vec4(hx, 0.0)).xyz;
	head_y = (MODELVIEW_MATRIX * vec4(hy, 0.0)).xyz;
}

varying vec3 runs; // the way the hair runs, or nothing
varying float under; // how much hair lies over it

// Where a place on the neutral head lies in the picture of the strands; MIDDLE and ROUND of build_hair_far.py.
vec2 laid_out(vec3 q) {
	float flat_ = length(q.xz);
	return vec2(atan(q.x, q.z) / TAU + 0.5, (q.y > 0.0 ? atan(flat_, q.y) * 10.0 : 15.708 - q.y) / strands_deep);
}

float cell(vec2 p) {
	return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

// Flowers and leaves as in people_cloth.gdshader, softened by the width of a point of the screen.
float printed(vec2 m, float soft) {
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
				if (pattern == 5) {
					o = max(o, smoothstep(0.003 + soft, -0.001 - soft, length(q) - z * (0.24 + 0.16 * b) * (0.62 + 0.38 * abs(cos(atan(q.y, q.x) * 2.5)))));
				} else {
					float w = z * 0.16 * sin(clamp((q.x / z + 0.42) / 0.84, 0.0, 1.0) * PI) * (0.75 + 0.5 * b);
					o = max(o, smoothstep(0.0006 + soft, -0.0004 - soft, abs(q.y) - w) * step(abs(q.x), z * 0.42));
				}
			}
		}
	}
	return o;
}

float print_here(vec2 m) {
	float wide = max(length(dFdx(m)), length(dFdy(m)));
	float far = pattern == 4 ? 0.10 : 0.30; // from far away a print is its own average
	float gone = smoothstep(0.017, 0.034, wide);
	if (gone >= 1.0) {
		return far;
	}
	if (pattern == 4) {
		vec2 g = m / 0.022;
		g.x += 0.5 * mod(floor(g.y), 2.0);
		return mix(smoothstep(0.0042 + wide * 0.5, 0.0036 - wide * 0.5, length((fract(g) - 0.5) * 0.022)), far, smoothstep(0.005, 0.011, wide));
	}
	return mix(printed(m, wide * 0.55), far, gone);
}

// four by four thresholds: with four samples a point the eye sees no grid
float speck(vec2 p) {
	return fract(52.9829189 * fract(dot(floor(p), vec2(0.06711056, 0.00583715))));
}

void fragment() {
	if (there < 1.0 && speck(FRAGCOORD.xy) >= there) {
		discard;
	}
	runs = vec3(0.0);
	under = 0.0;
	ALPHA = 1.0;
	ALPHA_SCISSOR_THRESHOLD = 0.42;
	ALPHA_ANTIALIASING_EDGE = 0.25;
	ALPHA_TEXTURE_COORDINATE = vec2(0.0);
	if (is_hair < 0.5) { // a coarse finger that is bent, or the inside of a collar, looks away from us: it would be black, and in its own shadow
		vec3 n = normalize(NORMAL);
		NORMAL = normalize(n - VIEW * min(dot(n, VIEW), 0.0) * 2.0);
	}
	LIGHT_VERTEX = VERTEX + normalize(NORMAL) * 0.022; // a simpler body throws the shadow: where it stands out of this one it would stain it
	if (is_hair > 0.5) {
		vec3 q = at_rest - vec3(0.0, 5.0, -1.5);
		vec2 u = laid_out(q);
		// the way round jumps at the back of the head: how fast the picture goes by is told by the place itself
		vec3 qx = dFdx(q);
		vec3 qy = dFdy(q);
		float flat_ = max(length(q.xz), 1.5);
		vec4 k = textureGrad(strands, u, vec2(dot(qx, vec3(q.z, 0.0, -q.x)) / (flat_ * flat_ * TAU), length(qx - vec3(q.z, 0.0, -q.x) / flat_ * dot(qx, vec3(q.z, 0.0, -q.x)) / flat_) / strands_deep), vec2(dot(qy, vec3(q.z, 0.0, -q.x)) / (flat_ * flat_ * TAU), length(qy - vec3(q.z, 0.0, -q.x) / flat_ * dot(qy, vec3(q.z, 0.0, -q.x)) / flat_) / strands_deep));
		vec3 n = normalize(NORMAL) * (FRONT_FACING ? 1.0 : -1.0);
		float open = k.g;
		open *= 1.0 - smoothstep(-0.05, 0.05, tipped / hair_length - 0.94 - (k.r - 0.5) * 0.30) * step(hair_length, 0.97); // what the scissors took
		// against the light a head of curls has no smooth edge: what lies low between them is seen through there
		float edge = abs(dot(n, VIEW));
		float curls = smoothstep(0.24, 0.42, strands_rough);
		open *= mix(1.0, smoothstep(0.0, 0.35, edge / (FRONT_FACING ? 0.26 : 0.14) - (0.55 - k.r) * 2.2 + 0.1), curls);
		// long ends are of many lengths: how long, every lock has from the picture's own light and dark round the head
		float lock_ = textureLod(strands, vec2(u.x * 3.0, 0.45), 0.0).r + 0.6 * textureLod(strands, vec2(u.x * 7.0 + 0.3, 0.55), 0.0).r - 0.8;
		open *= 1.0 - smoothstep(0.0, 0.08, tipped - 0.94 - lock_ * 0.30) * smoothstep(24.0, 36.0, strands_deep) * smoothstep(17.0, 24.0, u.y * strands_deep);
		ALPHA = open;
		ALPHA_TEXTURE_COORDINATE = u * vec2(textureSize(strands, 0));
		// east and south at this place, in the eye's space
		vec3 hz = cross(head_x, head_y) * hair_flip;
		vec3 east = vec3(q.z, 0.0, -q.x) / flat_;
		vec3 south = normalize(cross(east, normalize(q.y > 0.0 ? q : vec3(q.x, 0.0, q.z))) + 1e-5);
		vec2 two = k.ba * 2.0 - 1.0;
		float a = 0.5 * atan(two.y, two.x);
		vec3 w = east * cos(a) + south * sin(a);
		runs = head_x * w.x + head_y * w.y + hz * w.z;
		runs = normalize(runs - n * dot(runs, n) + 1e-5) * clamp(length(two) * 1.6, 0.2, 1.0);
		vec3 c = mix(hair_root, hair_tip, smoothstep(0.15, 0.85, tipped));
		c = mix(c, vec3(0.33, 0.322, 0.308) * 0.92, hair_grey);
		ALBEDO = c * k.r * 2.0;
		under = clamp((0.5 - k.r) * 2.0, 0.0, 1.0);
		vec3 o = normalize(vec3(q.x, max(q.y, 0.0), q.z) + 1e-5); // hair is lit as the round of the head it lies on, not as every bump of its skin
		n = normalize(mix(n, (head_x * o.x + head_y * o.y + hz * o.z) * (dot(n, head_x * o.x + head_y * o.y + hz * o.z) < 0.0 ? -1.0 : 1.0), 0.6));
		NORMAL = n;
		ROUGHNESS = 0.45;
		SPECULAR = 0.12;
		AO = mix(1.0, 0.55, under);
		AO_LIGHT_AFFECT = 0.35;
	} else {
		// an eye is two or three points of the screen: read sharper, or its iris melts into the skin
		bool eye = UV.x > 0.875 && UV.y > 0.4375 && UV.y < 0.5625;
		vec4 c = texture(picture, UV, eye ? -1.2 : mix(-0.5, 0.2, smoothstep(1.2, 3.0, length(fwidth(UV)) * 256.0)));
		ALBEDO = c.rgb;
		if (pattern > 3) {
			vec2 m = (UV - print_box.xy) / print_box.zw;
			if (all(greaterThan(m, vec2(0.0))) && all(lessThan(m, vec2(1.0)))) {
				ALBEDO = max(c.rgb + print_more * print_here(vec2(m.x, 1.0 - m.y) * print_metres) * c.a, vec3(0.0));
			}
		}
		ROUGHNESS = 0.75;
		SPECULAR = 0.35;
	}
}

float lobe(vec3 t, vec3 l, vec3 v, float al, float be, out float cp, out float cd) {
	float si = clamp(dot(l, t), -1.0, 1.0);
	float sr = clamp(dot(v, t), -1.0, 1.0);
	float ti = asin(si);
	float tr = asin(sr);
	float th = 0.5 * (ti + tr) - al;
	cd = cos(0.5 * (tr - ti));
	vec3 a = l - si * t;
	vec3 b = v - sr * t;
	cp = dot(a, b) / sqrt(max(dot(a, a) * dot(b, b), 1e-9));
	return exp(-th * th / (2.0 * be * be)) / (be * 2.5066) * cos(ti) / max(cd * cd, 0.35);
}

// Hair takes light as its strands do in people_hair_strands.gdshader; all else as the engine lights it.
void light() {
	float facing = dot(NORMAL, LIGHT);
	if (is_hair > 0.5) {
		vec3 t = normalize(runs + 1e-6);
		float sure = clamp(length(runs), 0.0, 1.0);
		float st = mix(0.85, sqrt(max(1.0 - pow(dot(LIGHT, t), 2.0), 0.0)), sure);
		vec3 n = normalize(NORMAL * 0.75 + normalize(VIEW - t * dot(VIEW, t)) * 0.45);
		float deep = clamp(0.45 - facing * 0.9, 0.0, 1.0) + under * 0.45;
		vec3 way = exp(-deep * vec3(1.6, 1.95, 2.3)) * mix(0.12, 1.0, ATTENUATION);
		DIFFUSE_LIGHT += LIGHT_COLOR / PI * way * st * (0.30 + max(dot(n, LIGHT), 0.0));
		float fair = clamp(dot(ALBEDO, vec3(0.4)), 0.0, 1.0);
		DIFFUSE_LIGHT += LIGHT_COLOR * (0.012 + 0.11 * fair) * exp(-(deep + 1.5 * (1.0 - ATTENUATION)) * (1.2 - fair)) * (0.6 + 0.4 * st);
		float cp;
		float cd;
		float be = radians(15.5);
		float white = lobe(t, LIGHT, VIEW, radians(-3.5), be * 0.8, cp, cd) * 0.25 * sqrt(max(0.5 + 0.5 * cp, 0.0)) * (0.0465 + 0.9535 * pow(1.0 - sqrt(max(0.5 + 0.5 * dot(LIGHT, VIEW), 0.0)), 5.0));
		float back = lobe(t, LIGHT, VIEW, radians(5.25), be * 2.2, cp, cd);
		vec3 own = pow(max(ALBEDO, vec3(1e-4)), vec3(0.8 / max(cd, 0.1))) * exp(17.0 * cp - 16.78);
		SPECULAR_LIGHT += LIGHT_COLOR * way * sure * min(vec3(white) * 0.36 + back * own * 0.21, vec3(0.9)) * mix(0.25, 1.0, smoothstep(-0.1, 0.5, facing));
	} else {
		float nl = max(facing, 0.0);
		float nv = max(dot(NORMAL, VIEW), 1e-4);
		vec3 h = normalize(VIEW + LIGHT);
		float lh = max(dot(LIGHT, h), 0.0);
		float f90 = 2.0 * lh * lh * ROUGHNESS - 0.5;
		DIFFUSE_LIGHT += LIGHT_COLOR / PI * ATTENUATION * nl * (1.0 + f90 * pow(1.0 - nv, 5.0)) * (1.0 + f90 * pow(1.0 - nl, 5.0));
		float a2 = pow(ROUGHNESS, 4.0);
		float nh = max(dot(NORMAL, h), 0.0);
		float d = nh * nh * (a2 - 1.0) + 1.0;
		float seen = 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2) + 1e-5);
		float mirrored = 0.16 * 0.35 * 0.35;
		SPECULAR_LIGHT += LIGHT_COLOR * ATTENUATION * nl * a2 / (PI * d * d) * seen * (mirrored + (1.0 - mirrored) * pow(1.0 - lh, 5.0));
	}
}
