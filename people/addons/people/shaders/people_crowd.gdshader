shader_type spatial;
render_mode cull_disabled, specular_schlick_ggx;
// A whole person in one draw. The movement comes from two pictures: how each bone is turned, and where it is.
// INSTANCE_CUSTOM: row of the clip, row of the next clip, blend between them, a number of the person's own.

#include "people_legs.gdshaderinc"

uniform sampler2D picture : source_color, filter_linear_mipmap, repeat_disable;
uniform sampler2D turns : filter_nearest, repeat_disable;
uniform sampler2D places : filter_nearest, repeat_disable;
uniform vec3 joints[20];
uniform float tall = 1.0; // this person's joints against those of the movement's body
uniform bool shaded_hair = true;

// where these bones stand in the pictures (KEEP in studio/generator/build_crowd.py)
const int PELVIS = 12;
const int THIGH = 16;
const int LEG[6] = { 16, 0, 4, 17, 1, 5 };

varying flat float is_hair;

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
	VERTEX = v;
	NORMAL = normalize(n + (UV.x < 0.75 && UV.y < 0.4375 && CUSTOM0.w != 1.0 ? vec3(0.0, 0.22, 0.0) : vec3(0.0))); // light goes round in skin: no hard shade below a chin
	is_hair = CUSTOM0.w == 1.0 ? 1.0 : 0.0;
}

void fragment() {
	// an eye is two or three points of the screen: read sharper, or its iris melts into the skin
	bool eye = UV.x > 0.875 && UV.y > 0.4375 && UV.y < 0.5625;
	vec4 c = texture(picture, UV, eye ? -1.2 : UV.y > 0.4375 ? -1.4 : -0.4); // and prints on cloth, or stripes pale into one colour
	if (is_hair > 0.5) {
		if (c.a < 0.35) {
			discard;
		}
		NORMAL = normalize(NORMAL * (FRONT_FACING ? 1.0 : -1.0));
	}
	LIGHT_VERTEX = VERTEX + normalize(NORMAL) * 0.022; // a simpler body throws the shadow: where it stands out of this one it would stain it
	ALBEDO = c.rgb;
	ROUGHNESS = is_hair > 0.5 ? 0.82 : 0.75;
	SPECULAR = is_hair > 0.5 ? 0.06 : 0.35;
}
