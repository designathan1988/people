shader_type spatial;
render_mode blend_add, depth_draw_never;
#include "people_common.gdshaderinc"
// The wet skin of the eye: only its glance is seen, the eye itself lies beneath.

varying float covers;
varying float off_iris;
varying float open_; // how much of the light the lids let through

void fragment() {
	vec2 u = vec2(UV.x, 1.0 - UV.y);
	float d = length((u - 0.5) * 3.2);
	off_iris = smoothstep(0.62, 0.80, d);
	open_ = 1.0 - smoothstep(0.35, 0.95, (u.y - 0.5) * 3.2);
	vec3 p = vec3(UV2 * 20.0, 1.0) * 7.0;
	NORMAL = normalize(NORMAL + off_iris * 0.045 * vec3(fbm(p, 3), fbm(p + 9.0, 3), fbm(p + 4.0, 3)));
	ALBEDO = vec3(0.0);
	ROUGHNESS = mix(0.03, 0.10, off_iris);
	SPECULAR = 0.26 * open_;
	ALPHA = 1.0;
	covers = min(1.0, pow(0.003 / max(length(dFdx(VERTEX)), 0.0001), 2.0)); // from afar the window is less than a point of the screen: no spark
}

// Every lamp shows as a crisp window with round corners: what makes an eye look back.
void light() {
	vec3 r = reflect(-VIEW, NORMAL);
	float ahead = dot(r, LIGHT);
	if (ahead > 0.0 && !LIGHT_IS_AREA) {
		vec3 side = normalize(cross((VIEW_MATRIX * vec4(0.0, 1.0, 0.0, 0.0)).xyz, LIGHT) + vec3(1e-5, 0.0, 0.0));
		vec2 h = abs(vec2(dot(r, side), dot(r, cross(LIGHT, side))) / max(ahead, 0.05)) - vec2(0.13, 0.19);
		float lit = 1.0 - smoothstep(-0.015, 0.035, length(max(h, vec2(0.0))) + min(max(h.x, h.y), 0.0));
		// the shadow of a lock or a brow does not put it out altogether
		float reach = LIGHT_IS_DIRECTIONAL ? mix(0.3, 1.0, ATTENUATION) : ATTENUATION;
		SPECULAR_LIGHT += LIGHT_COLOR * reach * lit * covers * 0.72 * mix(1.0, 0.45, off_iris) * smoothstep(0.15, 0.6, open_) * smoothstep(-0.1, 0.2, dot(NORMAL, LIGHT));
	}
}
