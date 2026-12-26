shader_type spatial;
#include "people_common.gdshaderinc"

uniform sampler2D eye_map : filter_linear_mipmap_anisotropic, repeat_disable;
uniform vec3 iris_dark = vec3(0.012, 0.004, 0.002);
uniform vec3 iris_light = vec3(0.10, 0.042, 0.016);
uniform float iris_wide = 1.0;
uniform float pupil = 0.36;
uniform float veins = 0.5;
uniform float aged = 0.0;

varying float ring; // 0 at the edge of the pupil, 1 at that of the iris
varying float outside; // of the iris
varying vec3 across; // the far side of the bowl

void fragment() {
	vec2 u = vec2(UV.x, 1.0 - UV.y);
	vec2 e = (u - 0.5) * 3.2;
	float r = length(e);
	float x = r / (0.60 * iris_wide);
	vec2 dir = e / max(r, 1e-4);
	// the pupil widens: the fibres are read from where they would lie at rest
	float y = clamp((x - pupil) / (1.0 - pupil), 0.0, 1.0);
	float rest = x < 1.0 ? mix(0.33, 1.0, y) : x;
	vec2 at = dir * rest * 0.60 / 3.2 + 0.5;
	vec3 m = textureGrad(eye_map, vec2(at.x, 1.0 - at.y), dFdx(UV), dFdy(UV)).rgb;
	vec3 iris = mix(iris_dark, iris_light, m.r);
	iris = mix(iris, iris_light * vec3(1.15, 0.95, 0.75), smoothstep(0.5, 1.0, m.g) * 0.5);
	iris *= mix(0.55, 1.0, smoothstep(0.0, 0.5, m.g));
	iris = mix(vec3(dot(iris, vec3(0.3, 0.6, 0.1))), iris, 0.90) * 1.05;
	iris *= mix(1.0, 0.18, smoothstep(0.74, 1.0, x + 0.05 * (m.r - 0.5)));
	iris *= smoothstep(pupil - 0.025, pupil + 0.05, x) * 0.985 + 0.015;
	vec3 white = vec3(0.80, 0.755, 0.72) * mix(vec3(1.0), vec3(0.93, 0.80, 0.72), smoothstep(0.70, 1.35, r));
	white = mix(white, white * vec3(0.96, 0.92, 0.78), aged * 0.7);
	white = mix(white, vec3(0.55, 0.13, 0.10), texture(eye_map, UV).b * veins * 0.62);
	float inner = smoothstep(0.95, 1.4, -e.x * sign(UV2.x - 0.5));
	white = mix(white, vec3(0.62, 0.27, 0.22), inner * 0.6);
	white *= mix(1.0, 0.62, smoothstep(0.62, 1.45, abs(e.x))); // the ball turns away into its corners
	float lid = (1.0 - smoothstep(0.18, 0.95, e.y)) * 0.72 + 0.28;
	outside = smoothstep(0.97, 1.15, x);
	ring = smoothstep(pupil, 1.0, x);
	ALBEDO = mix(iris * 1.1, white * 0.86, outside) * lid;
	vec3 t;
	vec3 b;
	surface_frame(NORMAL, dFdx(VERTEX), dFdy(VERTEX), dFdx(u), dFdy(u), t, b);
	across = normalize(NORMAL * 0.25 - t * e.x - b * e.y);
	if (x < 1.0) { // the iris is a shallow bowl, so its far side catches the light
		NORMAL = normalize(NORMAL - (t * e.x + b * e.y) * 0.9 + (t * dir.x + b * dir.y) * (m.r - 0.5) * 0.4);
	}
	ROUGHNESS = 0.6;
	SPECULAR = 0.0; // the shine belongs to the cornea
	AO = lid;
	AO_LIGHT_AFFECT = 0.0;
}

void light() {
	if (LIGHT_IS_AREA) {
		DIFFUSE_LIGHT += LIGHT_AREA_DIFFUSE_MULTIPLIER * ATTENUATION * LIGHT_COLOR;
	} else {
		float nl = dot(NORMAL, LIGHT);
		float iris_light_ = max(nl * 0.75 + 0.25, 0.0) * (1.0 + 1.5 * pow(max(dot(across, LIGHT), 0.0), 2.5) * ring);
		DIFFUSE_LIGHT += LIGHT_COLOR * ATTENUATION / PI * mix(iris_light_, max((nl + 0.25) / 1.25, 0.0), outside);
	}
}
