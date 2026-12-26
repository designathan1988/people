shader_type spatial;
render_mode cull_disabled, specular_schlick_ggx;
#include "people_common.gdshaderinc"

uniform bool is_teeth = false;
uniform float yellow = 0.12;

void fragment() {
	vec2 own = (UV2 - 0.5) * 20.0; // depth and height on the neutral head, centimetres
	float deep = smoothstep(5.0, 9.4, own.x);
	vec3 c;
	if (is_teeth) {
		float tip = smoothstep(0.9, 0.25, abs(own.y + 3.25));
		c = mix(vec3(0.70, 0.63, 0.53), vec3(0.62, 0.50, 0.34), yellow) * mix(vec3(0.82, 0.62, 0.46), vec3(1.0), tip);
		ROUGHNESS = 0.12;
	} else {
		float bud = value_noise(vec3(UV * 170.0, 3.0));
		c = mix(vec3(0.47, 0.13, 0.115), vec3(0.60, 0.22, 0.19), value_noise(vec3(UV * 40.0, 1.0)));
		c = mix(c, vec3(0.66, 0.30, 0.265), smoothstep(7.8, 9.2, own.x)) * (0.90 + 0.20 * bud);
		ROUGHNESS = 0.30;
	}
	c *= is_teeth ? vec3(1.08, 0.98, 0.90) : vec3(1.18, 0.92, 0.84); // what light gets in here has come off lips and cheeks: the blue of the sky is gone
	ALBEDO = c * mix(0.12, 0.92, deep);
	SPECULAR = 0.5 * deep;
	AO = mix(mix(0.05, 0.75, deep), 1.0, 0.55 * smoothstep(8.2, 9.4, own.x)); // the front of the mouth is lit through the lips
	AO_LIGHT_AFFECT = 0.6;
	SSS_STRENGTH = 0.05;
}
