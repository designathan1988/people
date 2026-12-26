shader_type spatial;
render_mode blend_premul_alpha, depth_draw_never, specular_schlick_ggx;
// Two things of the eye's edge in one mesh. Right half of the picture: the soft shade the lids lay on the ball, most of it from the upper one.
// Left half: the thread of water along the lower lid, which only adds its glance.

varying float water;
varying float inner; // the white turns into the pink fold beside the flesh of the corner: past the ball one would look into the head

void vertex() {
	if (UV.x <= 0.5) { // the water lies on the lid's rim, not in it
		VERTEX += normalize((inverse(MODEL_MATRIX) * vec4(CAMERA_POSITION_WORLD, 1.0)).xyz - VERTEX) * 0.0003;
	}
}

void fragment() {
	float v = 1.0 - UV.y; // from the lower lid to the upper
	if (UV.x > 0.5) {
		float x = abs((UV.x - 0.5) * 2.0 - 0.5) * 2.0;
		ALPHA = clamp(0.58 * pow(smoothstep(0.34, 1.0, v), 1.25) + 0.30 * smoothstep(0.45, 1.0, x) + 0.16 * (1.0 - smoothstep(0.0, 0.22, v)), 0.0, 0.86);
		EMISSION = vec3(0.10, 0.028, 0.022) * ALPHA * 0.10; // skin glows into its own shade
		SPECULAR = 0.0;
		water = 0.0;
		inner = smoothstep(0.775, 0.800, UV.x) * (1.0 - smoothstep(0.845, 0.875, UV.x));
		EMISSION *= 1.0 - inner;
		ALPHA = mix(ALPHA, 1.0, inner);
		ALBEDO = mix(vec3(0.50, 0.42, 0.40), vec3(0.44, 0.20, 0.18), smoothstep(0.79, 0.84, UV.x)) * inner;
	} else {
		ALPHA = 0.0;
		SPECULAR = 0.25;
		water = 1.0;
		inner = 0.0;
		ALBEDO = vec3(0.0);
	}
	ROUGHNESS = 0.18; // a thread: a sharper glance only flickers from point to point
	PREMUL_ALPHA_FACTOR = 1.0;
}

void light() {
	if (inner > 0.0 && !LIGHT_IS_AREA) {
		DIFFUSE_LIGHT += LIGHT_COLOR * ATTENUATION / PI * max(dot(NORMAL, LIGHT) * 0.7 + 0.3, 0.0);
	}
	if (water > 0.5 && !LIGHT_IS_AREA) {
		float h = max(dot(NORMAL, normalize(LIGHT + VIEW)), 0.0);
		SPECULAR_LIGHT += LIGHT_COLOR * ATTENUATION * (pow(h, 60.0) * 0.10 + 0.023 * smoothstep(0.2, 0.9, h));
	}
}
