shader_type spatial;
render_mode cull_disabled;
// Lashes and brows, hair by hair. The mesh holds only each hair's line; the width is given here, always facing the camera.
// UV = across and along the hair, UV2 = its width in metres and its own number, TANGENT = its direction.
// The light on them is FUZZ_F of scene.glsl.js.
uniform vec3 colour = vec3(0.01, 0.006, 0.004);
uniform float dense = 1.0;
uniform float opaque = 0.92;
uniform float rooted = 0.75; // how much of a hair is seen where it leaves the skin: many roots side by side would draw a line

varying float fade;
varying float own;
varying vec3 along; // the hair's direction and the way out of the skin, as the camera sees them
varying vec3 outward;

void vertex() {
	vec3 eye = (inverse(MODEL_MATRIX) * vec4(CAMERA_POSITION_WORLD, 1.0)).xyz;
	float px = abs(distance(eye, VERTEX) * 2.0 / (PROJECTION_MATRIX[1][1] * VIEWPORT_SIZE.y));
	vec3 side = normalize(cross(eye - VERTEX, TANGENT));
	// a hair never gets thinner than a point of the picture; it fades instead
	VERTEX += side * (UV.x - 0.5) * max(UV2.x, px * 0.75);
	fade = clamp(UV2.x / (px * 0.75), 0.0, 1.0);
	own = UV2.y;
	along = MODELVIEW_NORMAL_MATRIX * TANGENT;
	outward = MODELVIEW_NORMAL_MATRIX * NORMAL;
}

void fragment() {
	if (own > dense) {
		discard;
	}
	vec3 t = normalize(along);
	vec3 g = normalize(outward);
	NORMAL = normalize(g + normalize(VIEW - t * dot(VIEW, t)) * 0.4);
	LIGHT_VERTEX = VERTEX + g * 0.0006; // out of the shadow of the skin it grows from
	ALBEDO = colour * mix(0.75, 1.3, fract(own * 7.3));
	ROUGHNESS = 0.5;
	SPECULAR = 0.0; // so dark a hair would show nothing but the sky it mirrors
	ALPHA = fade * opaque * (1.0 - smoothstep(0.55, 1.05, 1.0 - UV.y) * 0.8) * mix(rooted, 1.0, smoothstep(0.0, 0.3, 1.0 - UV.y));
}

void light() {
	vec3 t = normalize(along);
	float facing = dot(normalize(outward), LIGHT);
	float si = clamp(dot(LIGHT, t), -1.0, 1.0);
	DIFFUSE_LIGHT += LIGHT_COLOR / PI * ATTENUATION * sqrt(max(1.0 - si * si, 0.0)) * (0.35 + 0.65 * max(facing, 0.0));
	float th = 0.5 * (asin(si) + asin(clamp(dot(VIEW, t), -1.0, 1.0))) + 0.061; // the glance along a hair, tilted by its scales
	SPECULAR_LIGHT += LIGHT_COLOR * ATTENUATION * 0.005 * exp(-th * th / 0.022) * max(facing + 0.3, 0.0);
}
