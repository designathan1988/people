shader_type spatial;
render_mode cull_disabled, specular_schlick_ggx;
// Flat locks for a mesh on a skeleton (medium.glb and far.glb used on their own, without the crowd).

uniform sampler2D picture : source_color, filter_linear_mipmap, repeat_disable;
uniform vec4 tint : source_color = vec4(1.0);

void fragment() {
	vec4 c = texture(picture, UV) * tint;
	ALBEDO = c.rgb;
	ALPHA = c.a;
	ALPHA_SCISSOR_THRESHOLD = 0.35;
	ROUGHNESS = 0.82;
	SPECULAR = 0.06;
	RIM = 0.1;
	RIM_TINT = 0.8;
}
