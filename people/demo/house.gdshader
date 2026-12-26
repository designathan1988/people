shader_type spatial;
// A plain house front with windows, only to give the people a place to walk.
uniform float kind = 0.0;
uniform vec3 size = vec3(1.0);
varying vec3 at;
varying vec3 side;

void vertex() {
	at = VERTEX + size * 0.5;
	side = NORMAL;
}

void fragment() {
	vec3 wall = mix(vec3(0.62, 0.52, 0.40), vec3(0.50, 0.55, 0.58), fract(kind * 7.0));
	wall = mix(wall, vec3(0.66, 0.36, 0.26), step(0.72, fract(kind * 13.0)));
	ALBEDO = wall;
	ROUGHNESS = 0.9;
	if (side.z > 0.5) {
		float columns = floor(size.x / 2.4);
		vec2 cell = vec2(at.x / size.x * columns, at.y / 3.2);
		vec2 f = fract(cell);
		float soft = fwidth(cell.x) + 0.002;
		float ground_floor = step(cell.y, 1.0);
		vec2 low = mix(vec2(0.27, 0.30), vec2(0.08, 0.06), ground_floor);
		vec2 high = mix(vec2(0.73, 0.80), vec2(0.92, 0.80), ground_floor);
		vec2 in_ = smoothstep(low - soft, low + soft, f) * (1.0 - smoothstep(high - soft, high + soft, f));
		vec2 out_ = smoothstep(low - 0.05, low - 0.045, f) * (1.0 - smoothstep(high + 0.045, high + 0.05, f));
		float roof = step(size.y - 0.6, at.y);
		float glass = in_.x * in_.y * (1.0 - roof);
		float frame = out_.x * out_.y * (1.0 - roof);
		ALBEDO = mix(mix(wall, vec3(0.72, 0.71, 0.68), frame), vec3(0.025, 0.035, 0.045), glass);
		ALBEDO *= 1.0 - 0.25 * smoothstep(0.02, 0.0, abs(at.y - (size.y - 0.6)));
		ROUGHNESS = mix(0.9, 0.12, glass);
	}
}
