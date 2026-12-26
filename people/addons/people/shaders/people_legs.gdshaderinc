// The legs are always inside a skirt: along the way out of the body every point of it is moved past thighs and shins, and the cloth spans from one to the other.
// The same lines are in LEGS, studio/src/scene.glsl.js.
uniform float leg_radius[9]; // from the hip over the knee to the ankle

// How far a point must go along `e` to be outside of both legs; `legs` holds hip, knee and ankle, left then right.
float past(vec3 p, vec3 e, vec3 legs[6], float lap) {
	float s = -1.0;
	for (int g = 0; g < 2; g++) {
		for (int k = 0; k < 2; k++) {
			vec3 a = legs[g * 3 + k];
			vec3 d = legs[g * 3 + k + 1] - a;
			vec3 w = p - a;
			float dd = dot(d, d);
			float de = dot(d, e);
			float u = clamp((dot(d, w) - de * dot(e, w)) / max(dd - de * de, 1e-5), 0.0, 1.0);
			float across = 1.0 - (k == 0 ? smoothstep(0.45, 0.90, abs(de) / sqrt(dd)) : smoothstep(0.72, 0.88, abs(de) / sqrt(dd)));  // a shin leans far back in a stride
			for (int i = 0; i < 3; i++) {
				float t = u * 4.0;
				float j = min(floor(t), 3.0);
				int o = k * 4 + int(j);
				float r = mix(leg_radius[o], leg_radius[o + 1], t - j) + lap;
				vec3 q = w - u * d;
				float c = -dot(e, q);
				float m = sqrt(max(dot(q, q) - c * c, 0.0));
				float x = c + (m < r * 0.7071 ? sqrt(r * r - m * m) : r * 1.41421 - m);
				if (m < r * 2.4) {
					s = max(s, mix(-0.05, x, across));
				}
				u = clamp(dot(w + x * e, d) / dd, 0.0, 1.0);
			}
		}
	}
	return s;
}

vec3 outside_legs(vec3 p, vec3 e, float on, vec3 legs[6], float lap) {
	float s = past(p, e, legs, lap);
	return p + e * on * 0.5 * (s + sqrt(s * s + 0.00012));
}
