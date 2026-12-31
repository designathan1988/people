// One instance of the mesh is a bunch of sixteen strands. Each follows four guides. A combed strand gathers into its small and its big lock,
// waves, curls and frays; a measured one brings its own shape, point by point. Line for line as in studio/src/hair.glsl.js.

uniform sampler2D guides : filter_nearest, repeat_disable; // 20 points across, a guide a row; in the space of the person
uniform sampler2D rest : filter_nearest, repeat_disable; // the same in the head's rest place; w: length first, then the height over the skin
uniform sampler2D tags : filter_nearest, repeat_disable; // r: which side of the parting and of the shoulder (times 255); g: how much is left after the scissors
uniform sampler2D strands : filter_nearest, repeat_disable; // see pack_strands in studio/generator/build_crowd.py
uniform sampler2D shapes : filter_nearest, repeat_disable; // measured strands: offsets beside the guides, their size in w
uniform sampler2D fades : filter_nearest, repeat_disable; // beards: how much of each hair the style keeps
uniform mat4 head = mat4(1.0); // from the head's rest to the person: turns the strands' own offsets
uniform bool simulated = false; // false: the guides stand in the head's rest place
uniform bool is_beard = false;
uniform int bunch = 16; // strands in one instance
uniform int bends = 20; // points along each
uniform int texels = 5; // points of the picture a strand takes
uniform int measured = 0; // points of a measured strand
uniform int columns = 1;
uniform float flip = 1.0;
uniform float centimetre = 0.01;
uniform float width = 0.000105;
uniform float least = 1.0; // thinnest, in points of the picture
uniform float clump = 0.4;
uniform float bind = 0.3;
uniform float drift = 0.0;
uniform float wild = 0.0;
uniform float warp = 0.0; // 1: more bends over the round of the head, fewer down the length
uniform float lean = 0.1; // how unevenly locks tilt in the light
uniform float wave = 0.0;
uniform float wave_step = 6.0;
uniform float curl = 0.0;
uniform float curl_step = 4.0;
uniform float frizz = 0.05;
uniform float taper = 0.5;
uniform float tail_from = 0.0;
uniform vec3 root_colour = vec3(0.02);
uniform vec3 tip_colour = vec3(0.03);
uniform float reach = 0.0; // centimetres from the root to the tips' colour; a fringe is not all tip
uniform vec3 streak_colour = vec3(0.4, 0.2, 0.05);
uniform float streaks = 0.0;
uniform float grey = 0.0;
uniform float shine = 1.0;
uniform vec3 middle = vec3(0.0, 1.6, 0.0); // the head's middle, in the space of the person

uniform bool tight = false; // drawn back: it already lies on this head as it was measured
uniform bool solid = false; // every hair by itself stays outside of head, neck, shoulders, arms and clothes
uniform sampler3D head_field : filter_linear, repeat_disable;
uniform sampler3D worn_field : filter_linear, repeat_disable;
uniform mat4 parts[2]; // head, chest: rest to person
uniform vec4 head_box; // lowest corner and the size of a cell
uniform vec4 worn_box;

varying vec3 along;
varying vec3 outward;
varying vec4 own; // way along, its own number, centimetres from the root, its lock's number
varying vec3 cover; // how much of a point it fills; how much hair lies over it; how far below the top of the head it grows, centimetres

vec3 way_out(sampler3D f, vec3 u, vec3 e) {
	return normalize(vec3(textureLod(f, u + vec3(e.x, 0.0, 0.0), 0.0).r - textureLod(f, u - vec3(e.x, 0.0, 0.0), 0.0).r, textureLod(f, u + vec3(0.0, e.y, 0.0), 0.0).r - textureLod(f, u - vec3(0.0, e.y, 0.0), 0.0).r, textureLod(f, u + vec3(0.0, 0.0, e.z), 0.0).r - textureLod(f, u - vec3(0.0, 0.0, e.z), 0.0).r) + 1e-7);
}

vec3 outside(vec3 q, float room, float on) {
	{
		mat3 m = mat3(parts[0]);
		vec3 n = vec3(textureSize(head_field, 0));
		vec3 u = ((transpose(m) * (q - parts[0][3].xyz) - head_box.xyz) / head_box.w + 0.5) / n;
		if (all(greaterThan(u, 0.5 / n)) && all(lessThan(u, 1.0 - 0.5 / n))) {
			float d = textureLod(head_field, u, 0.0).r;
			if (d < room && !tight) {
				q += m * way_out(head_field, u, 1.0 / n) * min(room - d, 0.014) * on * smoothstep(0.02, 0.16, u.y);
			}
		}
	}
	mat3 m = mat3(parts[1]);
	vec3 n = vec3(textureSize(worn_field, 0));
	vec3 u = ((transpose(m) * (q - parts[1][3].xyz) - worn_box.xyz) / worn_box.w + 0.5) / n;
	if (all(greaterThan(u, 0.5 / n)) && all(lessThan(u, 1.0 - 0.5 / n))) {
		float d = textureLod(worn_field, u, 0.0).r;
		if (d < room + 0.003) {
			q += m * way_out(worn_field, u, 1.0 / n) * min(room + 0.003 - d, 0.014) * on * smoothstep(-0.026, -0.012, d);
		}
	}
	return q;
}

vec3 place(int g, int i) {
	vec3 p = texelFetch(guides, ivec2(i, g), 0).xyz;
	return simulated ? p : (head * vec4(p, 1.0)).xyz;
}

float height(int g, int i) {
	return texelFetch(rest, ivec2(i, g), 0).w;
}

// A guide's place and the way it runs, from one reading of its four nearest points.
void add_guide(int g, float w, float y, inout vec3 p, inout vec3 t, inout float high) {
	if (w <= 0.0) {
		return;
	}
	int i = clamp(int(y), 0, 18);
	float f = y - float(i);
	vec3 b = place(g, i);
	vec3 c = place(g, i + 1);
	vec3 a = i > 0 ? place(g, i - 1) : 2.0 * b - c;
	vec3 d = i < 18 ? place(g, i + 2) : 2.0 * c - b;
	vec3 q2 = 2.0 * a - 5.0 * b + 4.0 * c - d;
	vec3 q3 = 3.0 * b - a - 3.0 * c + d;
	p += w * 0.5 * (2.0 * b + (c - a) * f + q2 * f * f + q3 * f * f * f);
	t += w * 0.5 * ((c - a) + 2.0 * q2 * f + 3.0 * q3 * f * f);
	if (measured == 0) {
		high += w * (i < 2 ? height(g, 2) * y * 0.5 : mix(height(g, i), height(g, i + 1), f));
	}
}

vec3 rest_way(int g, int i) {
	return normalize(texelFetch(rest, ivec2(min(i + 1, 19), g), 0).xyz - texelFetch(rest, ivec2(max(i - 1, 0), g), 0).xyz + 1e-7);
}

vec3 three_bytes(float v) {
	return vec3(floor(v / 65536.0), floor(mod(v, 65536.0) / 256.0), mod(v, 256.0));
}

// Turns v as a is turned to b.
vec3 turned(vec3 v, vec3 a, vec3 b) {
	float c = dot(a, b);
	vec3 k = cross(a, b);
	return v * c + cross(k, v) + k * dot(k, v) / max(1.0 + c, 0.08);
}

// What a measured strand has beside its guides, in centimetres.
vec3 beside(int id, float o) {
	float y = clamp(o, 0.0, 1.0) * float(measured - 1);
	int i = min(int(y), measured - 2);
	ivec2 q = ivec2((id % columns) * measured + i, id / columns);
	vec4 a = texelFetch(shapes, q, 0) * 255.0;
	vec4 b = texelFetch(shapes, q + ivec2(1, 0), 0) * 255.0;
	return mix((a.xyz - 128.0) * exp2(a.w * 0.05), (b.xyz - 128.0) * exp2(b.w * 0.05), y - float(i)) * (0.02 / 127.0) * vec3(flip, 1.0, 1.0);
}

// Either side of a parting; before and behind the shoulder.
bool apart(int a, int b) {
	int s = a & 3;
	int t = b & 3;
	int f = a & 12;
	int k = b & 12;
	return (s != t && s != 2 && t != 2) || (f != k && f != 0 && k != 0);
}

void vertex() {
	// VERTEX: side of the strand, way along it, which of the instance's strands
	int id = INSTANCE_ID * bunch + int(VERTEX.z + 0.5);
	int first = id * texels;
	ivec2 at = ivec2(first % 1000, first / 1000);
	mat3 turn = mat3(head);
	vec4 t0 = texelFetch(strands, at, 0);
	vec4 t1 = texelFetch(strands, at + ivec2(1, 0), 0);
	ivec4 g = ivec4(vec4(floor(t0.x / 1024.0), mod(t0.x, 1024.0), floor(t0.y / 1024.0), mod(t0.y, 1024.0)) + 0.5);
	vec4 share = vec4(floor(t0.z / 4096.0), mod(t0.z, 4096.0), floor(t0.w / 4096.0), mod(t0.w, 4096.0)) / 4095.0;
	vec3 grows = (three_bytes(t1.x) - 128.0) / 127.0;
	vec3 n1 = three_bytes(t1.y) / 255.0;
	vec3 n2 = three_bytes(t1.z) / 255.0;
	vec3 n3 = three_bytes(t1.w) / 255.0;
	vec4 seed = vec4(n1, is_beard ? texelFetch(fades, ivec2(id % 1000, id / 1000), 0).r : n2.x);
	vec4 big = vec4(n2.yz, n3.xy);
	vec4 w = share;
	vec4 root_x = vec4(texelFetch(guides, ivec2(0, g.x), 0).xyz, height(g.x, 0));
	vec4 root_y = vec4(texelFetch(guides, ivec2(0, g.y), 0).xyz, height(g.y, 0));
	vec4 root_z = vec4(texelFetch(guides, ivec2(0, g.z), 0).xyz, height(g.z, 0));
	vec4 root_w = vec4(texelFetch(guides, ivec2(0, g.w), 0).xyz, height(g.w, 0));
	vec2 tag_x = texelFetch(tags, ivec2(0, g.x), 0).rg;
	vec2 tag_y = texelFetch(tags, ivec2(0, g.y), 0).rg;
	vec2 tag_z = texelFetch(tags, ivec2(0, g.z), 0).rg;
	vec2 tag_w = texelFetch(tags, ivec2(0, g.w), 0).rg;
	ivec4 side = ivec4(255.0 * vec4(tag_x.r, tag_y.r, tag_z.r, tag_w.r) + 0.5);
	for (int e = 1; e < 4; e++) { // nothing crosses the parting
		if (apart(side.x, side[e])) {
			w[e] = 0.0;
		}
	}
	w /= dot(w, vec4(1.0));
	vec4 lost = share - w;
	vec3 shift = lost.x * root_x.xyz + lost.y * root_y.xyz + lost.z * root_z.xyz + lost.w * root_w.xyz;
	if (!simulated) {
		shift = turn * shift;
	}
	float len = dot(w, vec4(root_x.w, root_y.w, root_z.w, root_w.w));
	float cut = dot(w, vec4(tag_x.g, tag_y.g, tag_z.g, tag_w.g));
	if ((cut < 0.98 && len * cut < 0.10) || (measured == 0 && seed.w <= 0.0)) {
		VERTEX = vec3(0.0, 0.0, 1.0); // cut away: every point in one place draws nothing
	} else {
		// the first two bends lie close to the root, or a hair would run straight through the round of the head; no two neighbours bend at the same place, but those of a braid or a curl
		float bend = floor(VERTEX.y * float(bends - 1) + 0.5);
		float whole = max(len * cut, 0.1);
		float h = bend < 0.5 ? 0.0 : bend < 1.5 ? min(0.25 / whole, 1.0 / float(bends - 1)) : mix(min(0.9 / whole, 2.0 / float(bends - 1)), 1.0, pow((max(bend - 2.0, 0.0) + (bend > 2.5 && bend < float(bends) - 1.5 ? (fract(seed.y * 13.7) * 0.9 - 0.45) * warp : 0.0)) / float(bends - 3), 1.0 + 0.65 * warp * smoothstep(10.0, 34.0, len * cut)));
		float along_ = h * cut;
		float hh = along_ * mix(1.0, (0.45 + 0.55 * pow(seed.z, 0.35)) * (0.80 + 0.20 * big.x), taper) * (measured > 0 ? seed.w : mix(0.30, 1.0, seed.w));
		float edge = measured > 0 ? big.w : seed.w;
		vec3 q = vec3(0.0);
		vec3 t = vec3(0.0);
		float y = hh * 19.0;
		float high = 0.0;
		add_guide(g.x, w.x, y, q, t, high);
		vec3 now_way = normalize(t + 1e-7);
		add_guide(g.y, w.y, y, q, t, high);
		add_guide(g.z, w.z, y, q, t, high);
		add_guide(g.w, w.w, y, q, t, high);
		t = normalize(t + 1e-7);
		vec3 up = turn[1];
		vec3 out_ = q - middle;
		out_ = normalize(out_ - up * min(dot(out_, up), 0.0));
		float fallen = max(0.0, 8.5 - dot(w.x * root_x.xyz + w.y * root_y.xyz + w.z * root_z.xyz + w.w * root_w.xyz - middle, up) / centimetre);
		vec3 rn = turn * (grows * vec3(flip, 1.0, 1.0));
		vec3 n = out_ * 0.8 + rn * 0.2 + turn[0] * 0.06;
		n = normalize(n - t * dot(n, t) + 1e-6);
		vec3 l = cross(t, n);
		vec3 d; // the way the strand runs here
		float s = hh * len;
		vec3 here;
		vec3 ahead;
		float gone; // from here to ahead, as a part of its length
		float a1 = seed.y * TAU;
		float a2 = big.x * TAU;
		if (measured > 0) {
			int i = clamp(int(y), 0, 18);
			vec3 rest_t = normalize(turn * mix(rest_way(g.x, i), rest_way(g.x, i + 1), y - float(i)) + 1e-7);
			float e = 0.5 / float(measured - 1);
			float low = min(along_, e);
			float more = min(cut - along_, e);
			// it turns with the lock as a whole, not with every wriggle of it; where a tip curls round there is no one way it runs
			int w0 = max(0, int(y) - 3);
			int w1 = min(19, int(y) + 4);
			vec3 broad = vec3(0.0);
			for (int k = w0; k <= w1; k++) {
				broad += rest_way(g.x, k);
			}
			broad /= float(w1 - w0 + 1);
			float near_ = max(smoothstep(6.0, 1.0, y), smoothstep(0.80, 0.45, length(broad)));
			rest_t = normalize(mix(normalize(turn * broad + 1e-7), rest_t, near_) + 1e-7);
			vec3 now_t = normalize(mix(normalize(place(g.x, w1) - place(g.x, w0) + 1e-7), now_way, near_) + 1e-7);
			now_t = seed.w < 0.02 ? rest_t : normalize(mix(rest_t, now_t, smoothstep(8.0, 16.0, len)) + 1e-7); // a short hair goes with the head
			float gather = 1.0; // where hair is tied its strands come together
			float knot = dot(share, vec4(height(g.x, 2), height(g.y, 2), height(g.z, 2), height(g.w, 2)));
			if (knot > 0.0) {
				float z = (hh - knot) * len;
				gather = z < 0.0 ? mix(0.12, 1.0, smoothstep(0.0, 7.0, -z)) : mix(0.12, 0.85, smoothstep(0.0, 14.0, z));
			}
			vec3 a = turned(turn * beside(id, along_ - low) * centimetre, rest_t, now_t) * gather;
			vec3 b = turned(turn * beside(id, along_ + more) * centimetre, rest_t, now_t) * gather;
			gone = (low + more) * seed.w;
			here = h == 0.0 ? a : h == 1.0 ? b : (a + b) * 0.5;
			ahead = here + b - a;
		} else {
			vec3 o = texelFetch(strands, at + ivec2(2, 0), 0).xyz;
			vec3 lock_ = texelFetch(strands, at + ivec2(3, 0), 0).xyz;
			vec3 big_lock = texelFetch(strands, at + ivec2(4, 0), 0).xyz;
			vec3 t_root = normalize(w.x * (place(g.x, 1) - place(g.x, 0)) + w.y * (place(g.y, 1) - place(g.y, 0)) + w.z * (place(g.z, 1) - place(g.z, 0)) + w.w * (place(g.w, 1) - place(g.w, 0)) + 1e-7);
			vec3 m = normalize(t_root * 0.5 - up + n * 0.4);
			vec3 side_o = turned(turn * (lock_ - o) * centimetre, t_root, m);
			vec3 side_big = turned(turn * (big_lock - lock_) * centimetre, t_root, m);
			vec3 side_0 = turned(shift + turn * o * centimetre, t_root, m);
			gone = 0.02;
			for (int turn_ = 0; turn_ < 2; turn_++) {
				float hx = hh + float(turn_) * gone;
				float sx = hx * len;
				float far = smoothstep(0.0, 1.0, sx / (0.45 * len + 1.5));
				float k_big = bind * far * mix(1.0, 0.8, smoothstep(0.8, 1.0, hx));
				float k_small = clump * smoothstep(0.0, 4.0, sx) * smoothstep(0.0, 0.35, hx) * mix(1.0, 0.82, smoothstep(0.7, 1.0, hx));
				if (tail_from > 0.0) {
					float z = hx * 19.0 / tail_from;
					float k = smoothstep(0.55, 1.0, z) * (1.0 - 0.5 * smoothstep(1.0, 1.8, z));
					k_small = mix(k_small, 0.85, k);
					k_big = mix(k_big, 0.93, k);
				}
				vec3 p = turned(side_0 + side_o * k_small + side_big * k_big, m, t);
				if (turn_ == 0) {
					here = p;
				} else {
					ahead = p;
				}
			}
			here += (l * (seed.x * 2.0 - 1.0) + n * (seed.z * 1.4 - 0.6)) * wild * min(s, 1.6) * centimetre;
			float s2 = s + gone * len;
			ahead += (l * (seed.x * 2.0 - 1.0) + n * (seed.z * 1.4 - 0.6)) * wild * min(s2, 1.6) * centimetre;
		}
		for (int e = 0; e < 2; e++) { // curls, waves and loose hairs, here and a little ahead
			float sx = s + float(e) * gone * len;
			vec3 p = vec3(0.0);
			if (drift > 0.0) {
				p += smoothstep(0.0, 7.0, sx) * drift * (l * (0.42 * sin(sx * 0.23 + a2) + 0.16 * sin(sx * 0.61 + a1)) + n * (0.30 * (big.y - 0.35) + 0.10 * sin(sx * 0.47 + a1 * 3.0)));
			}
			float cr = smoothstep(0.2, 2.6, sx);
			if (curl > 0.0) {
				float a = sx / curl_step * TAU * (seed.y > 0.5 ? 1.0 : -1.0) + a1 * 3.0 + (seed.x - 0.5) * 0.9;
				p += (l * cos(a) + n * sin(a)) * curl * cr * (0.70 + 0.6 * fract(seed.y * 7.7)) * (1.0 + 0.25 * (seed.z - 0.5));
			}
			if (wave > 0.0) {
				float v = sx / (wave_step * (0.85 + 0.3 * big.y)) * TAU + a2 + (seed.y - 0.5) * 1.3;
				p += (l * sin(v) + n * 0.45 * cos(v * 0.83 + 2.0)) * wave * cr * smoothstep(1.0, 9.0, sx);
			}
			if (frizz > 0.0) {
				float z = seed.z * seed.z * seed.z;
				float b = sx * 1.7 + seed.x * 40.0;
				p += (l * sin(b) + n * cos(b * 1.31 + seed.z * 20.0)) * frizz * (0.18 + 2.6 * z) * smoothstep(0.0, 4.0, sx);
				p += (l * sin(sx * 0.55 + seed.x * 31.0) + n * sin(sx * 0.43 + seed.z * 47.0)) * frizz * (0.7 + 3.0 * z) * smoothstep(1.0, 12.0, sx);
			}
			if (e == 0) {
				here += p * centimetre;
			} else {
				ahead += p * centimetre;
			}
		}
		d = normalize(t * gone * len * centimetre + ahead - here + 1e-8);
		float bit = 1.0 - smoothstep(2.0, 5.0, len * cut);
		float stub = 1.0 - smoothstep(0.2, 0.6, len * cut);
		float soon = bit * mix(smoothstep(0.0, 0.3, h), 1.0, stub); // a clipped hair stands off the skin along its own length, a stub as a whole
		float deep = measured > 0 ? 0.0 : big.z * max(high * 0.92 - 0.0016, 0.0);
		q += here - n * deep + rn * (measured > 0 ? 0.0009 * mix(1.0, 0.4, stub) * max(soon, smoothstep(0.0, 0.2, s)) * (1.0 - smoothstep(2.0, 5.0, s)) : (is_beard ? 0.0026 * smoothstep(0.0, 0.45, s) : 0.0010 * smoothstep(0.0, 1.0, s)) * (1.0 - smoothstep(5.0, 10.0, s)));
		if (solid) {
			// a hair of a few millimetres would lie wholly under the skin where a nape is fuller than the one it was cut on
			if (measured > 0) {
				q += rn * min(dot(here, here) / 0.09, 0.0014) * soon; // a head is round: what stands beside its guide would lie under the skin by the square of how far
			}
			q = outside(q, mix(0.0016 + 0.0040 * seed.x + 0.0030 * big.x, 0.0005 + 0.0010 * min(s, 1.5) * (0.5 + seed.x), bit), max(smoothstep(2.5, 8.0, s), soon * (1.0 - stub)));
		}
		vec3 pv = (VIEW_MATRIX * (MODEL_MATRIX * vec4(q, 1.0))).xyz;
		vec3 dv = normalize((VIEW_MATRIX * vec4(mat3(MODEL_MATRIX) * d, 0.0)).xyz);
		bool flat_view = PROJECTION_MATRIX[3][3] > 0.5;
		float px = abs(2.0 / (PROJECTION_MATRIX[1][1] * VIEWPORT_SIZE.y)) * (flat_view ? 1.0 : -pv.z);
		float wide = width * (0.72 + 0.56 * seed.x) * mix(1.0, 0.30, h * h * h) * mix(0.55, 1.0, smoothstep(0.0, 0.5, s)) * mix(0.55, 1.0, max(edge, smoothstep(1.0, 4.0, s)));
		cover = vec3(clamp(wide / max(px, 1e-9), 0.0, 1.0), measured > 0 ? big.z * 1.7 * smoothstep(0.0, 0.25, h) : deep / centimetre, fallen);
		vec3 to_eye = flat_view ? vec3(0.0, 0.0, 1.0) : -pv;
		pv += normalize(cross(to_eye, dv) + 1e-7) * VERTEX.x * max(wide, px * least * mix(1.0, 0.6, h * h * h) * mix(0.45, 1.0, max(smoothstep(0.2, 0.9, edge), smoothstep(1.0, 4.0, s))));
		along = dv;
		outward = normalize((VIEW_MATRIX * vec4(mat3(MODEL_MATRIX) * n, 0.0)).xyz);
		own = vec4(h, seed.x, s, seed.y);
		VERTEX = pv;
		NORMAL = outward;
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

// A narrow weak white glance, the coloured one from the far wall, and what passes through (Marschner, after Karis).
vec3 fibre(vec3 t, vec3 l, vec3 v, vec3 c, float s, float through, float blur, float tilt) {
	float cp;
	float cd;
	float al = radians(-3.5 + (s - 0.5) * 5.0) + tilt;
	float be = radians(6.5 + blur);
	float a = lobe(t, l, v, al, be * 0.8, cp, cd) * 0.25 * sqrt(max(0.5 + 0.5 * cp, 0.0)) * (0.0465 + 0.9535 * pow(1.0 - sqrt(max(0.5 + 0.5 * dot(l, v), 0.0)), 5.0));
	float b = lobe(t, l, v, -1.5 * al, be * 2.2, cp, cd);
	vec3 z = pow(c, vec3(0.8 / max(cd, 0.1))) * exp(17.0 * cp - 16.78);
	float d = lobe(t, l, v, -0.5 * al, be * 0.6, cp, cd);
	vec3 tt = pow(c, vec3(0.5 / max(cd, 0.1))) * exp(-3.65 * cp - 3.98);
	return vec3(a) * 0.36 * (0.35 + 1.3 * s) * shine + b * z * (0.4 + 1.4 * s) * shine * 0.19 + d * tt * through;
}

void fragment() {
	float near = clamp(cover.x * 2.2, 0.0, 1.0);
	float s = mix(0.5, own.y, mix(0.35, 1.0, near));
	float whole = own.z / max(own.x, 0.02);
	float small = reach > 0.0 ? step(dot(tip_colour, vec3(1.0)), 2.4 * dot(root_colour, vec3(1.0))) * (1.0 - smoothstep(3.0, 8.0, whole)) : 0.0; // a short hair, as in front of the ear, is not all root; dyed tips stay where they are
	vec3 c = mix(root_colour, tip_colour, reach > 0.0 ? mix(smoothstep(0.15, 0.85, (own.z + cover.z * smoothstep(0.0, 6.0, own.z) * smoothstep(14.0, 26.0, reach)) / reach), smoothstep(-0.2, 0.95, own.x), small) : smoothstep(0.10, 0.95, own.x));
	c = mix(c, streak_colour, streaks * smoothstep(0.45, 0.75, fract(own.w * 5.3 + s * 0.3)) * smoothstep(0.5, 4.0, own.z));
	c *= mix(0.74, 1.28, s) * mix(0.90, 1.10, fract(own.w * 9.1));
	c *= mix(0.42, 0.66, smoothstep(0.06, 0.34, dot(c, vec3(0.4)))); // light goes from hair to hair and gathers colour: what is asked for is what is seen in the end
	c = mix(c, mix(c, vec3(0.33, 0.322, 0.308), 0.40 + 0.60 * smoothstep(0.2, 0.8, grey)) * mix(0.74, 1.16, s) * mix(0.78, 1.12, fract(own.w * 13.7)), mix(grey, step(fract(own.y * 17.3 + own.w * 3.1) + 0.001, grey), near * 0.5)); // from afar white and dark hairs run together
	ALBEDO = max(c, vec3(1e-4));
#ifdef SHEER
	ALPHA = clamp(cover.x / least, 0.0, 1.0); // a hair finer than a point of the picture covers just that part of it
#endif
	vec3 t = normalize(along);
	NORMAL = normalize(normalize(outward) * 0.75 + normalize(VIEW - t * dot(VIEW, t)) * 0.45);
	ROUGHNESS = 0.45;
	// the sky lies on hair as a band, where the hairs turn from it to the eye; some locks catch more of it: without it black hair is a hole
	float band = pow(max(1.0 - pow(dot(t, normalize(VIEW + normalize(normalize(outward) + 0.7 * (VIEW_MATRIX * vec4(0.0, 1.0, 0.0, 0.0)).xyz))), 2.0), 0.0), 6.0);
	SPECULAR = sqrt(0.0144 + 0.10 * shine * band * mix(1.05, mix(0.35, 1.75, smoothstep(0.15, 0.85, fract(own.w * 7.7))), smoothstep(2.0, 6.0, whole)) * mix(0.7, 1.3, s)); // what a surface throws back grows with its square
	AO = (is_beard ? mix(0.72, 1.0, own.x) : mix(0.42, 1.0, smoothstep(0.0, mix(2.2, min(2.2, whole * 0.6), small), own.z))) * exp(-cover.y * mix(0.72, 0.22, smoothstep(0.02, 0.4, dot(c, vec3(0.4)))));
	AO_LIGHT_AFFECT = 0.35;
}

void light() {
	vec3 t = normalize(along);
	float st = sqrt(max(1.0 - pow(dot(LIGHT, t), 2.0), 0.0));
	float facing = dot(normalize(outward), LIGHT);
	float near = clamp(cover.x * 2.2, 0.0, 1.0);
	// hair in front of hair: the shadow map says whether, the way through the head's side says how much
	float deep = clamp(0.45 - facing * 0.9, 0.0, 1.0) + cover.y * 0.45;
	vec3 way = exp(-deep * vec3(1.6, 1.95, 2.3)) * mix(0.12, 1.0, ATTENUATION);
	DIFFUSE_LIGHT += LIGHT_COLOR / PI * way * st * (0.30 + max(dot(NORMAL, LIGHT), 0.0));
	float fair = clamp(dot(ALBEDO, vec3(0.4)), 0.0, 1.0);
	DIFFUSE_LIGHT += LIGHT_COLOR * (0.012 + 0.11 * fair) * exp(-(deep + 1.5 * (1.0 - ATTENUATION)) * (1.2 - fair)) * (0.6 + 0.4 * st); // light that wanders through fair hair into the shade
	SPECULAR_LIGHT += LIGHT_COLOR * way * min(fibre(t, LIGHT, VIEW, ALBEDO, mix(0.5, own.y, mix(0.35, 1.0, near)), 0.7, 9.0 * (1.0 - near), (own.w - 0.5) * lean + (own.y - 0.5) * 0.10), vec3(0.9)) * mix(0.25, 1.0, smoothstep(-0.1, 0.5, facing));
}
