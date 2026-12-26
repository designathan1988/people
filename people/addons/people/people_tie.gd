class_name PeopleTie
extends RefCounted
## Hair that is tied and hair that hangs, for one head of guides at rest. The same as studio/src/tie.js, and fall() and neighbours() in hair.js.

const K: int = 20
const KIN: int = 6


## Every lock long enough runs over the head to the knot and falls from there. Returns for each guide how far along it the knot is; 0 where it stays loose.
static func tie(store: PeopleStore, r: PackedVector3Array, seg: PackedFloat32Array, fits: PackedVector3Array, how: Dictionary, left: PackedFloat32Array) -> PackedFloat32Array:
	var out: PackedFloat32Array = PackedFloat32Array()
	var count: int = int(r.size() / float(K))
	out.resize(count)
	var a: float = -0.75 + 1.75 * PeopleTailor.number(how, "high", 0.55)
	var s: float = PeopleTailor.number(how, "side", 0.0) * 1.1
	var c: Vector3 = Vector3(0, 4, -1) * fits[0] + fits[1]
	var way: Vector3 = Vector3(sin(s) * cos(a), sin(a), -cos(s) * cos(a))
	var far: float = 0.06
	for i: int in 60:
		if store.skin_distance(c + way * far, fits, 0).w >= 0.012:
			break
		far += 0.004
	var knot: Vector3 = c + way * far
	for g: int in count:
		var o: int = g * K
		var length: float = 0.0
		for k: int in range(1, K):
			length += seg[o + k]
		var turn: float = g * 2.39996
		var wide: float = 0.013 * sqrt(float((g * 7) % count) / count)
		var end: Vector3 = knot + Vector3(cos(turn) * wide, sin(turn) * wide, 0.0)
		var path: PackedVector3Array = PackedVector3Array()
		var on: float = 0.0
		for m: int in 25:
			var t: float = m / 24.0
			var p: Vector3 = r[o].lerp(end, t)
			for i: int in 4:
				var d: Vector4 = store.skin_distance(p, fits, 0)
				var e: float = 0.0035 + 0.0035 * t - d.w
				if e > 0.0:
					p += Vector3(d.x, d.y, d.z) * e
			if m > 0:
				on += p.distance_to(path[m - 1])
			path.append(p)
		if length * left[g] < on * 0.55:
			continue
		var step: float = maxf(0.002, length - on) / 40.0
		var x: Vector3 = end
		for m: int in range(1, 41):
			var k: float = 1.0 - exp(-m * step / 0.045)
			x += Vector3(way.x * (1.0 - k) + cos(turn) * wide * 3.0 * k, way.y * (1.0 - k) - k, way.z * (1.0 - k) + sin(turn) * wide * 3.0 * k).normalized() * step
			path.append(x)
		var i: int = 0
		var done: float = 0.0
		var want: float = 0.0
		for k: int in range(1, K):
			want += seg[o + k]
			while i < path.size() - 2 and done + path[i].distance_to(path[i + 1]) < want:
				done += path[i].distance_to(path[i + 1])
				i += 1
			r[o + k] = path[i].lerp(path[i + 1], minf(1.0, (want - done) / maxf(path[i].distance_to(path[i + 1]), 1e-6)))
		out[g] = minf(1.0, on / length)
	return out


## A haircut is drawn lying on somebody's shoulders. Only its own waves are kept: where it leaves the head each lock hangs straight down.
static func fall(r: PackedVector3Array, seg: PackedFloat32Array, hang: PackedFloat32Array) -> void:
	var d: PackedVector3Array = PackedVector3Array()
	d.resize(K)
	for g: int in int(r.size() / float(K)):
		var o: int = g * K
		for k: int in range(1, K):
			d[k] = (r[o + k] - r[o + k - 1]) / maxf(seg[o + k], 1e-6)
		var wide: int = maxi(1, roundi(0.04 / maxf(seg[o + K - 1], 1e-4)))
		for k: int in range(2, K):
			var w: float = hang[o + k]
			var s: Vector3 = Vector3.ZERO
			for j: int in range(maxi(1, k - wide), mini(K - 1, k + wide) + 1):
				s += d[j]
			s = s.normalized()
			var t: Vector3 = (s * (1.0 - w) + Vector3.DOWN * w).normalized()
			var c: float = s.dot(t)
			var x: Vector3 = s.cross(t)
			r[o + k] = r[o + k - 1] + (d[k] * c + x.cross(d[k]) + x * x.dot(d[k]) / maxf(1.0 + c, 0.08)) * seg[o + k]


## The locks beside each lock, on its own side of a parting: they move together.
static func neighbours(r: PackedVector3Array, group: PackedByteArray) -> PackedInt32Array:
	var out: PackedInt32Array = PackedInt32Array()
	var count: int = int(r.size() / float(K))
	out.resize(count * KIN)
	out.fill(-1)
	for g: int in count:
		var far: PackedFloat32Array = PackedFloat32Array([9.0, 9.0, 9.0, 9.0, 9.0, 9.0])
		var a: Vector3 = r[g * K + 3]
		var b: Vector3 = r[g * K + 9]
		var c: Vector3 = r[g * K + 16]
		var one: int = group[g]
		for f: int in count:
			var near: float = a.distance_squared_to(r[f * K + 3])
			if f == g or near > 0.012 or near >= far[5]:
				continue
			var two: int = group[f]
			if (one & 3) != (two & 3) and (one & 3) != 2 and (two & 3) != 2 or (one & 12) != (two & 12) and (one & 12) != 0 and (two & 12) != 0:
				continue
			near += b.distance_squared_to(r[f * K + 9]) + c.distance_squared_to(r[f * K + 16])
			if near > 0.012 or near >= far[5]:
				continue
			var at: int = 5
			while at > 0 and far[at - 1] > near:
				far[at] = far[at - 1]
				out[g * KIN + at] = out[g * KIN + at - 1]
				at -= 1
			far[at] = near
			out[g * KIN + at] = f
	return out
