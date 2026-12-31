## Where trousers and shoes meet: a wide hem hangs over the shaft, a tight one goes into it.
## What lies beneath is drawn in, moves with the shin and is left out where nobody can see it (as Outfit.cuffs in outfit.js).
@warning_ignore_start("return_value_discarded")
class_name PeopleCuffs
extends RefCounted

const H: int = 24
const A: int = 48
const LEGS: Array[Vector3i] = [Vector3i(3, 7, 1), Vector3i(4, 8, -1)]  # knee, ankle, side

const WIDE: float = 0.079  # of the hip's height: so wide a hem falls free round the shoe, which stays in sight

var _hip: float
var _knee: Vector3
var _foot: Vector3
var _low: float
var _high: float


## Fits the shoes and the bottom of one person to each other. `list` holds what PeopleComposer._outfit has put together.
static func fit(list: Array[Dictionary], joints: PackedVector3Array) -> void:
	var shoe: Dictionary = {}
	var leg: Dictionary = {}
	for worn: Dictionary in list:
		if worn["slot"] == "shoes":
			shoe = worn
		elif worn["slot"] == "bottom":
			leg = worn
	if shoe.is_empty() or leg.is_empty():
		return
	for l: Vector3i in LEGS:
		var side: PeopleCuffs = PeopleCuffs.new()
		side._hip = joints[27].y
		side._knee = joints[l.x]
		side._foot = joints[l.y]
		side._low = side._foot.y - 0.07
		side._high = side._foot.y + 0.22
		side._rest(shoe, leg, float(l.z))
		side._meet(shoe, leg, l.x, float(l.z))


func _axis(y: float) -> Vector2:
	var t: float = maxf(0.0, (y - _foot.y) / (_knee.y - _foot.y))
	return Vector2(_foot.x + (_knee.x - _foot.x) * t, _foot.z + (_knee.z - _foot.z) * t)


## Distance from the middle of the leg, and the direction in cells.
func _polar(v: Vector3) -> Vector2:
	var d: Vector2 = Vector2(v.x, v.z) - _axis(v.y)
	return Vector2(d.length(), (atan2(d.x, d.y) / PI + 1.0) * A / 2.0)


func _cell(y: float, f: float) -> int:
	return clampi(floori((y - _low) / (_high - _low) * H), 0, H - 1) * A + floori(f) % A


## Points along the edges of all faces of one leg: height, distance and direction of each.
func _along(worn: Dictionary, sign_: float) -> PackedVector3Array:
	var p: PackedVector3Array = worn["p"]
	var garment: PeopleStore.Garment = worn["garment"]
	var index: PackedInt32Array = garment.index
	var out: PackedVector3Array = PackedVector3Array()
	for i: int in index.size():
		var a: Vector3 = p[index[i]]
		if a.x * sign_ <= 0.0:
			continue
		var b: Vector3 = p[index[i - 2 if i % 3 == 2 else i + 1]]
		if maxf(a.y, b.y) < _low or minf(a.y, b.y) > _high:
			continue
		for t: float in [0.0, 0.25, 0.5, 0.75]:
			var v: Vector3 = a.lerp(b, t)
			if v.y >= _low and v.y <= _high:
				var q: Vector2 = _polar(v)
				out.append(Vector3(v.y, q.x, q.y))
	return out


## The front of a hem rests on the shoe: over the instep it is lifted to the leather it would sink into, and what that is too much of breaks softly above it (as Outfit.rest in outfit.js).
func _rest(shoe: Dictionary, leg: Dictionary, sign_: float) -> void:
	var low: PackedFloat32Array = _filled(A, 9.0)
	var wide: PackedFloat32Array = _filled(A, 0.0)
	var up: PackedFloat32Array = _filled(A, 0.0)
	var least: float = _low
	_low = -1.0
	var hanging: PackedVector3Array = _along(leg, sign_)
	var leather: PackedVector3Array = _along(shoe, sign_)
	_low = least
	for q: Vector3 in hanging:
		if q.y < 0.2:
			for k: int in range(-1, 2):
				var a: int = (floori(q.z) + k + A) % A
				low[a] = minf(low[a], q.x)
	for q: Vector3 in hanging:
		var a: int = floori(q.z) % A
		if q.y < 0.2 and q.x < low[a] + 0.012:
			wide[a] = maxf(wide[a], q.y)
	var sum: float = 0.0
	var set_: int = 0
	for v: float in wide:
		sum += v
		set_ += 1 if v > 0.0 else 0
	if sum < 0.062 * _hip * set_:
		return  # a tight hem holds where it is, over the sock
	for q: Vector3 in leather:
		var a: int = floori(q.z) % A
		if wide[a] > 0.0 and q.y > wide[a] + 0.001:
			up[a] = maxf(up[a], q.x + 0.003 - low[a])
	for a: int in A:
		up[a] = minf(0.05, up[a]) * smoothstep(0.0, 0.60, cos(((a + 0.5) / A * 2.0 - 1.0) * PI))
	var lift: PackedFloat32Array = up.duplicate()
	for a: int in A:
		lift[a] = maxf(up[a], maxf(up[(a + 1) % A], up[(a + A - 1) % A]))
	var most: float = 0.0
	for turn: int in 14:
		var was: PackedFloat32Array = lift.duplicate()
		most = 0.0
		for a: int in A:
			lift[a] = (was[(a + A - 1) % A] + 2.0 * was[a] + was[(a + 1) % A]) / 4.0
			most = maxf(most, lift[a])
	if most < 0.001:
		return
	var d: PeopleStore.Garment = leg["garment"]
	var p: PackedVector3Array = PeoplePack.points(leg["p"]).duplicate()
	var far: PackedVector3Array = PeoplePack.points(leg["far"]).duplicate()
	for i: int in d.count:
		var v: Vector3 = p[i]
		if v.x * sign_ <= 0.0 or v.y > _high:
			continue
		var q: Vector2 = _polar(v)
		var f: float = q.y - 0.5
		var a: int = (floori(f) + A) % A
		var b: int = (a + 1) % A
		var k: float = f - floorf(f)
		if q.x > 0.2 or low[a] > 8.0 or low[b] > 8.0:
			continue
		var by: float = lerpf(lift[a], lift[b], k)
		var s: float = maxf(0.0, (v.y - lerpf(low[a], low[b], k)) / 0.15)
		if s >= 1.0 or by <= 0.0:
			continue
		var out: float = 1.0 + by * 0.5 * s * (1.0 - s) / maxf(q.x, 0.02)
		var y: float = v.y + by * (1.0 - smoothstep(0.0, 1.0, s))
		var from: Vector2 = _axis(v.y)
		var to: Vector2 = _axis(y) + (Vector2(v.x, v.z) - from) * out
		p[i] = Vector3(to.x, y, to.y)
		far[i] += p[i] - v
	leg["p"] = p
	leg["far"] = far
	leg["n"] = _normals(d, p)


func _meet(shoe: Dictionary, leg: Dictionary, knee: int, sign_: float) -> void:
	var near: PackedFloat32Array = _filled(H * A, 9.0)
	var far: PackedFloat32Array = _filled(H * A, 0.0)
	var inner: PackedFloat32Array = _filled(H * A, 9.0)
	var hem: PackedFloat32Array = _filled(A, 9.0)
	var top: PackedFloat32Array = _filled(A, -9.0)
	var hanging: PackedVector3Array = _along(leg, sign_)
	for q: Vector3 in hanging:
		if q.y > 0.2:
			continue
		var i: int = _cell(q.x, q.z)
		near[i] = minf(near[i], q.y)
		for k: int in range(-2, 3):
			var a: int = (floori(q.z) + k + A) % A
			hem[a] = minf(hem[a], q.x)
	var sum: float = 0.0
	var many: int = 0
	for q: Vector3 in hanging:
		if q.y <= 0.2 and q.x < hem[floori(q.z) % A] + 0.03:
			sum += q.y
			many += 1
	if sum > WIDE * _hip * many:
		return
	for q: Vector3 in _along(shoe, sign_):
		var i: int = _cell(q.x, q.z)
		far[i] = maxf(far[i], q.y)
		inner[i] = minf(inner[i], q.y)
		for k: int in range(-1, 2):
			var a: int = (floori(q.z) + k + A) % A
			top[a] = maxf(top[a], q.x)
	var room: Array[float] = []
	for a: int in A:
		if hem[a] < 8.0 and top[a] > hem[a] + 0.004:
			var i: int = _cell(minf(_high, hem[a] + 0.008), a)
			if near[i] < 8.0 and far[i] > 0.0:
				room.append(near[i] - far[i])
	if room.is_empty():
		return
	room.sort()
	var over: bool = room[room.size() >> 1] > -0.004
	_draw_in(shoe if over else leg, _closed(near if over else inner), hem if over else top, over, knee, sign_)


func _draw_in(worn: Dictionary, wall: PackedFloat32Array, line: PackedFloat32Array, over: bool, knee: int, sign_: float) -> void:
	var d: PeopleStore.Garment = worn["garment"]
	var p: PackedVector3Array = PeoplePack.points(worn["p"]).duplicate()
	var far: PackedVector3Array = PeoplePack.points(worn["far"]).duplicate()
	var bones: PackedInt32Array = PeoplePack.whole(worn["bones"]).duplicate()  # arrays are shared with the store
	var weights: PackedFloat32Array = worn["weights"]
	weights = weights.duplicate()
	var gone: PackedByteArray = worn["gone"]
	if gone.is_empty():
		gone.resize(d.count)
	var was: PackedVector3Array = p.duplicate()
	var far_was: PackedVector3Array = far.duplicate()
	var above: PackedFloat32Array = _filled(d.count, -1.0)
	for i: int in d.count:
		var v: Vector3 = p[i]
		if v.x * sign_ <= 0.0 or v.y > _high + 0.02 or v.y < _low:
			continue
		var q: Vector2 = _polar(v)
		var f: float = q.y - 0.5
		var a: int = (floori(f) + A) % A
		var b: int = (a + 1) % A
		var k: float = f - floorf(f)
		if absf(line[a]) > 8.0 or absf(line[b]) > 8.0:
			continue
		var l: float = lerpf(line[a], line[b], k)
		var deep: float = v.y - l if over else l - v.y
		above[i] = deep
		if deep > (0.05 if over else 0.022):  # a hem lifts from the shoe with every step: what is taken out so near it would be a hole
			gone[i] = 1
		var e: float = smoothstep(-0.012, 0.001, deep)
		if e <= 0.0:
			continue
		# of a shoe only the shaft above the ankle goes with the shin and is drawn in: below it leather bends with the foot; from afar, where cloth does not move, all of it is drawn in
		var shaft: float = e * smoothstep(-0.005, 0.03, v.y - _foot.y) if over else e
		var h: float = clampf(((maxf(v.y, l + 0.004) if over else minf(v.y, l - 0.004)) - _low) / (_high - _low) * H - 0.5, 0.0, H - 1.001)
		var h0: int = floori(h)
		var most: float = maxf(0.012, lerpf(lerpf(wall[h0 * A + a], wall[h0 * A + b], k), lerpf(wall[(h0 + 1) * A + a], wall[(h0 + 1) * A + b], k), h - h0) - (0.005 if over else 0.002))
		if q.x > most:
			var middle: Vector2 = _axis(v.y)
			var s: float = (most / q.x - 1.0) * e
			var out: Vector3 = Vector3(v.x - middle.x, 0.0, v.z - middle.y)
			far[i] += out * s
			p[i] = v + out * (s * shaft / e)
		if over:
			_follow(bones, weights, i * 4, knee, shaft)
	if over and not d.lies.is_empty():  # a lace goes with the leather it lies on, and ends with it
		for i: int in d.count:
			var j: int = d.lies[i]
			if j == i or was[i].x * sign_ <= 0.0:
				continue
			far[i] = far_was[i] + far[j] - far_was[j]
			p[i] = was[i] + p[j] - was[j]
			gone[i] = 1 if above[j] > 0.05 else 0
			for e: int in 4:
				bones[i * 4 + e] = bones[j * 4 + e]
				weights[i * 4 + e] = weights[j * 4 + e]
	worn["p"] = p
	worn["far"] = far
	worn["bones"] = bones
	worn["weights"] = weights
	worn["gone"] = gone
	worn["n"] = _normals(d, p)


## The point goes with the shin by the share e, with its own bones by the rest.
static func _follow(bones: PackedInt32Array, weights: PackedFloat32Array, at: int, knee: int, e: float) -> void:
	var sum: Dictionary[int, float] = {knee: e}
	for i: int in 4:
		sum[bones[at + i]] = sum.get(bones[at + i], 0.0) + weights[at + i] * (1.0 - e)
	var total: float = 0.0
	for i: int in 4:
		var most: int = -1
		for b: int in sum:
			if most < 0 or sum[b] > sum[most]:
				most = b
		bones[at + i] = most if most >= 0 and sum[most] > 0.0 else 0
		weights[at + i] = sum[most] if most >= 0 else 0.0
		total += weights[at + i]
		if most >= 0:
			sum.erase(most)
	for i: int in 4:
		weights[at + i] /= total


static func _normals(d: PeopleStore.Garment, p: PackedVector3Array) -> PackedVector3Array:
	var n: PackedVector3Array = PackedVector3Array()
	n.resize(d.count)
	for i: int in range(0, d.index.size(), 3):
		var a: int = d.index[i]
		var b: int = d.index[i + 1]
		var c: int = d.index[i + 2]
		var f: Vector3 = (p[b] - p[a]).cross(p[c] - p[a])
		n[d.same[a]] += f
		n[d.same[b]] += f
		n[d.same[c]] += f
	for i: int in d.count:
		if d.same[i] == i:
			n[i] = n[i].normalized()
	for i: int in d.count:
		n[i] = n[d.same[i]]
	return n


## Fills the cells nothing was seen in from their neighbours.
static func _closed(r: PackedFloat32Array) -> PackedFloat32Array:
	for i: int in r.size():
		if r[i] > 8.0:
			r[i] = 0.0
	for turn: int in 24:
		var left: int = 0
		var q: PackedFloat32Array = r.duplicate()
		for h: int in H:
			for a: int in A:
				if q[h * A + a] > 0.0:
					continue
				var s: float = 0.0
				var k: int = 0
				for at: Vector2i in [Vector2i(h - 1, a), Vector2i(h + 1, a), Vector2i(h, (a + 1) % A), Vector2i(h, (a + A - 1) % A)]:
					if at.x >= 0 and at.x < H and q[at.x * A + at.y] > 0.0:
						s += q[at.x * A + at.y]
						k += 1
				if k > 0:
					r[h * A + a] = s / k
				else:
					left += 1
		if left == 0:
			break
	return r


static func _filled(size: int, value: float) -> PackedFloat32Array:
	var out: PackedFloat32Array = PackedFloat32Array()
	out.resize(size)
	out.fill(value)
	return out
