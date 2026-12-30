@warning_ignore_start("integer_division", "return_value_discarded")
class_name PeopleDrape
extends RefCounted
## One garment with weight on the graphics card: what the composer worked out for it, its buffers, and what changes every frame. The same as studio/src/drape.js.

const SETTLE: int = 45  # runs at once for whoever appears
const WIDE: int = 128  # corners in a row of the pictures the mesh reads
const POINT: int = 44  # numbers a point takes
const LIMBS: PackedInt32Array = [43, 3, 3, 7, 44, 4, 4, 8, 51, 18, 18, 9, 52, 19, 19, 10]
const OWN: Dictionary[int, int] = {43: 0, 3: 1, 7: 1, 44: 2, 4: 3, 8: 3, 51: 4, 18: 5, 9: 5, 52: 6, 19: 7, 10: 7}
const PELVIS: int = 27
const FINGERS: PackedInt32Array = [12, 14, 16, 20, 22, 24, 34, 36, 38, 28, 30, 32, 45, 47, 49]  # three joints each, of the left hand; the right one's follow each
const HANDS: int = 42  # places on both: the wrist, then three joints and the tip of every finger


## Worked out once for a shape, on a worker thread.
class Data:
	var points: PackedByteArray
	var which: PackedByteArray
	var count: int
	var corners: int
	var skirt: bool
	var top: bool
	var lap: float
	var over: PackedFloat32Array  # how far trousers beneath stand off the middle of each thigh in front, at five places along it; empty: none
	var fall: Vector4
	var knee: float = 0.0
	var lies: bool = false  # a top: on a lap its front lies on the thighs
	var high: float = 0.0  # how high the lap is above the thighs' lines, with what is worn there
	var firm: bool = false  # a jacket: its skirt lies further out on a lap before it falls beside the thigh


var place: Texture2DRD = Texture2DRD.new()
var outward: Texture2DRD = Texture2DRD.new()

var _library: PeopleLibrary
var _data: Data
var _constants: PackedFloat32Array = PackedFloat32Array()
var _tips: PackedFloat32Array
var _hip: Transform3D
var _hip_before: Transform3D
var _world: Transform3D
var _world_before: Transform3D
var _first: bool = true
var _alive: bool = true
var _due: bool = false
# only touched on the render thread
var _set: RID
var _person: RID
var _own: Array[RID] = []


## How thick the limbs are at five places along each: two rows of numbers for eight limbs; then the places on the hands (see `_hands`).
static func girth(store: PeopleStore, p: PackedVector3Array, joints: PackedVector3Array) -> PackedFloat32Array:
	var out: PackedFloat32Array = PackedFloat32Array()
	for g: int in 8:
		var a: Vector3 = joints[LIMBS[g * 2]]
		var d: Vector3 = joints[LIMBS[g * 2 + 1]] - a
		var bins: Array[PackedFloat32Array] = [PackedFloat32Array(), PackedFloat32Array(), PackedFloat32Array(), PackedFloat32Array(), PackedFloat32Array()]
		for i: int in store.body_points:
			var w: int = 0
			for e: int in range(i * 4, i * 4 + 4):
				if OWN.get(store.bones[e], -1) == g or store.bones[e] == LIMBS[g * 2]:
					w += store.shares[e]
			if w < 32768:
				continue
			var q: Vector3 = p[i] - a
			var t: float = q.dot(d) / d.length_squared()
			if t >= -0.05 and t <= 1.05:
				bins[clampi(roundi(t * 4.0), 0, 4)].append(q.distance_to(d * t))
		var row: PackedFloat32Array = PackedFloat32Array()
		for i: int in 5:
			var v: PackedFloat32Array = bins[i]
			v.sort()
			var knee: bool = g < 4 and (i < 2 if g % 2 == 1 else i > 2)
			row.append(v[int((v.size() - 1) * (0.99 if knee else 0.85))] if not v.is_empty() else (row[i - 1] if i > 0 else 0.04))
		if g < 4 and g % 2 == 0:
			row[0] = minf(row[0], row[1] * 1.02)
		out.append_array(row)
	out.append_array(_hands(store, p, joints))
	return out


static func _thick(v: PackedFloat32Array) -> float:
	v.sort()
	return 0.009 if v.is_empty() else v[int((v.size() - 1) * 0.7)]


# How far from a line and how far along it.
static func _off(q: Vector3, a: Vector3, b: Vector3) -> Vector2:
	var t: float = maxf(0.0, (q - a).dot(b - a) / (b - a).length_squared())
	return Vector2((q - a).distance_to((b - a) * minf(1.0, t)), t)


# The hands on the standing person, with how thick they are there: they press cloth down on a lap. The same as hands in drape.js.
static func _hands(store: PeopleStore, p: PackedVector3Array, joints: PackedVector3Array) -> PackedFloat32Array:
	var of: Dictionary[int, PackedVector3Array] = {}
	for i: int in store.body_points:
		for e: int in range(i * 4, i * 4 + 4):
			var b: int = store.bones[e]
			if store.shares[e] > 32767 and (b == 9 or b == 10 or (b > 11 and b < 51 and FINGERS.has(b) or FINGERS.has(b - 1))):
				if not of.has(b):
					of[b] = PackedVector3Array()
				of[b].append(p[i])
	var out: PackedFloat32Array = PackedFloat32Array()
	for h: int in 2:
		var wrist: Vector3 = joints[9 + h]
		var v: PackedFloat32Array = PackedFloat32Array()
		for q: Vector3 in of.get(9 + h, PackedVector3Array()):
			var least: float = 9.0
			for f: int in 4:
				least = minf(least, _off(q, wrist, joints[FINGERS[f * 3] + h]).x)
			v.append(least)
		out.append_array([wrist.x, wrist.y, wrist.z, _thick(v)])
		for f: int in 5:
			var at: PackedVector3Array = PackedVector3Array()
			for k: int in 3:
				at.append(joints[FINGERS[f * 3 + k] + h])
			at.append(at[2] * 2.0 - at[1])
			var wide: PackedFloat32Array = PackedFloat32Array()
			var long: float = 0.3
			for k: int in 3:
				v = PackedFloat32Array()
				for q: Vector3 in of.get(FINGERS[f * 3 + k] + h, PackedVector3Array()):
					var d: Vector2 = _off(q, at[k], at[k + 1])
					v.append(d.x)
					if k == 2:
						long = maxf(long, d.y)
				wide.append(_thick(v))
			at[3] = at[2] + (at[3] - at[2]) * (long - wide[2] / at[2].distance_to(at[3]))
			for k: int in 4:
				out.append_array([at[k].x, at[k].y, at[k].z, wide[mini(k, 2)]])
	return out


# Garments are cut for arms held out. Under a lowered arm the spare cloth would stand off behind it and fold through itself: there it lies as smooth as if it were drawn tight.
## How far each point goes for that, on the standing person. The same as pits in drape.js.
static func _pits(joints: PackedVector3Array, p: PackedVector3Array, normals: PackedVector3Array, near: Array[PackedInt32Array], q: PackedInt32Array, w: PackedFloat32Array) -> PackedVector3Array:
	var out: PackedVector3Array = PackedVector3Array()
	out.resize(p.size())
	var size: float = joints[43].y / 0.84
	for g: int in 2:
		var u: Vector3 = joints[51 + g]
		var a: Vector3 = (joints[18 + g] - u).normalized()
		var side: float = signf(u.x)
		var mid: Vector3 = u + a * 0.05 + Vector3(-side * 0.02, -0.075 * size, 0.0)
		var turn: Basis = Basis(Quaternion(a, Vector3(side * 0.17, -0.93, 0.325).normalized()))
		var arm: PackedFloat32Array = PackedFloat32Array()
		arm.resize(p.size())
		var zone: PackedInt32Array = PackedInt32Array()
		var much: PackedFloat32Array = PackedFloat32Array()
		var sleeve: int = 0
		var end: float = 0.0
		for i: int in p.size():
			for e: int in range(i * 4, i * 4 + 4):
				var b: int = q[e]
				if b == 51 + g or b == 18 + g or b == 9 + g or FINGERS.has(b - g):
					arm[i] += w[e]
			if arm[i] > 0.9:
				sleeve += 1
				end = maxf(end, (p[i] - u).dot(a))
		for i: int in p.size():
			var d: Vector3 = p[i] - mid
			d.z *= 0.8
			var z: float = smoothstep(0.0, 1.0, 1.7 - 1.7 * d.length() / (0.21 * size)) * smoothstep(0.0, 0.05, u.y - 0.01 - p[i].y) * smoothstep(0.0, 0.04 * size, u.z + 0.055 * size - p[i].z)
			z *= 1.0 - (1.0 - smoothstep(0.0, 0.05, end - 0.035 - (p[i] - u).dot(a))) * smoothstep(0.1, 0.5, arm[i])  # the hem of a short sleeve stays
			if z > 0.001 and not near[i].is_empty() and p[i].x * side > 0.0:
				zone.append(i)
				much.append(z * 0.95)
		if sleeve < 20:
			continue
		var there: PackedVector3Array = p.duplicate()
		var rest: PackedVector3Array = p.duplicate()
		for i: int in p.size():
			if arm[i] > 0.0:
				there[i] = p[i].lerp(turn * (p[i] - u) + u, arm[i])
		var from: PackedVector3Array = there.duplicate()
		var pull: Array[PackedFloat32Array] = []
		for i: int in zone:
			var row: PackedFloat32Array = PackedFloat32Array()
			var sum: float = 0.0
			for k: int in near[i]:
				row.append(1.0 / maxf(0.002, p[k].distance_to(p[i])))
				sum += row[-1]
			for k: int in row.size():
				row[k] /= sum
			pull.append(row)
		var there_: PackedVector3Array = PackedVector3Array()
		var rest_: PackedVector3Array = PackedVector3Array()
		there_.resize(zone.size())
		rest_.resize(zone.size())
		for turn_: int in 50:
			for z: int in zone.size():
				var i: int = zone[z]
				var row: PackedFloat32Array = pull[z]
				var s: Vector3 = Vector3.ZERO
				var t: Vector3 = Vector3.ZERO
				var k: int = 0
				for n: int in near[i]:
					s += there[n] * row[k]
					t += rest[n] * row[k]
					k += 1
				there_[z] = there[i].lerp(s, much[z])
				rest_[z] = rest[i].lerp(t, much[z])
			for z: int in zone.size():
				there[zone[z]] = there_[z]
				rest[zone[z]] = rest_[z]
		for z: int in zone.size():
			var i: int = zone[z]
			var m: Basis = Basis(Vector3.RIGHT.lerp(turn.x, arm[i]), Vector3.UP.lerp(turn.y, arm[i]), Vector3.BACK.lerp(turn.z, arm[i]))
			var s: Vector3 = m.inverse() * (there[i] - from[i]) + (p[i] - rest[i]) * 0.1
			var straight: Vector3 = normals[i] * s.dot(normals[i])
			out[i] = straight.lerp(s, smoothstep(0.60, 0.90, much[z] / 0.95))  # farther off only in and out: its print stays in place
	return out


# The hem of a top hangs between both thighs and not on the one beneath it: walking would tear a step into it. The same as in drape.js.
## Returns how much of it was the left one's, 1 to 255; 0 where there was nothing to share.
static func _between(q: PackedInt32Array, w: PackedFloat32Array) -> int:
	const LEFT: int = 43
	const RIGHT: int = 44
	var at: PackedInt32Array = PackedInt32Array([-1, -1])
	var sum: float = 0.0
	for k: int in 4:
		if w[k] > 0.0 and (q[k] == LEFT or q[k] == RIGHT):
			at[0 if q[k] == LEFT else 1] = k
			sum += w[k]
	if sum == 0.0:
		return 0
	var left: float = 0.0 if at[0] < 0 else 1.0 if at[1] < 0 else w[at[0]] / sum
	if at[0] < 0 or at[1] < 0:
		var low: int = -1
		for k: int in 4:
			if k != at[0] and k != at[1] and (low < 0 or w[k] < w[low]):
				low = k
		if w[low] > 0.15:  # no room for it
			return 0
		sum += w[low]
		var missing: int = 0 if at[0] < 0 else 1
		q[low] = LEFT if missing == 0 else RIGHT
		at[missing] = low
	w[at[0]] = sum / 2.0
	w[at[1]] = sum / 2.0
	return 1 + roundi(left * 254.0)


const CELL: float = 0.05


## How far trousers stand off the skin, by place; for the top that hangs over them.
static func beneath(w: Dictionary, skin_p: PackedVector3Array, skin_n: PackedVector3Array, high: float) -> Dictionary[Vector3i, PackedVector4Array]:
	var o: Dictionary[Vector3i, PackedVector4Array] = {}
	var g: PeopleStore.Garment = w["garment"]
	var at: PackedVector3Array = w["p"]
	var on: Array = w["under"]
	var on_skin: PackedInt32Array = on[0]
	var on_share: PackedFloat32Array = on[1]
	var done: Dictionary[int, bool] = {}
	for c: int in g.index:
		var v: int = g.same[c]
		if done.has(v) or at[v].y > high:
			continue
		done[v] = true
		var s: float = 0.0
		for k: int in 4:
			var b: int = on_skin[v * 4 + k]
			s += on_share[v * 4 + k] * (at[v] - skin_p[b]).dot(skin_n[b])
		var key: Vector3i = Vector3i((at[v] / CELL).floor())
		var list: PackedVector4Array = o.get(key, PackedVector4Array())
		list.append(Vector4(at[v].x, at[v].y, at[v].z, s))
		o[key] = list
	return o


## How far trousers stand off the middle of each thigh in front, at five places along it: a top hangs outside of them, not only of the bare thigh. The same as thick in drape.js.
static func _off_thighs(under: Dictionary[Vector3i, PackedVector4Array], joints: PackedVector3Array) -> PackedFloat32Array:
	var o: PackedFloat32Array = PackedFloat32Array()
	var bins: Array[PackedFloat32Array] = []
	o.resize(20)
	o.fill(-9.0)
	bins.resize(20)
	for key: Vector3i in under:
		for q: Vector4 in under[key]:
			var g: int = 0 if (q.x > 0.0) == (joints[43].x > 0.0) else 1
			var way: Vector3 = joints[3 + g] - joints[43 + g]
			var w: Vector3 = Vector3(q.x, q.y, q.z) - joints[43 + g]
			var t: float = w.dot(way) / way.length_squared()
			if t < -0.125 or t > 0.7:
				continue
			w -= way * t
			if w.z > 0.5 * w.length():
				bins[g * 10 + maxi(0, floori(t * 4.0 + 0.5))].append(w.length())
	for i: int in 20:
		if not bins[i].is_empty():
			bins[i].sort()
			o[i] = bins[i][int((bins[i].size() - 1) * 0.99)] + 0.005
	return o


static func _worn_beneath(under: Dictionary[Vector3i, PackedVector4Array], p: Vector3) -> float:
	var sum: float = 0.0
	var all: float = 0.0
	var key: Vector3i = Vector3i((p / CELL).floor())
	for x: int in range(-1, 2):
		for y: int in range(-1, 2):
			for z: int in range(-1, 2):
				for q: Vector4 in under.get(key + Vector3i(x, y, z), PackedVector4Array()):
					var d: float = p.distance_squared_to(Vector3(q.x, q.y, q.z))
					if d < 0.0025:
						var w: float = exp(-d / 0.0002)
						sum += w * q.w
						all += w
	return sum / all if all > 1e-6 else -9.0


## `use`: which points of the garment the mesh's corners are; `hem`: the lowest place of the top worn over it, or 9.
static func work_out(store: PeopleStore, joints: PackedVector3Array, skin_p: PackedVector3Array, skin_n: PackedVector3Array, slot: String, name: String, w: Dictionary, use: PackedInt32Array, index: PackedInt32Array, at: PackedVector3Array, out: PackedVector3Array, hem: float, under: Dictionary[Vector3i, PackedVector4Array] = {}, leg: float = 0.1, padded: bool = false) -> Data:
	var g: PeopleStore.Garment = w["garment"]
	var bones: PackedInt32Array = w["bones"]
	var weights: PackedFloat32Array = w["weights"]
	var on: Array = w["under"]
	var on_skin: PackedInt32Array = on[0]
	var on_share: PackedFloat32Array = on[1]
	var o: Data = Data.new()
	var of_same: Dictionary[int, int] = {}
	var which: PackedInt32Array = PackedInt32Array()
	var points: PackedInt32Array = PackedInt32Array()  # the corner that stands for each point
	for i: int in use.size():
		var s: int = g.same[use[i]]
		if not of_same.has(s):
			of_same[s] = points.size()
			points.append(i)
		which.append(of_same[s])
	var n: int = points.size()
	o.count = n
	o.corners = use.size()
	o.which = which.to_byte_array()
	o.top = slot == "top"
	o.skirt = name.begins_with("skirt") or name.begins_with("dress") or name == "coat"
	o.lap = 0.022 if name == "coat" else 0.012 if o.top else 0.010
	var up: float = joints[43].y
	var size: float = up / 0.84
	if o.top and not under.is_empty():
		o.over = _off_thighs(under, joints)
	o.knee = joints[3].y
	o.fall = Vector4(up + 0.015 * size, up - 0.10 * size, joints[PELVIS].z, up)
	var near: Array[PackedInt32Array] = []
	var faces: Array[PackedInt32Array] = []
	near.resize(n)
	faces.resize(n)
	for i: int in range(0, index.size(), 3):
		var t: PackedInt32Array = PackedInt32Array([which[index[i]], which[index[i + 1]], which[index[i + 2]]])
		if (at[index[i + 1]] - at[index[i]]).cross(at[index[i + 2]] - at[index[i]]).dot(out[index[i]]) < 0.0:
			t = PackedInt32Array([t[0], t[2], t[1]])
		if t[0] == t[1] or t[1] == t[2] or t[2] == t[0]:
			continue
		for e: int in 3:
			var a: int = t[e]
			var b: int = t[(e + 1) % 3]
			var c: int = t[(e + 2) % 3]
			faces[a].append(b | c << 16)
			if not near[a].has(b):
				near[a].append(b)
			if not near[a].has(c):
				near[a].append(c)
	var free: PackedFloat32Array = PackedFloat32Array()
	var gap: PackedFloat32Array = PackedFloat32Array()
	var limb: PackedInt32Array = PackedInt32Array()
	free.resize(n)
	gap.resize(n)
	limb.resize(n)
	for i: int in n:
		var v: int = use[points[i]]
		var p: Vector3 = at[points[i]]
		var s: float = 0.0
		for k: int in 4:
			var b: int = on_skin[v * 4 + k]
			s += on_share[v * 4 + k] * (p - skin_p[b]).dot(skin_n[b])
		gap[i] = s
		free[i] = smoothstep(0.006, 0.040, absf(s))
		var most: int = v * 4
		for k: int in range(v * 4 + 1, v * 4 + 4):
			if weights[k] > weights[most]:
				most = k
		limb[i] = OWN.get(bones[most], -1)
	for turn: int in 4:
		var f: PackedFloat32Array = free.duplicate()
		for i: int in n:
			if near[i].is_empty():
				continue
			var s: float = 0.0
			for k: int in near[i]:
				s += f[k]
			free[i] = f[i] * 0.5 + s / near[i].size() * 0.5
	var neck: float = joints[42].y
	var jacket: bool = name.begins_with("blazer") or name == "coat" or name.begins_with("denim")
	o.firm = jacket
	o.lies = o.top and name != "coat"
	o.high = leg * (1.0 if padded else 0.78) + (0.017 if padded else 0.010)
	var even: PackedFloat32Array = gap.duplicate()  # its small folds and the inner side of its hem stay what they are on a lap
	for turn: int in (6 if o.lies else 0):
		var f: PackedFloat32Array = even.duplicate()
		for i: int in n:
			if near[i].is_empty():
				continue
			var s: float = 0.0
			for k: int in near[i]:
				s += f[k]
			even[i] = f[i] * 0.4 + s / near[i].size() * 0.6
	var tight: bool = name == "leggings" or name == "jeans_slim"
	var pit: PackedVector3Array = PackedVector3Array()
	if slot != "bottom" and not jacket:  # canvas holds a jacket in form
		var rest: PackedVector3Array = PackedVector3Array()
		var normals: PackedVector3Array = PackedVector3Array()
		var q: PackedInt32Array = PackedInt32Array()
		var held: PackedFloat32Array = PackedFloat32Array()
		for i: int in n:
			rest.append(at[points[i]])
			normals.append(out[points[i]])
			for e: int in range(use[points[i]] * 4, use[points[i]] * 4 + 4):
				q.append(bones[e])
				held.append(weights[e])
		pit = _pits(joints, rest, normals, near, q, held)
	var raw: PackedByteArray = PackedByteArray()
	raw.resize(n * POINT * 4)
	for i: int in n:
		var v: int = use[points[i]]
		var p: Vector3 = at[points[i]]
		var f: float = free[i]
		var below: float = 1.0
		if slot == "bottom":
			f *= smoothstep(0.0, 0.16, up + 0.02 - p.y) * (1.0 if name.begins_with("skirt") or p.y < up - 0.10 else 0.3)
			if not name.begins_with("skirt"):  # a hem that rests on a shoe keeps its breaks
				f *= 0.25 + 0.75 * smoothstep(0.07, 0.23, p.y)
			if hem < 8.0:
				f *= smoothstep(0.0, 0.06, hem - 0.025 - p.y)  # and a little below that hem as well, which rises as who wears it moves
				below = smoothstep(0.0, 0.10, hem + 0.02 - p.y)
		else:
			f *= smoothstep(0.0, 0.10, neck + 0.01 - p.y)
		if jacket:
			f *= 0.4 if limb[i] >= 4 else smoothstep(0.0, 0.14, up + 0.02 - p.y)
		if tight:
			f *= 0.3
		var low: float = smoothstep(-0.06, 0.02, up - p.y) if o.top and limb[i] < 4 else 0.0
		f = maxf(f, (0.12 if jacket else 0.2) * (0.3 + 0.7 * smoothstep(0.005, 0.025, gap[i])) * low)
		var skin: Vector3 = Vector3.ZERO
		var way: Vector3 = Vector3.ZERO
		var of_bone: Dictionary[int, float] = {}
		for k: int in 4:
			var b: int = on_skin[v * 4 + k]
			var share: float = on_share[v * 4 + k]
			if share <= 0.0:
				continue
			skin += skin_p[b] * share
			way += skin_n[b] * share
			var from: int = b if b < store.count else store.hair_point[(b - store.count) * 4]
			for e: int in range(from * 4, from * 4 + 4):
				if store.shares[e] > 0:
					of_bone[store.bones[e]] = of_bone.get(store.bones[e], 0.0) + share * store.shares[e] / 65535.0
		way = way.normalized()
		var room: float = (p - skin).dot(way)
		var least: float = -9.0
		if room > 0.0:
			least = minf(room, maxf(0.003, room * 0.72) if o.top and p.y < up + 0.16 and limb[i] < 4 else maxf(0.0025, room * 0.28))
			if not under.is_empty() and limb[i] < 4 and p.y < up + 0.14:
				least = maxf(least, minf(room, _worn_beneath(under, p) + 0.004))  # and outside of what is worn beneath it: a thigh that swings forward would bring the trousers through it
		elif low > 0.5:
			least = room
		var a: int = i * POINT * 4
		var told: PackedFloat32Array = PackedFloat32Array([p.x, p.y, p.z, f, skin.x, skin.y, skin.z, least, way.x, way.y, way.z, below])
		for k: int in 12:
			raw.encode_float(a + k * 4, told[k])
		var kept: Array[int] = of_bone.keys()
		kept.sort_custom(func(x: int, y: int) -> bool: return of_bone[x] > of_bone[y])
		var sum: float = 0.0
		for k: int in mini(4, kept.size()):
			sum += of_bone[kept[k]]
		var q: PackedInt32Array = bones.slice(v * 4, v * 4 + 4)
		var held: PackedFloat32Array = weights.slice(v * 4, v * 4 + 4)
		var left: int = _between(q, held) if o.top else 0
		if o.lies:
			left = 0
		for k: int in 4:
			raw[a + 48 + k] = q[k]
			raw.encode_u16(a + 52 + k * 2, roundi(clampf(held[k], 0.0, 1.0) * 65535.0))
			raw[a + 60 + k] = kept[k] if k < kept.size() else 0
			raw.encode_u16(a + 64 + k * 2, roundi(of_bone[kept[k]] / sum * 65535.0) if k < kept.size() else 0)
		var gripped: float = 0.0  # what lies on the thighs of who sits: the front, below the hips; canvas holds a jacket in form
		if not o.lies and (o.top or name.begins_with("skirt") or name.begins_with("dress")) and not jacket:
			gripped = smoothstep(0.0, 1.0, (up + 0.03 - p.y) / (0.10 if o.top else 0.18)) * smoothstep(0.0, 1.0, (p.z - joints[PELVIS].z + 0.07) / 0.17)
		raw.encode_u32(a + 72, (limb[i] + 1) | roundi(gripped * 255.0) << 8)
		raw.encode_u32(a + 76, mini(8, near[i].size()) | left << 8)
		raw.encode_half(a + 78, clampf(gap[i] - even[i], -0.006, 0.010) if o.lies else 0.0)
		for k: int in 8:
			var from: Vector3 = joints[LIMBS[k * 2]]
			var d: Vector3 = joints[LIMBS[k * 2 + 1]] - from
			raw.encode_half(a + 80 + k * 2, (p - from).distance_to(d * clampf((p - from).dot(d) / d.length_squared(), 0.0, 1.0)) + (0.010 if k < 4 and not o.over.is_empty() else 0.0))  # a thigh that comes forward takes its trousers along
			if k < near[i].size():
				raw.encode_u16(a + 96 + k * 4, near[i][k])
				raw.encode_half(a + 98 + k * 4, p.distance_to(at[points[near[i][k]]]))
			raw.encode_u32(a + 128 + k * 4, faces[i][k] if k < faces[i].size() else 0xffffffff)
		for k: int in 3:
			raw.encode_float(a + 160 + k * 4, pit[i][k] if not pit.is_empty() else 0.0)
	o.points = raw
	return o


func _init(library: PeopleLibrary, data: Data, girth_: PackedFloat32Array, leg_radii: PackedFloat32Array) -> void:
	_library = library
	_data = data
	_constants.resize((159 + 16 + 10 + 6 + 3 + 4 + 3 + HANDS) * 4)
	_tips = girth_.slice(40)
	for i: int in 40:
		_constants[(159 + 16) * 4 + i] = maxf(girth_[i], data.over[i] - data.lap) if i < data.over.size() else girth_[i]
	for i: int in 9:
		_constants[(159 + 16 + 10 + 6) * 4 + i] = leg_radii[i]
	_vector(198, Vector3(data.fall.x, data.fall.y, data.fall.z), data.fall.w)
	RenderingServer.call_on_render_thread(_create)
	library.drapes.append(self)


func _vector(at: int, v: Vector3, w: float) -> void:
	_constants[at * 4] = v.x
	_constants[at * 4 + 1] = v.y
	_constants[at * 4 + 2] = v.z
	_constants[at * 4 + 3] = w


func corners() -> int:
	return _data.corners


func restart() -> void:
	_first = true


## `poses`: every bone's place now; `joints`: where they are on the standing person.
func follow(poses: Array[Transform3D], joints: PackedVector3Array, world: Transform3D) -> void:
	for b: int in 53:
		var t: Transform3D = poses[b].translated_local(-joints[b])
		var m: Basis = t.basis
		_vector(b * 3, Vector3(m.x.x, m.y.x, m.z.x), t.origin.x)
		_vector(b * 3 + 1, Vector3(m.x.y, m.y.y, m.z.y), t.origin.y)
		_vector(b * 3 + 2, Vector3(m.x.z, m.y.z, m.z.z), t.origin.z)
	for i: int in 16:
		_vector(159 + i, poses[LIMBS[i]].origin, 0.0)
	for i: int in 6:
		_vector(185 + i, poses[PeopleComposer.LEGS[i]].origin, 0.0)
	for i: int in HANDS:
		var k: int = i % 21 - 1
		var b: int = (9 if k < 0 else FINGERS[k / 4 * 3 + mini(k % 4, 2)]) + i / 21
		_vector(201 + i, poses[b] * (Vector3(_tips[i * 4], _tips[i * 4 + 1], _tips[i * 4 + 2]) - joints[b]), _tips[i * 4 + 3])
	_hip = poses[PELVIS].translated_local(-joints[PELVIS])
	_world = world
	_due = true


## Main thread, once a frame for those that moved.
func order(steps: int, wind: Vector3, seconds: float) -> Dictionary:
	if not _due:
		return {}
	_due = false
	if _hip_before.origin.distance_squared_to(_hip.origin) > 0.0225 or _hip_before.basis.y.dot(_hip.basis.y) < 0.8 or _world_before.origin.distance_squared_to(_world.origin) > 1.0:
		_first = true
	if _first:
		_hip_before = _hip
		_world_before = _world
	var before: Transform3D = _hip_before.interpolate_with(_hip, 1.0 - 1.0 / steps)
	# a quarter of the person's own way through the world is left for the cloth to feel
	var way: Vector3 = _world.basis.inverse() * (_world_before.origin - _world.origin) * (0.25 / steps)
	var hop: Transform3D = Transform3D(Basis.IDENTITY, way.limit_length(0.02)) * _hip * before.affine_inverse()
	for i: int in 4:
		_vector(194 + i, hop.basis[i] if i < 3 else hop.origin, 0.0 if i < 3 else 1.0)
	var local: Vector3 = _world.basis.inverse() * wind
	_vector(199, Vector3(1.0 if _data.skirt else 0.0 if _data.over.is_empty() else -1.0, (2.4 if _data.firm else 2.0) if _data.lies else 1.0 if _data.top else 0.0, _data.lap), local.length())
	_vector(200, local.normalized(), seconds)
	_hip_before = _hip
	_world_before = _world
	var o: Dictionary = {"drape": self, "constants": _constants.to_byte_array(), "first": _first, "steps": steps + (SETTLE if _first else 0)}
	o["calm"] = not _data.over.is_empty() or _data.skirt and not _data.top or _data.lies and _constants[(43 * 3 + 1) * 4 + 1] + _constants[(44 * 3 + 1) * 4 + 1] < 1.7
	_first = false
	return o


func _create() -> void:
	var rd: RenderingDevice = RenderingServer.get_rendering_device()
	var state: PackedByteArray = PackedByteArray()
	state.resize(_data.count * 16 * 5)
	_own = [rd.storage_buffer_create(_data.points.size(), _data.points), rd.storage_buffer_create(state.size(), state), rd.storage_buffer_create(_data.which.size(), _data.which)]
	_person = rd.uniform_buffer_create(_constants.size() * 4)
	var uniforms: Array[RDUniform] = []
	for i: int in 3:
		uniforms.append(PeopleHairSim._uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, i, _own[i]))
	uniforms.append(PeopleHairSim._uniform(RenderingDevice.UNIFORM_TYPE_UNIFORM_BUFFER, 3, _person))
	for k: int in 2:
		var format: RDTextureFormat = RDTextureFormat.new()
		format.width = WIDE
		format.height = (_data.corners + WIDE - 1) / WIDE
		format.format = RenderingDevice.DATA_FORMAT_R32G32B32A32_SFLOAT if k == 0 else RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT
		format.usage_bits = RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_STORAGE_BIT
		var picture: RID = rd.texture_create(format, RDTextureView.new())
		_own.append(picture)
		uniforms.append(PeopleHairSim._uniform(RenderingDevice.UNIFORM_TYPE_IMAGE, 4 + k, picture))
		(place if k == 0 else outward).texture_rd_rid = picture
	_set = rd.uniform_set_create(uniforms, _library.drape_shader(rd), 0)


## Render thread: all garments in one list.
static func run(orders: Array[Dictionary], shared: Array[RID]) -> void:
	var rd: RenderingDevice = RenderingServer.get_rendering_device()
	var some: Array[Dictionary] = []
	var most: int = 0
	var jackets: bool = false
	var over: bool = false
	for o: Dictionary in orders:
		var d: PeopleDrape = o["drape"]
		if not d._alive or not d._set.is_valid():
			continue
		var constants: PackedByteArray = o["constants"]
		rd.buffer_update(d._person, 0, constants.size(), constants)
		some.append(o)
		most = maxi(most, PeoplePack.count_of(o["steps"]))
		var stiff: bool = o["calm"]
		jackets = jackets or stiff
		over = over or not d._data.over.is_empty()
	if some.is_empty():
		return
	rd.capture_timestamp("PeopleDrape")
	var list: int = rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(list, shared[0])
	# what is done in a step: how, from which stretch, to which
	var work: Array[Vector3i] = [Vector3i(0, 0, 0), Vector3i(1, 2, 3), Vector3i(1, 3, 2), Vector3i(1, 2, 3), Vector3i(1, 3, 2), Vector3i(2, 2, 3), Vector3i(2, 3, 2), Vector3i(2, 2, 3), Vector3i(3, 3, 0)]
	var calm: Array[Vector3i] = [Vector3i(2, 3, 2), Vector3i(2, 2, 3)]  # a top over trousers, or on a lap, is made smooth some more
	var after: Array[Vector3i] = [Vector3i(2, 0, 2), Vector3i(2, 2, 3), Vector3i(2, 3, 2), Vector3i(2, 2, 0)]  # what had to come out from the skin and the trousers takes the cloth round it along
	for step: int in most:
		for turn: int in work.size() + 8:
			var more: bool = turn >= work.size() - 1 and turn < work.size() + 7
			var q: Vector3i = calm[(turn - work.size() + 1) % 2] if more else work[mini(turn, work.size() - 1)]
			if more and not jackets:
				continue
			for o: Dictionary in some:
				if step < PeoplePack.count_of(o["steps"]) and (not more or o["calm"]):
					var d: PeopleDrape = o["drape"]
					d._dispatch(rd, list, q, 3 if more and d._data.skirt and not d._data.top else 1 if step == 0 and o["first"] else 0, d._data.count)
			rd.compute_list_add_barrier(list)
		for w: Vector3i in after:
			if not over:
				break
			for o: Dictionary in some:
				var d: PeopleDrape = o["drape"]
				if step < PeoplePack.count_of(o["steps"]) and not d._data.over.is_empty():
					d._dispatch(rd, list, w, 2, d._data.count)
			rd.compute_list_add_barrier(list)
	for o: Dictionary in some:
		var d: PeopleDrape = o["drape"]
		d._dispatch(rd, list, Vector3i(4, 0, 0), 0, d._data.corners)
	rd.compute_list_end()
	rd.capture_timestamp("PeopleDrapeEnd")


## `first`: 1 lays the cloth down where it is carried; 2 keeps what is worn close with the body; 3 makes smooth only what lies round the hips.
func _dispatch(rd: RenderingDevice, list: int, q: Vector3i, first: int, size: int) -> void:
	var push: PackedByteArray = PackedInt32Array([q.x, _data.count, q.y, q.z, first, _data.corners]).to_byte_array()
	push.append_array(PackedFloat32Array([_data.knee, _data.high]).to_byte_array())
	rd.compute_list_bind_uniform_set(list, _set, 0)
	rd.compute_list_set_push_constant(list, push, push.size())
	rd.compute_list_dispatch(list, (size + 63) / 64, 1, 1)


func release() -> void:
	if not _library.drapes.has(self):
		return
	_library.drapes.erase(self)
	place.texture_rd_rid = RID()
	outward.texture_rd_rid = RID()
	RenderingServer.call_on_render_thread(_free.bind(self))


# Bound to itself, so it lives until the render thread has been here.
static func _free(d: PeopleDrape) -> void:
	var rd: RenderingDevice = RenderingServer.get_rendering_device()
	d._alive = false
	if d._set.is_valid() and rd.uniform_set_is_valid(d._set):
		rd.free_rid(d._set)
	d._set = RID()
	for r: RID in d._own + [d._person]:
		if r.is_valid():
			rd.free_rid(r)
	d._own.clear()
