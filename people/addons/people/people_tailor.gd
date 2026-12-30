## Clothes cut to measure, the same as tailor.js in the studio: `long` and `sleeve` (0 to 1, 1 as made) shorten a garment with a clean new hem,
## `wide` (1 as made) lets it out or takes it in.
@warning_ignore_start("return_value_discarded")
class_name PeopleTailor
extends RefCounted

const SLEEVE: float = 0.20  # the shortest, of the arm
const LEG: float = 0.87  # the shortest, of the thigh: bare skin begins there
const WAIST: float = 0.03  # of the body over the hip joint, so that a waistband stays covered
const LEFT: Array[int] = [51, 18, 9]
const RIGHT: Array[int] = [52, 19, 10]

var hem: float = -9.0
var end: float = 9.0
var _joints: PackedVector3Array
var _skirt: bool
var _s: PackedFloat32Array = PackedFloat32Array()  # for every point: metres along its arm, -1 on trunk and legs
var _f: PackedFloat32Array = PackedFloat32Array()  # for every point: how far inside the cut


static func number(g: Dictionary, key: String, made: float) -> float:
	return str(g[key]).to_float() if g.get(key) != null else made


static func widened(v: Vector3, wide: float) -> Vector3:
	return v * (1.0 + (wide - 1.0) * smoothstep(0.003, 0.012, v.length()))


## Null when the garment is worn as it was made.
static func of(g: Dictionary, slot: String, p: PackedVector3Array, joints: PackedVector3Array, d: PeopleStore.Garment) -> PeopleTailor:
	var long: float = number(g, "long", 1.0)
	var sleeve: float = number(g, "sleeve", 1.0)
	if slot == "shoes" or slot == "accessory" or (long >= 0.995 and sleeve >= 0.995):
		return null
	var t: PeopleTailor = PeopleTailor.new()
	t._joints = joints
	t._skirt = str(g["name"]).begins_with("skirt") or str(g["name"]).begins_with("dress")
	var low: float = 9.0
	var far: float = 0.0
	t._s.resize(p.size())
	for i: int in p.size():
		var s: float = t._along(p[i], d.bones, d.weights, i * 4)
		t._s[i] = s
		if s < 0.0:
			low = minf(low, p[i].y)
		else:
			far = maxf(far, s)
	var hip: float = joints[43].y
	var least: float = joints[27].y + WAIST * hip / 0.84 if slot == "top" else hip - LEG * (hip - joints[3].y)
	var short: float = SLEEVE * joints[51].distance_to(joints[9])
	if low < least - 0.015 and long < 0.995:
		t.hem = least + (low - least) * long
	if far > short + 0.03 and sleeve < 0.995:
		t.end = short + (far - short) * sleeve
	t._f.resize(p.size())
	for i: int in p.size():
		var r: int = d.same[i]
		t._f[i] = p[r].y - t.hem if t._s[r] < 0.0 else t.end - t._s[r]
	return t


## For skirts in movement: what of the legs may come to light. Null for other garments.
static func swinging(name: String, p: PackedVector3Array, joints: PackedVector3Array) -> PeopleTailor:
	if not (name.begins_with("skirt") or name.begins_with("dress")):
		return null
	var t: PeopleTailor = PeopleTailor.new()
	t._joints = joints
	t._skirt = true
	var low: float = 9.0
	for v: Vector3 in p:
		low = minf(low, v.y)
	t.hem = minf(low + 0.30, joints[43].y - LEG * (joints[43].y - joints[3].y) + 0.16)
	return t


func _along(v: Vector3, bones: PackedInt32Array, weights: PackedFloat32Array, at: int) -> float:
	var left: float = 0.0
	var right: float = 0.0
	for e: int in 4:
		if LEFT.has(bones[at + e]):
			left += weights[at + e]
		elif RIGHT.has(bones[at + e]):
			right += weights[at + e]
	if left <= 0.5 and right <= 0.5:
		return -1.0
	var from: Vector3 = _joints[51 if left > 0.5 else 52]
	return maxf(0.0, (v - from).dot((_joints[9 if left > 0.5 else 10] - from).normalized()))


## Points beyond the cut move along the cloth to it. Changes p, uv, bones and weights; `placed` (one byte a point) says which are there already.
func trim(d: PeopleStore.Garment, t: PackedInt32Array, w: Dictionary, placed: PackedByteArray) -> void:
	var p: PackedVector3Array = PeoplePack.points(w["p"]).duplicate()
	var from: PackedVector3Array = p.duplicate()
	var uv: PackedVector2Array = w["uv"]
	uv = uv.duplicate()
	var uv_from: PackedVector2Array = uv.duplicate()
	var bones: PackedInt32Array = PeoplePack.whole(w["bones"]).duplicate()
	var weights: PackedFloat32Array = w["weights"]
	weights = weights.duplicate()
	var sum: PackedVector3Array = PackedVector3Array()
	sum.resize(d.count)
	var many: PackedInt32Array = PackedInt32Array()
	many.resize(d.count)
	var uv_sum: PackedVector2Array = PackedVector2Array()
	uv_sum.resize(d.count)
	var uv_many: PackedInt32Array = many.duplicate()
	var next: PackedInt32Array = many.duplicate()
	for i: int in t.size():
		var a: int = t[i]
		if _f[a] < 0.0:
			continue
		for o: int in [1, 2]:
			var b: int = t[i - i % 3 + (i + o) % 3]
			var r: int = d.same[b]
			if _f[b] >= 0.0 or placed[r] == 1:
				continue
			var k: float = _f[a] / maxf(1e-6, _f[a] - _f[b])
			sum[r] += from[a].lerp(from[b], k)
			if many[r] == 0:
				next[r] = a
			many[r] += 1
			uv_sum[b] += uv_from[a].lerp(uv_from[b], k)
			uv_many[b] += 1
	for i: int in d.count:
		var r: int = d.same[i]
		if _f[i] >= 0.0 or placed[r] == 1:
			continue
		if many[r] == 0:
			if _s[r] < 0.0:
				p[i].y = hem  # nobody draws it, but what measures the cloth must not find it below
			continue
		p[i] = sum[r] / many[r]
		if uv_many[i] > 0:
			uv[i] = uv_sum[i] / uv_many[i]
		for e: int in 4:
			bones[i * 4 + e] = d.bones[next[r] * 4 + e]
			weights[i * 4 + e] = d.weights[next[r] * 4 + e]
	for r: int in d.count:
		if many[r] > 0:
			placed[r] = 1
	w["p"] = p
	w["uv"] = uv
	w["bones"] = bones
	w["weights"] = weights


## The faces that are left.
func kept(t: PackedInt32Array) -> PackedInt32Array:
	var out: PackedInt32Array = PackedInt32Array()
	for i: int in range(0, t.size(), 3):
		if _f[t[i]] >= 0.0 or _f[t[i + 1]] >= 0.0 or _f[t[i + 2]] >= 0.0:
			out.append_array([t[i], t[i + 1], t[i + 2]])
	return out


## Skin that the garment used to hide shows again beyond its new hem, and a little way up inside it.
func bares(v: Vector3, bones: PackedInt32Array, shares: PackedInt32Array, at: int) -> bool:
	var weights: PackedFloat32Array = PackedFloat32Array([shares[at] / 65535.0, shares[at + 1] / 65535.0, shares[at + 2] / 65535.0, shares[at + 3] / 65535.0])
	var s: float = _along(v, bones.slice(at, at + 4), weights, 0)
	return v.y < hem + (0.14 if _skirt else 0.03) if s < 0.0 else s > end - 0.03
