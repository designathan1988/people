@warning_ignore_start("return_value_discarded")
class_name PeopleMotion
extends RefCounted
## The sixty-one movements of women or of men: turns of the 53 bones, and the way of the pelvis.


class Clip:
	var seconds: float
	var loops: bool
	var times: PackedFloat32Array
	var turns: Array[Quaternion] = []
	var hips: PackedVector3Array


const BONES: int = 53
const STOOPS: Array[int] = [41, 42, 5, 6, 26, 11]  # spine_02, spine_03, both clavicles, neck, head
const STOOP_PARTS: Array[float] = [0.45, 0.55, -1.0, -1.0, 0.3, -1.3]
const LOFT: Dictionary[String, float] = {"trousers_wide": 0.017, "shorts": 0.012, "shorts_sport": 0.014, "skirt_midi": 0.045, "skirt_flared": 0.045, "skirt_pencil": 0.045, "dress_summer": 0.045, "dress_long": 0.045, "dress_office": 0.045}  # how much higher hands lie on loose trousers, metres (studio/generator/ways.py)
const LOFT_WOMEN: Dictionary[String, float] = {"trousers_wide": 0.017, "shorts": 0.012, "shorts_sport": 0.014, "jeans": 0.010, "trousers": 0.010, "joggers": 0.012, "skirt_midi": 0.045, "skirt_flared": 0.045, "skirt_pencil": 0.045, "dress_summer": 0.045, "dress_long": 0.045, "dress_office": 0.045}  # theirs were laid on slim jeans

var rest_height: float
var _d: PeoplePack
var _book: Dictionary[StringName, Dictionary] = {}
var _clips: Dictionary[StringName, Clip] = {}
var _hip: PackedVector3Array
var _rest: Vector3


func _init(pack: PeoplePack) -> void:
	_d = pack
	_hip = pack.vectors("pelvis")
	var r: Array = pack.head["pelvis_rest"]
	_rest = Vector3(str(r[0]).to_float(), str(r[1]).to_float(), str(r[2]).to_float())
	rest_height = _rest.y
	for c: Dictionary in PeoplePack.list(pack.head["clips"]):
		_book[StringName(str(c["name"]))] = c


func clip(name: StringName) -> Clip:
	if _clips.has(name):
		return _clips[name]
	if not _book.has(name):
		push_error("People: there is no movement called %s" % name)
		return clip(&"idle")
	var c: Dictionary = _book[name]
	var from: int = int(str(c["start"]).to_float())
	var n: int = int(str(c["frames"]).to_float())
	var out: Clip = Clip.new()
	out.seconds = str(c["seconds"]).to_float()
	out.loops = c["loops"]
	out.times = _d.floats("time").slice(from, from + n)
	for i: int in range(from, from + n):
		out.hips.append(_hip[i] - _rest)
	var o: int = _d.at("rotation") + from * BONES * 8
	out.turns.resize(n * BONES)
	for i: int in n * BONES:
		out.turns[i] = Quaternion(_d.bytes.decode_s16(o), _d.bytes.decode_s16(o + 2), _d.bytes.decode_s16(o + 4), _d.bytes.decode_s16(o + 6)).normalized()
		o += 8
	_clips[name] = out
	return out


## Where in a movement a time lies: it goes round, or stays at its end.
func within(name: StringName, seconds: float) -> float:
	var c: Clip = clip(name)
	return fposmod(seconds, c.seconds) if c.loops else clampf(seconds, 0.0, c.seconds)


## Turns of all bones at a time, and how far the pelvis has moved from its rest, in `hip`.
func sample(name: StringName, seconds: float, turns: Array[Quaternion]) -> Vector3:
	var c: Clip = clip(name)
	var t: float = within(name, seconds)
	var last: int = c.times.size() - 1
	var i: int = clampi(c.times.bsearch(t, false) - 1, 0, maxi(last - 1, 0))
	var j: int = mini(i + 1, last)
	var k: float = clampf((t - c.times[i]) / maxf(c.times[j] - c.times[i], 1e-6), 0.0, 1.0)
	for b: int in BONES:
		turns[b] = c.turns[i * BONES + b].slerp(c.turns[j * BONES + b], k)
	return c.hips[i].lerp(c.hips[j], k)


## A plain seat for who sits, stool, car seat or saddle, where the hips are lowest; about the feet of a person with these joints. The same as in studio/src/seat.js.
const SEATS: Dictionary[StringName, AABB] = {&"stool": AABB(Vector3(-0.20, -0.05, -0.13), Vector3(0.40, 0.05, 0.37)), &"car": AABB(Vector3(-0.25, -0.14, -0.13), Vector3(0.50, 0.14, 0.49)), &"moto": AABB(Vector3(-0.13, -0.10, -0.31), Vector3(0.26, 0.10, 0.56)), &"bike": AABB(Vector3(-0.075, -0.05, -0.14), Vector3(0.15, 0.05, 0.25))}
const SITS: Dictionary[StringName, StringName] = {&"chairSit": &"stool", &"eatIdle": &"stool", &"sitIdle": &"stool", &"sitDown": &"stool", &"standUp": &"stool", &"carDrive": &"car", &"carRide": &"car", &"carRearRide": &"car", &"cabDrive": &"car", &"cabRide": &"car", &"motoRide": &"moto", &"motoStop": &"moto", &"bikePedal": &"bike", &"bikeStop": &"bike"}
var _lowest: Dictionary[StringName, Vector3] = {}


func seat(name: StringName, joints: PackedVector3Array) -> AABB:
	if not SITS.has(name):
		return AABB()
	if not _lowest.has(name):
		var low: Vector3 = Vector3(0.0, 9.0, 0.0)
		for h: Vector3 in clip(name).hips:
			if h.y < low.y - 0.004:
				low = h
		_lowest[name] = low
	var kind: StringName = SITS[name]
	var size: float = joints[27].y / 0.84
	var box: AABB = SEATS[kind]
	var scale: float = 1.0 if kind == &"stool" else size
	return AABB(joints[27] + _lowest[name] * (joints[27].y / rest_height) + Vector3(0.0, -0.105 * size, 0.0) + box.position * scale, box.size * scale)


## What a body adds to every movement (studio/generator/ways.py, the same in the page's person.js): fuller people let their arms hang farther out, as long as they do hang;
## old people stoop, their knees a little bent; the hands of who sits lie on the thighs one has. Changes `turns` and gives back where the hips are.
## `joints` are the body's own, `ways` how far the arms hang out and how much it stoops (degrees), and how much higher the hands lie (metres).
func lived(name: StringName, turns: Array[Quaternion], hip: Vector3, joints: PackedVector3Array, ways: Vector3) -> Vector3:
	var arms: float = ways.x
	var stoop: float = ways.y
	var held: String = str(name)
	if ways.z != 0.0 and (held.begins_with("sit") or held == "standUp" or held == "chairSit" or held.begins_with("carR") or held.begins_with("cabR")):
		for side: int in 2:
			var u: Quaternion = turns[51 + side]
			var was: Quaternion = turns[18 + side]
			var bent: float = smoothstep(35.0, 60.0, rad_to_deg(2.0 * acos(minf(1.0, absf(turns[3 + side].w)))))
			turns[18 + side] = u.inverse() * Quaternion(Vector3.RIGHT, -ways.z / joints[9 + side].distance_to(joints[18 + side]) * bent) * u * was
			turns[9 + side] = turns[18 + side].inverse() * was * turns[9 + side]
	if arms != 0.0:
		for side: int in 2:
			var up: int = 51 + side
			var fore: int = 18 + side
			var hand: int = 9 + side
			var u: Quaternion = turns[up]
			var hangs: float = smoothstep(0.75, 0.93, -(u * (joints[fore] - joints[up]).normalized()).y) * smoothstep(0.55, 0.85, -((u * turns[fore]) * (joints[hand] - joints[fore]).normalized()).y)
			var a: float = deg_to_rad(arms) * hangs * (1.0 if side == 0 else -1.0)
			turns[fore] = u.inverse() * Quaternion(Vector3.BACK, -0.5 * a) * u * turns[fore]
			turns[up] = Quaternion(Vector3.BACK, a) * u
	if stoop == 0.0 or held.begins_with("car") or held.begins_with("cab") or held.begins_with("moto") or held.begins_with("bike"):
		return hip
	for i: int in STOOPS.size():
		turns[STOOPS[i]] = Quaternion(Vector3.RIGHT, deg_to_rad(stoop) * STOOP_PARTS[i]) * turns[STOOPS[i]]
	var drop: float = 0.0
	for side: int in 2:
		var thigh: int = 43 + side
		var calf: int = 3 + side
		var foot: int = 7 + side
		var f: float = 0.6 * deg_to_rad(stoop) * (1.0 - smoothstep(18.0, 48.0, rad_to_deg(2.0 * acos(minf(1.0, absf(turns[calf].w))))))
		turns[thigh] = Quaternion(Vector3.RIGHT, -f) * turns[thigh]
		turns[calf] = Quaternion(Vector3.RIGHT, 2.0 * f) * turns[calf]
		turns[foot] = Quaternion(Vector3.RIGHT, -f) * turns[foot]
		drop = maxf(drop, (joints[thigh].distance_to(joints[calf]) + joints[calf].distance_to(joints[foot])) * (1.0 - cos(f)))
	return hip - Vector3(0.0, drop * rest_height / joints[27].y, 0.0)
