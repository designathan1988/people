@warning_ignore_start("integer_division", "return_value_discarded")
class_name PeopleComposer
extends RefCounted
## Works out one person's points on a worker thread: body, face, clothes, hair. The same steps as studio/src/person.js, outfit.js and hair.js.

## How far skin under cloth is drawn in at each level, so that coarse cloth never shows it.
const UNDER: Array[float] = [0.0, 0.022, 0.036, 0.042]
const SIDES: PackedStringArray = ["Left", "Right"]
const EDGE: float = 0.4  # the share of it where the bare skin begins, still well under the cloth
const FACE: PackedStringArray = ["blink", "joy", "sadness", "anger", "surprise", "brow_raise", "open", "round", "puckered", "spread", "shut", "look_left", "look_right"]
const SLOTS: PackedStringArray = ["accessory", "shoes", "full", "top", "bottom"]  # from the outermost in
const CLOTH: Dictionary[String, String] = {"top": "cloth_top", "bottom": "cloth_bottom", "full": "cloth_full", "shoes": "shoes", "accessory": "accessory"}
const HAIRY: PackedStringArray = ["lash", "brow"]
const LEGS: PackedInt32Array = [43, 3, 7, 44, 4, 8]  # hip, knee and ankle, left then right
## Where each piece lies in the crowd's picture, as parts of its side.
const ATLAS: Dictionary[String, Rect2] = {
	"skin_face": Rect2(0, 0, 448, 448), "skin_body": Rect2(448, 0, 320, 448), "hair_cards": Rect2(768, 0, 256, 448), "cloth_top": Rect2(0, 448, 512, 512), "cloth_full": Rect2(0, 448, 512, 512),
	"cloth_bottom": Rect2(512, 448, 384, 384), "shoes": Rect2(512, 832, 384, 192), "eye": Rect2(896, 448, 128, 128), "accessory": Rect2(896, 576, 128, 128)}

var _brows: int = -1  # where this face's brows are told in faces.people
var _store: PeopleStore
var _a: PersonAppearance
var _model: PersonModel
var _p: PackedVector3Array  # points: body, scan, then the short hairs
var _n: PackedVector3Array
var _scale: float  # one scan centimetre on this person, metres
var _lids: PackedFloat32Array = PackedFloat32Array([0.0, 0.0])  # how far each upper lid is closed at rest; below nothing: opened
var _head_scale: float


func _init(store: PeopleStore, model: PersonModel) -> void:
	_store = store
	_model = model
	_a = model.appearance


## Runs on a worker thread. The arrays end in the model; meshes are made from them on the main thread.
func run() -> void:
	_store.load_core()
	_model.modes = _store.act_modes
	_body()
	var worn: Array[Dictionary] = _outfit()
	if _model.close:
		var stands: PackedInt32Array = PackedInt32Array()
		for w: Dictionary in worn:
			if w["slot"] == "shoes":
				var under: PeopleStore.Garment = w["garment"]
				stands = under.stands
		_model.solid = PeopleSolid.skin_of(_store, _p, stands)
	for level: int in [0, 1] if _model.close else [2, 3]:
		_pieces(level, worn)
	if not _model.close:
		var paint: PeoplePaint = PeoplePaint.new(_store, _a)
		paint.iris_wide = _model.iris_wide
		_model.atlas = paint.person()
	_hair(worn)
	if _model.close:
		_beard()


func _body() -> void:
	var shape: PeoplePack = _store.shape(_a.body)
	_head_scale = shape.number("head_scale")
	_scale = _store.scan_scale * _head_scale
	_model.scale = _scale
	_model.joints = shape.vectors("joints")
	var p: PackedVector3Array = shape.vectors("points")
	var names: PackedStringArray = shape.names("move_names")
	var origin: Dictionary = _a.value("shape.origin")
	var total: float = 0.0
	for k: String in origin:
		total += str(origin[k]).to_float()
	total = maxf(total, 1.0)
	var w: Dictionary[String, float] = {
		"thin": maxf(-_a.number("shape.weight"), 0.0), "heavy": maxf(_a.number("shape.weight"), 0.0), "soft": maxf(-_a.number("shape.muscle"), 0.0), "strong": maxf(_a.number("shape.muscle"), 0.0),
		"younger": maxf(-_a.number("shape.age"), 0.0), "older": maxf(_a.number("shape.age"), 0.0)}
	for k: String in origin:
		w[k] = str(origin[k]).to_float() / total
	var from: int = shape.at("moves")
	var raw: PackedByteArray = shape.bytes
	for k: String in w:
		if w[k] == 0.0:
			continue
		var q: float = w[k] * shape.number("moves_step")
		var o: int = from + names.find(k) * p.size() * 6
		for i: int in p.size():
			p[i] += Vector3(raw.decode_s16(o), raw.decode_s16(o + 2), raw.decode_s16(o + 4)) * q
			o += 6
	var faces: PeoplePack = _store.faces
	var which: int = faces.names("face_names").find(_a.text("face.base"))
	if which >= 0:
		_brows = faces.at("brows") + which * _store.hairs
		_add_scan(p, faces.bytes, faces.at("faces") + which * _store.scan * 6, faces.number("face_step") * _scale)
	var traits: PackedStringArray = faces.names("trait_names")
	for i: int in traits.size():
		var v: float = _a.number("face.traits." + traits[i])
		if v != 0.0:
			_add_scan(p, faces.bytes, faces.at("traits") + i * _store.scan * 6, faces.number("trait_step") * _scale * v)
	_uneven(p)
	_straighten(p)
	_p = p
	if _model.close or legs_matter(_a):
		_model.leg_radii = leg_radii(_store, p, _model.joints)
	for side: String in SIDES:  # the head nods a little, the eyes look ahead
		_express(_p, "eyeLookUp" + side, 0.25)
	var h: PackedFloat32Array = habit(_a.number("seed"))
	# nobody is even: one brow stands higher, one corner of the mouth is firmer; always the same for the same person
	var lasting: Dictionary[String, float] = {
		"browOuterUpLeft": maxf(0.0, h[2]) * 0.07, "browOuterUpRight": maxf(0.0, -h[2]) * 0.07, "browDownLeft": 0.05 + maxf(0.0, -h[2]) * 0.04, "browDownRight": 0.05 + maxf(0.0, h[2]) * 0.04, "cheekSquintLeft": 0.12, "cheekSquintRight": 0.12, "mouthDimpleLeft": 0.06, "mouthDimpleRight": 0.06,
		"mouthSmileLeft": 0.11 + maxf(0.0, h[3]) * 0.05, "mouthSmileRight": 0.11 + maxf(0.0, -h[3]) * 0.05, "mouthPressLeft": maxf(0.0, h[4]) * 0.12, "mouthPressRight": maxf(0.0, -h[4]) * 0.12,
		"mouthLeft" if h[5] > 0.0 else "mouthRight": absf(h[5]) * 0.06}
	for name: String in lasting:
		if lasting[name] > 0.001:
			_express(_p, name, lasting[name])
	var older: float = w["older"]
	var asian: float = w.get("asian", 0.0)
	_open_eyes(h[0], shape, older, asian)
	_close_eyes()
	_short_hairs(_p)
	_n = _normals(_p)


func _add_scan(p: PackedVector3Array, raw: PackedByteArray, o: int, q: float) -> void:
	var b: int = _store.body_points
	var give: PackedFloat32Array = _store.give
	for i: int in _store.scan:
		p[b + i] += Vector3(raw.decode_s16(o), raw.decode_s16(o + 2), raw.decode_s16(o + 4)) * (q * (1.0 - give[b + i]))
		o += 6


## Whether this person's legs move under a skirt.
static func skirted(a: PersonAppearance) -> bool:
	for slot: String in ["bottom", "full"]:
		var name: String = a.garment(slot).get("name", "")
		if name.begins_with("skirt") or name.begins_with("dress"):
			return true
	return false


## Whether anything this person wears hangs around both legs: a skirt, a dress or a long coat.
static func legs_matter(a: PersonAppearance) -> bool:
	return skirted(a) or a.garment("top").get("name", "") == "coat"


## How far each garment keeps from the legs, metres, by its surface; none for who walks in trousers. A coat stays as far out as the cloth of the trousers beneath it does at the knee.
static func laps_of(a: PersonAppearance, trousers: PackedVector3Array, joints: PackedVector3Array, radii: PackedFloat32Array) -> Dictionary[String, float]:
	if skirted(a):
		return {CLOTH["bottom"]: 0.005, CLOTH["full"]: 0.005, CLOTH["top"]: 0.012}
	if not legs_matter(a):
		return {}
	var knee: Vector3 = joints[LEGS[1]]
	var around: PackedFloat32Array = PackedFloat32Array()
	for v: Vector3 in trousers:
		if v.x > 0.0 and absf(v.y - knee.y) < 0.04:
			around.append(Vector2(v.x - knee.x, v.z - knee.z).length())
	around.sort()
	return {CLOTH["top"]: clampf(around[int(around.size() * 0.8)] - radii[4] + 0.008, 0.012, 0.06) if not around.is_empty() else 0.012}


## The legs as nine balls from hip to ankle, as Person.measureLegs in person.js takes them off a body.
static func leg_radii(store: PeopleStore, p: PackedVector3Array, joints: PackedVector3Array) -> PackedFloat32Array:
	var bins: Array[PackedFloat32Array] = []
	for i: int in 9:
		bins.append(PackedFloat32Array())
	for i: int in store.body_points:
		var most: int = i * 4
		for e: int in range(i * 4 + 1, i * 4 + 4):
			if store.shares[e] > store.shares[most]:
				most = e
		var at: int = LEGS.find(store.bones[most])
		if at < 0 or at % 3 == 2:
			continue
		var a: Vector3 = joints[LEGS[at]]
		var d: Vector3 = joints[LEGS[at + 1]] - a
		var q: Vector3 = p[i] - a
		var t: float = d.dot(q) / d.length_squared()
		if t >= -0.05 and t <= 1.05:
			bins[mini(8, roundi(clampf(t, 0.0, 1.0) * 4.0) + at % 3 * 4)].append(q.distance_to(d * t))
	var out: PackedFloat32Array = PackedFloat32Array()
	for i: int in 9:
		var b: PackedFloat32Array = bins[i]
		b.sort()
		out.append(b[int(b.size() * (0.98 if i > 2 and i < 7 else 0.86))] if not b.is_empty() else 0.05)  # knee and calf bulge to one side
	out[0] = minf(out[0], out[1] * 1.04)
	return out


## Eight numbers of a person's own, -1 to 1: how lids, brows, mouth and head differ from one side to the other. The same as Person.asymmetry in person.js.
static func habit(seed_: float) -> PackedFloat32Array:
	var out: PackedFloat32Array = PackedFloat32Array()
	for i: int in 8:
		out.append(fposmod(sin(seed_ * 12.9898 + i * 78.233) * 43758.5453, 1.0) * 2.0 - 1.0)
	return out


# No face is the same on both sides: a slow drift of a millimetre at most.
func _uneven(p: PackedVector3Array) -> void:
	var seed_: float = _a.number("seed")
	for i: int in range(_store.body_points, _store.count):
		var o: Vector3 = _store.own[i]
		var k: float = (1.0 - _store.give[i]) * 0.0013 * minf(1.0, absf(o.x) / 3.0)
		if k == 0.0:
			continue
		var e: float = 1.0 - exp(-(pow((absf(o.x) - 3.1) / 2.6, 2.0) + pow((o.y - 3.6) / 2.4, 2.0)))
		p[i] += Vector3(cos(o.y * 0.27 + seed_ * 2.3) * k * 0.8 * e, sin(o.y * 0.31 + seed_ * 1.7) * signf(o.x) * k * e, 0.0)


## Where an eye looks: the middle of the iris' rim, the way it faces, and its radius.
func _iris(p: PackedVector3Array, e: int) -> Array[Vector3]:
	var ring: PackedInt32Array = _store.eye_ring[e]
	var c: Vector3 = Vector3.ZERO
	for i: int in ring:
		c += p[i]
	c /= ring.size()
	var n: Vector3 = Vector3.ZERO
	var r: float = 0.0
	for j: int in ring.size():
		var u: Vector3 = p[ring[j]] - c
		n += u.cross(p[ring[(j + 1) % ring.size()]] - c)
		r += u.length()
	return [c, n.normalized(), Vector3(r / ring.size(), 0.0, 0.0)]


# The line from the back of a ball through its pupil; on the neutral head it is known to look straight ahead.
func _axis(p: PackedVector3Array, e: int) -> Vector3:
	return (_middle(p, _store.eye_front[e]) - _middle(p, _store.eye_back[e])).normalized()


static func _middle(p: PackedVector3Array, l: PackedInt32Array) -> Vector3:
	var sum: Vector3 = Vector3.ZERO
	for i: int in l:
		sum += p[i]
	return sum / l.size()


# Both eyes of every face look straight ahead. The same as Person.straighten in person.js.
func _straighten(p: PackedVector3Array) -> void:
	for e: int in 2:
		var m: Vector3 = _middle(p, _store.eye_belt[e])
		var turn: Quaternion = Quaternion(_axis(p, e), _axis(_store.own, e))
		for i: int in range(_store.eye_from[e], _store.eye_to[e]):
			p[i] = m + turn * (p[i] - m)


# How far one point of the core rises, on the middle of `l`, with the whole of an expression.
func _rise(name: String, l: PackedInt32Array) -> float:
	var i: int = _store.expressions.find(name)
	var raw: PackedByteArray = _store.core.bytes
	var sum: float = 0.0
	for j: int in range(_store.expression_at[i], _store.expression_at[i + 1]):
		if l.has(_store.expression_point[j] + _store.body_points):
			sum += raw.decode_s16(_store.expression_move + j * 6 + 2)
	return sum * _store.expression_step * _head_scale / l.size()


func _height(l: PackedInt32Array) -> float:
	var sum: float = 0.0
	for i: int in l:
		sum += _p[i].y
	return sum / l.size()


# The eyes are as far open as people's are. The same as Person.openEyes in person.js, where the measures are told.
func _open_eyes(own: float, shape: PeoplePack, old: float, asian: float) -> void:
	var child: bool = str(shape.head["age"]) == "child"
	var woman: bool = str(shape.head["sex"]) == "f"
	for e: int in 2:
		var at: Array[Vector3] = _iris(_p, e)
		var r: float = maxf(at[2].x, 0.0058)
		var over: float = (0.9 if child else 1.4 if woman else 1.5) + 0.8 * old + 0.6 * asian + 0.15 * own * (-1.0 if e == 1 else 1.0)
		var under: float = (0.0 if child else 0.3 if woman else 0.5) + 0.3 * old + 0.3 * asian
		var up: float = (at[0].y + r - over * 0.001 * _head_scale - _height(_store.lid_up[e])) * 0.9
		var low: float = (at[0].y - r + under * 0.001 * _head_scale - _height(_store.lid_low[e])) * 0.9
		var a: float = _rise("eyeBlink" + SIDES[e], _store.lid_up[e])
		var b: float = _rise("eyeSquint" + SIDES[e], _store.lid_up[e])
		var c: float = _rise("eyeBlink" + SIDES[e], _store.lid_low[e])
		var d: float = _rise("eyeSquint" + SIDES[e], _store.lid_low[e])
		var q: float = 1.0 / (a * d - b * c)
		_lids[e] = clampf((up * d - b * low) * q, -0.55, 0.25)
		_model.iris_wide = clampf(0.0061 / at[2].x, 1.0, 1.25)  # an iris is 11.7 mm wide in everybody
		_express(_p, "eyeBlink" + SIDES[e], _lids[e])
		_express(_p, "eyeSquint" + SIDES[e], clampf((a * low - c * up) * q, -0.45, 0.25))


var _shut: Array[PackedVector3Array] = []  # for each eye what a whole blink does to the scan's points
var _more: Array[PackedVector3Array] = []  # and how that differs from the scan's own blink, which is in what the actors do


# What a whole blink does to this person's points. The same as Person.closeEyes in person.js, where it is told.
func _close_eyes() -> void:
	_shut.clear()
	_more.clear()
	var core: PeoplePack = _store.core
	var points: PackedInt32Array = core.ints("lid_point")
	var places: PackedFloat32Array = core.floats("lid_at")
	var shares: PackedFloat32Array = core.floats("lid_share")
	var from: int = 0
	for e: int in 2:
		var both: Array = PeoplePack.list(PeoplePack.list(core.head["lid_edge"])[e])
		var up: PackedInt32Array = PackedInt32Array(PeoplePack.list(both[0]))
		var low: PackedInt32Array = PackedInt32Array(PeoplePack.list(both[1]))
		var side: float = -1.0 if e == 1 else 1.0
		var m: PackedVector3Array = PackedVector3Array()
		m.resize(_store.count)
		_express(m, "eyeBlink" + SIDES[e], 1.0)
		var row: Array[int] = []
		row.assign(range(low.size()))
		row.sort_custom(func(i: int, j: int) -> bool: return _p[low[i]].x * side < _p[low[j]].x * side)
		var n: int = up.size()
		var need: PackedVector3Array = PackedVector3Array()  # for each place of the upper edge the way to the lower one, and what the blink does to that way
		var does: PackedVector3Array = PackedVector3Array()
		var a: float = 0.0
		var b: float = 0.0
		for k: int in n:
			var i: int = up[k]
			var x: float = _p[i].x * side
			var j: int = 1
			while j < row.size() - 1 and x > _p[low[row[j]]].x * side:
				j += 1
			var u: int = low[row[j - 1]]
			var v: int = low[row[j]]
			var t: float = clampf((x - _p[u].x * side) / (_p[v].x * side - _p[u].x * side), 0.0, 1.0)
			need.append(_p[u].lerp(_p[v], t) - _p[i] + Vector3(0.0, -0.0003 - 0.0007 * minf(1.0, mini(k, n - 1 - k) / 4.0), 0.0004))
			does.append(m[i] - m[u].lerp(m[v], t))
			a += need[-1].y * does[-1].y
			b += does[-1].y * does[-1].y
		var far: float = clampf(a / b, 0.7, 1.8)
		var rest: PackedVector3Array = PackedVector3Array()
		rest.resize(n)
		for i: int in range(1, n - 1):
			rest[i] = need[i] - does[i] * far
		for round_: int in 2:
			var q: PackedVector3Array = rest.duplicate()
			for i: int in range(1, n - 1):
				var even: Vector3 = (rest[i - 1] + rest[i] * 2.0 + rest[i + 1]) / 4.0
				q[i] = Vector3(0.0, minf(rest[i].y, even.y), even.z)
			rest = q
		var more: PackedVector3Array = PackedVector3Array()
		more.resize(_store.count)
		for i: int in range(_store.body_points, _store.count):
			more[i] = m[i] * (far - 1.0)
			m[i] *= far
		var size: int = PeoplePack.count_of(PeoplePack.list(core.head["lid_count"])[e])
		for i: int in range(from, from + size):
			var f: int = mini(int(places[i]), n - 2)
			var add: Vector3 = rest[f].lerp(rest[f + 1], places[i] - f) * shares[i]
			add.x = 0.0
			m[points[i]] += add
			more[points[i]] += add
		# the lid lies over the ball and over the clear skin that stands out before it
		var belt: PackedInt32Array = _store.eye_belt[e]
		var middle: Vector3 = _middle(_p, belt)
		var round_ball: float = 0.0
		for i: int in belt:
			round_ball += _p[i].distance_to(middle) / belt.size()
		middle += _middle(m, belt)
		for i: int in range(from, from + size):
			var j: int = points[i]
			if not _store.of_skin(j):
				continue
			var v: Vector3 = _p[j] + m[j] - middle
			var r: float = v.length()
			var lack: float = round_ball * (1.0 + core.number("cornea") * smoothstep(0.84, 1.0, v.z / r)) + 0.0007 - r
			if v.z > 0.0 and lack > -0.003:
				var out: Vector3 = v * (lack + sqrt(lack * lack + 2.5e-7)) / 2.0 / r
				m[j] += out
				more[j] += out
		from += size
		_shut.append(m)
		_more.append(more)


func _express(p: PackedVector3Array, name: String, weight: float) -> void:
	var i: int = _store.expressions.find(name)
	var q: float = _store.expression_step * _head_scale * weight
	var raw: PackedByteArray = _store.core.bytes
	for j: int in range(_store.expression_at[i], _store.expression_at[i + 1]):
		var o: int = _store.expression_move + j * 6
		p[_store.expression_point[j] + _store.body_points] += Vector3(raw.decode_s16(o), raw.decode_s16(o + 2), raw.decode_s16(o + 4)) * q


func _short_hairs(p: PackedVector3Array) -> void:
	p.resize(_store.count + _store.hairs)
	var q: PackedInt32Array = _store.hair_point
	var w: PackedFloat32Array = _store.hair_share
	for i: int in _store.hairs:
		var j: int = i * 4
		p[_store.count + i] = p[q[j]] * w[j] + p[q[j + 1]] * w[j + 1] + p[q[j + 2]] * w[j + 2] + p[q[j + 3]] * w[j + 3] + _store.hair_offset[i] * _scale


func _normals(p: PackedVector3Array) -> PackedVector3Array:
	var n: PackedVector3Array = PackedVector3Array()
	n.resize(p.size())
	_gather(p, n, _store.skin_triangles)
	var inner: PackedVector3Array = PackedVector3Array()
	inner.resize(p.size())
	_gather(p, inner, _store.inner_triangles)
	for i: int in _store.inner_points:
		n[i] = inner[i]
	for i: int in n.size():
		n[i] = n[i].normalized()
	for i: int in _store.hairs:
		n[_store.count + i] = n[_store.hair_point[i * 4]]
	return n


static func _gather(p: PackedVector3Array, n: PackedVector3Array, t: PackedInt32Array) -> void:
	for i: int in range(0, t.size(), 3):
		var a: int = t[i]
		var b: int = t[i + 1]
		var c: int = t[i + 2]
		var f: Vector3 = (p[b] - p[a]).cross(p[c] - p[a])
		n[a] += f
		n[b] += f
		n[c] += f


# ---- clothes
func _outfit() -> Array[Dictionary]:
	var list: Array[Dictionary] = []
	var hidden: PackedByteArray = PackedByteArray()
	hidden.resize(20000)
	_veil.resize(_store.body_points)
	_veil.fill(0.0)
	var cover: Drum = null
	for slot: String in SLOTS:
		var g: Dictionary = _a.garment(slot)
		if not g.has("name"):
			continue
		var name: String = g["name"]
		var d: PeopleStore.Garment = _store.garment(name)
		var fit: PackedVector3Array = d.fit(_store.fit_of(_a.body))
		var hang: float = _store.pack("outfits/" + name).head.get("hang", -1.0)
		var looks: PackedVector4Array = PackedVector4Array()
		looks.resize(_store.body_points)
		var skin: PackedVector3Array = _p if hang < 0.0 else _worn(hang, looks)  # what it is tied to
		var p: PackedVector3Array = PackedVector3Array()
		p.resize(d.count)
		var wide: float = PeopleTailor.number(g, "wide", 1.0)
		for i: int in d.count:
			var j: int = i * 4
			p[i] = (fit[i] if wide == 1.0 or slot == "shoes" else PeopleTailor.widened(fit[i], wide)) + skin[d.tie[j]] * d.tie_share[j] + skin[d.tie[j + 1]] * d.tie_share[j + 1] + skin[d.tie[j + 2]] * d.tie_share[j + 2] + skin[d.tie[j + 3]] * d.tie_share[j + 3]
		var cut: PeopleTailor = PeopleTailor.of(g, slot, p, _model.joints, d)
		var placed: PackedByteArray = PackedByteArray()
		if cut != null:
			placed.resize(d.count)
			var short: Dictionary = {"p": p, "uv": d.uv, "bones": d.bones, "weights": d.weights}
			cut.trim(d, d.index, short, placed)
			p = short["p"]
			d = d.recut(short, cut)
		var far: PackedVector3Array = p
		var gone: PackedByteArray = PackedByteArray()
		var bones: PackedInt32Array = d.bones
		var weights: PackedFloat32Array = d.weights
		if slot == "top":
			cover = Drum.new(p, d.index, _model.joints[27])
		elif slot == "bottom" and cover != null:
			gone = cover.push(p, 0.010 if name.begins_with("shorts") else 0.016, fit, name.begins_with("skirt"), _model.joints[43].y)  # bare thighs begin right under shorts
			if _a.garment("top")["name"] != "coat":  # its fronts go with their own leg, as trousers do
				bones = bones.duplicate()  # the garment's own are shared by everybody who wears it
				weights = weights.duplicate()
				_hem(p, cover.lows, d, bones, weights)
			far = cover.tucked(p)
			_let_out(list, Drum.new(p, d.index, _model.joints[27], true), cover)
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
		var swings: PeopleTailor = PeopleTailor.swinging(name, p, _model.joints) if _model.close else null  # a skirt that swings shows the leg above its hem
		if _model.close:
			for i: int in d.veil.size():
				if d.veil[i] * STEP > _veil[i] and (cut == null or not cut.bares(_p[i], _store.bones, _store.shares, i * 4)):
					_veil[i] = d.veil[i] * STEP
		for i: int in d.hides.size():
			if (cut == null or not _shows(cut, d.hides[i])) and (swings == null or not _shows(swings, d.hides[i])):
				hidden[d.hides[i]] = 1
		list.append({"slot": slot, "garment": d, "p": p, "far": far, "n": n, "gone": gone, "bones": bones, "weights": weights, "cut": cut, "placed": placed})
	var trousers: PackedVector3Array = PackedVector3Array()
	for w: Dictionary in list:
		if w["slot"] == "bottom":
			trousers = w["p"]
	_model.laps = laps_of(_a, trousers, _model.joints, _model.leg_radii)
	PeopleCuffs.fit(list, _model.joints)
	if _model.close:
		_layers(list)
		_reach()
	_hide(hidden)
	return list


# Coarser faces reach further beyond a cut than fine ones: their own points move to it as well.
const ARMS: PackedInt32Array = [9, 10, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 45, 46, 47, 48, 49, 50, 51, 52]


## The trunk as cloth feels it, one smooth form: a tape round it at every height, which spans from breast to breast and over the hollow of the back; below what stands out cloth comes in no steeper than
## `hang` (metres in for a metre down). Tops and dresses are tied to this and not to the skin. The same as worn in outfit.js and in compose.py.
func _worn(hang: float, looks: PackedVector4Array) -> PackedVector3Array:
	const ROWS: int = 56
	const A: int = 72
	var j: PackedVector3Array = _model.joints
	var s: float = j[43].y / 0.84
	var y0: float = j[43].y - 0.18 * s
	var dy: float = (j[51].y + 0.02 * s - y0) / (ROWS - 1)
	var z0: float = j[27].z + 0.010
	var out: PackedVector3Array = _p.duplicate()
	var n: int = _store.body_points
	var arm: PackedFloat32Array = PackedFloat32Array()
	arm.resize(n)
	var ways: PackedVector2Array = PackedVector2Array()
	for a: int in A:
		ways.append(Vector2.from_angle(PI / 2.0 - ((a + 0.5) / A * 2.0 - 1.0) * PI))
	var reach: PackedFloat32Array = PackedFloat32Array()
	reach.resize(ROWS * A)
	reach.fill(-9.0)
	for i: int in n:
		for k: int in range(i * 4, i * 4 + 4):
			if ARMS.has(_store.bones[k]):
				arm[i] += _store.shares[k] / 65535.0
		var v: Vector3 = _p[i]
		if arm[i] >= 0.30 or v.y <= y0 - 0.02 or v.y >= y0 + dy * (ROWS - 1) + 0.02:
			continue
		var q: Vector2 = Vector2(v.x, v.z - z0)
		var own: int = floori((atan2(q.x, q.y) / PI + 1.0) * A / 2.0)
		var at: int = roundi((v.y - y0) / dy)
		for r: int in range(maxi(0, at - 1), mini(ROWS - 1, at + 1) + 1):
			if absf(v.y - y0 - r * dy) < 0.014 * s:
				for k: int in range(-12, 13):
					var a: int = (own + k + A) % A
					reach[r * A + a] = maxf(reach[r * A + a], q.dot(ways[a]))
	var tape: PackedFloat32Array = PackedFloat32Array()
	tape.resize(ROWS * A)
	tape.fill(9.0)
	for r: int in ROWS:
		for a: int in A:
			for k: int in range(-12, 13):
				var far: float = reach[r * A + (a + k + A) % A]
				if far > 0.0:
					tape[r * A + a] = minf(tape[r * A + a], far / cos(k * TAU / A))
			if tape[r * A + a] > 1.0 and r > 0:
				tape[r * A + a] = tape[r * A + a - A]
	for r: int in ROWS:
		for a: int in A / 2:
			var even: float = (tape[r * A + a] + tape[r * A + A - 1 - a]) / 2.0
			tape[r * A + a] = even
			tape[r * A + A - 1 - a] = even
	var top: int = floori((j[51].y - 0.055 * s - y0) / dy)
	for i: int in range(top * A - 1, -1, -1):
		tape[i] = maxf(tape[i], tape[i + A] - (hang if y0 + i / A * dy > j[43].y + 0.02 * s else minf(hang, 0.05)) * dy)  # from the widest place of the seat it falls straight
	for i: int in range(A, top * A):
		tape[i] = maxf(tape[i], tape[i - A] - dy)
	for turn: int in 5:
		var was: PackedFloat32Array = tape.duplicate()
		for i: int in range(A if turn < 3 else 0, (ROWS - 1) * A if turn < 3 else ROWS * A):
			var row: int = i / A * A
			tape[i] = (was[i - A] + 2.0 * was[i] + was[i + A]) / 4.0 if turn < 3 else (was[row + (i - row + A - 1) % A] + 2.0 * was[i] + was[row + (i - row + 1) % A]) / 4.0
	# a point's height and direction in it are those of the neutral body, set to this person's joints: under a breast skin lies on skin, and cloth tied to that would crease
	var from: PackedFloat32Array = [-90.0, -65.5, -43.6, -22.0, -11.0]
	var to: PackedFloat32Array = [j[43].y - 0.18 * s, j[43].y, j[42].y, j[51].y, j[26].y]
	for i: int in n:
		var o: Vector3 = _store.own[i]
		var e: int = 0 if o.y < from[1] else 1 if o.y < from[2] else 2 if o.y < from[3] else 3
		var y: float = to[e] + (o.y - from[e]) * (to[e + 1] - to[e]) / (from[e + 1] - from[e])
		var on: float = (1.0 - smoothstep(0.15, 0.50, arm[i])) * smoothstep(0.0, 1.0, (j[51].y + 0.015 * s - y) / (0.085 * s)) * smoothstep(y0 + 0.02 * s, y0 + 0.09 * s, y)
		if on <= 0.0:
			continue
		var t: float = atan2(o.x, o.z + 2.8)
		var f: float = (t / PI + 1.0) * A / 2.0 - 0.5
		var a: int = (floori(f) + A) % A
		var b: int = (a + 1) % A
		var h: float = clampf((y - y0) / dy, 0.0, ROWS - 1.001)
		var g: int = int(h) * A
		var m: float = lerpf(lerpf(tape[g + a], tape[g + b], f - floorf(f)), lerpf(tape[g + A + a], tape[g + A + b], f - floorf(f)), h - int(h))
		out[i] = out[i].lerp(Vector3(m * sin(t), y, z0 + m * cos(t)), on)
		var w: int = maxi(0, int(minf(ROWS - 1.001, h + 0.5)) - 1)
		var look: Vector3 = Vector3(sin(t), (tape[w * A + a] - tape[mini(w + 2, ROWS - 1) * A + a]) / (2.0 * dy), cos(t)).normalized() * on
		looks[i] = Vector4(look.x, look.y, look.z, on)
	return out


## Which way it looks: outwards from its axis, for between the legs skin looks down.
func _worn_n(skin: PackedVector3Array, looks: PackedVector4Array) -> PackedVector3Array:
	var n: PackedVector3Array = _normals(skin)
	for i: int in _store.body_points:
		n[i] = (n[i] * (1.0 - looks[i].w) + Vector3(looks[i].x, looks[i].y, looks[i].z)).normalized()
	for i: int in range(_store.body_points, n.size()):
		n[i] = _n[i]
	return n


## A top is let out over the skirt beneath it, from a hand above its hem down.
func _let_out(list: Array[Dictionary], skirt: Drum, cover: Drum) -> void:
	for w: Dictionary in list:
		if w["slot"] != "top":
			continue
		var d: PeopleStore.Garment = w["garment"]
		var p: PackedVector3Array = w["p"]
		var bones: PackedInt32Array = w["bones"]
		var weights: PackedFloat32Array = w["weights"]
		for i: int in d.count:
			var arm: float = 0.0
			for e: int in range(i * 4, i * 4 + 4):
				if bones[e] in [51, 52, 18, 19, 9, 10]:
					arm += weights[e]
			if arm <= 0.3:
				p[i] = skirt.outside(p[i], cover)
		var n: PackedVector3Array = PackedVector3Array()
		n.resize(d.count)
		for i: int in range(0, d.index.size(), 3):
			var f: Vector3 = (p[d.index[i + 1]] - p[d.index[i]]).cross(p[d.index[i + 2]] - p[d.index[i]])
			for e: int in 3:
				n[d.same[d.index[i + e]]] += f
		for i: int in d.count:
			if d.same[i] == i:
				n[i] = n[i].normalized()
		for i: int in d.count:
			n[i] = n[d.same[i]]
		w["p"] = p
		w["far"] = p
		w["n"] = n


func _shortened(w: Dictionary, t: PackedInt32Array, coarse: bool) -> Dictionary:
	var out: Dictionary = w.duplicate()
	var d: PeopleStore.Garment = w["garment"]
	var cut: PeopleTailor = w["cut"]
	var placed: PackedByteArray = w["placed"]
	out["uv"] = d.uv
	if coarse:
		out["p"] = w["far"]
	cut.trim(d, t, out, placed.duplicate())
	out["garment"] = d.recut(out, null)
	if coarse:
		out["far"] = out["p"]
	return out


const STEP: float = 0.00025  # of `veil` and `layer`, metres
const VEIL: float = 0.08  # what a full green of a corner's colour stands for, metres
const FORE: float = 0.018  # how far before cloth a hand is drawn, metres: no green at all
const HANDS: PackedInt32Array = [9, 10, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23, 24, 25, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 45, 46, 47, 48, 49, 50]
var _veil: PackedFloat32Array = PackedFloat32Array()  # how far each point of the skin steps back behind the clothes over it


## The order in which things are drawn: a jacket's shirt and tie step back behind it, trousers and skirts behind the top that hangs over them, from a hand below its hem up, for on a lap it lies over them there. The same as layers in outfit.js.
func _layers(list: Array[Dictionary]) -> void:
	const N: int = 36
	var low: PackedFloat32Array = PackedFloat32Array()
	low.resize(N)
	low.fill(9.0)
	var mid: float = _model.joints[27].z
	for w: Dictionary in list:
		var g: PeopleStore.Garment = w["garment"]
		var p: PackedVector3Array = w["p"]
		var back: PackedFloat32Array = PackedFloat32Array()
		back.resize(p.size())
		for i: int in g.layer.size():
			back[i] = g.layer[i] * STEP
		w["back"] = back
		if w["slot"] == "top":
			var bones: PackedInt32Array = w["bones"]
			var weights: PackedFloat32Array = w["weights"]
			for i: int in g.index:
				var arm: float = 0.0
				for e: int in range(i * 4, i * 4 + 4):
					if _store.part_of[bones[e]] > 4:
						arm += weights[e]
				if arm < 0.3:
					var a: int = _side(p[i], mid, N)
					low[a] = minf(low[a], p[i].y)
	for w: Dictionary in list:
		if w["slot"] == "bottom":
			var p: PackedVector3Array = w["p"]
			var back: PackedFloat32Array = w["back"]
			for i: int in p.size():
				var a: int = _side(p[i], mid, N)
				var y: float = minf(low[a], minf(low[(a + 1) % N], low[(a + N - 1) % N]))
				back[i] = 0.018 * clampf((p[i].y - y + 0.14) / 0.06, 0.0, 1.0)
			w["back"] = back
	_shoes_under(list)


## A hand is thinner than cloth is woven here: what it lies on, a skirt or a lap, is drawn behind it, from the wrist on, but not a sleeve that covers it.
func _reach() -> void:
	for i: int in _veil.size():
		var hand: float = 0.0
		for k: int in range(i * 4, i * 4 + 4):
			if HANDS.has(_store.bones[k]):
				hand += _store.shares[k] / 65535.0
		if hand > 0.0:
			_veil[i] -= FORE * hand * maxf(0.0, 1.0 - _veil[i] / 0.007)


## Sock and shoe are drawn behind the trousers that fall over them, from their hem up.
func _shoes_under(list: Array[Dictionary]) -> void:
	const M: int = 12
	var legs: Dictionary = {}
	var shoes: Dictionary = {}
	for w: Dictionary in list:
		if w["slot"] == "bottom":
			legs = w
		elif w["slot"] == "shoes":
			shoes = w
	if legs.is_empty() or shoes.is_empty():
		return
	var g: PeopleStore.Garment = legs["garment"]
	var p: PackedVector3Array = legs["p"]
	var q: PackedVector3Array = shoes["p"]
	var back: PackedFloat32Array = shoes["back"]
	var used: Dictionary[int, bool] = {}
	for i: int in g.index:
		used[i] = true
	for s: float in [-1.0, 1.0]:
		var hem: float = 9.0
		for i: int in used:
			if p[i].x * s > 0.0:
				hem = minf(hem, p[i].y)
		var at: PackedInt32Array = PackedInt32Array()
		var mid: Vector3 = Vector3.ZERO
		for i: int in used:
			if p[i].x * s > 0.0 and p[i].y < hem + 0.06:
				at.append(i)
				mid += p[i]
		if at.is_empty():
			continue
		mid /= at.size()
		var low: PackedFloat32Array = PackedFloat32Array()
		low.resize(M)
		low.fill(9.0)
		for i: int in at:
			var a: int = _side(p[i] - Vector3(mid.x, 0.0, 0.0), mid.z, M)
			low[a] = minf(low[a], p[i].y)
		for i: int in q.size():
			if q[i].x * s > 0.0:
				var f: float = (atan2(q[i].x - mid.x, q[i].z - mid.z) / PI + 1.0) * M / 2.0 - 0.5
				var a: float = low[(floori(f) + M) % M]
				var b: float = low[(floori(f) + 1) % M]
				var y: float = b if a > 8.0 else a if b > 8.0 else lerpf(a, b, f - floorf(f))  # evenly round the leg: with a step in it leather goes behind its own lining
				back[i] += 0.015 * clampf((q[i].y - y + 0.008) / 0.02, 0.0, 1.0)
	shoes["back"] = back


static func _side(v: Vector3, mid: float, n: int) -> int:
	return floori((atan2(v.x, v.z - mid) / PI + 1.0) * n / 2.0) % n


var _corner: PackedInt32Array = PackedInt32Array()  # a point of every face of the body


func _shows(cut: PeopleTailor, face: int) -> bool:
	if _corner.is_empty():
		_corner.resize(20000)
		_corner.fill(-1)
		var t: PackedInt32Array = _store.levels["skin_body_0"]
		for i: int in _store.face_of.size():
			if _store.face_of[i] >= 0:
				_corner[_store.face_of[i]] = _store.corner_point[t[i * 3]]
	var v: int = _corner[face]
	return v >= 0 and v * 4 < _store.shares.size() and cut.bares(_p[v], _store.bones, _store.shares, v * 4)


# Under a hem trousers go with both thighs exactly as the top does, so a rising leg cannot push through; below it they are their own again.
func _hem(p: PackedVector3Array, lows: PackedFloat32Array, d: PeopleStore.Garment, bones: PackedInt32Array, weights: PackedFloat32Array) -> void:
	var y0: float = _model.joints[43].y
	var size: float = y0 / 0.84
	var behind: float = _model.joints[43].z
	for i: int in p.size():
		var v: Vector3 = p[i]
		var k: float = smoothstep(lows[i] - 0.13, lows[i] - 0.02, v.y) * (1.0 - smoothstep(y0 - 0.060 * size, y0 + 0.075 * size, v.y))
		if k <= 0.0:
			continue
		var s: float = smoothstep(-0.135 * size, 0.135 * size, v.x)
		var keep: float = (0.8 - 0.38 * smoothstep(behind - 0.045 * size, behind + 0.035 * size, v.z)) * smoothstep(y0 - 0.19 * size, y0 - 0.13 * size, lows[i])
		var sum: Dictionary[int, float] = {27: k * keep, 43: k * (1.0 - keep) * s, 44: k * (1.0 - keep) * (1.0 - s)}
		for e: int in 4:
			var b: int = d.bones[i * 4 + e]
			sum[b] = sum.get(b, 0.0) + d.weights[i * 4 + e] * (1.0 - k)
		var total: float = 0.0
		for e: int in 4:
			var most: int = -1
			for b: int in sum:
				if most < 0 or sum[b] > sum[most]:
					most = b
			bones[i * 4 + e] = most if most >= 0 and sum[most] > 0.0 else 0
			weights[i * 4 + e] = sum[most] if most >= 0 else 0.0
			total += weights[i * 4 + e]
			sum.erase(most)
		for e: int in 4:
			weights[i * 4 + e] /= total


var _seen: PackedByteArray  # corners of the body that some bare face uses at close
var _dark: PackedByteArray  # corners that some hidden face uses
var _bare: PackedByteArray  # for every body face at close


func _hide(hidden: PackedByteArray) -> void:
	_seen = PackedByteArray()
	_seen.resize(_store.corner_point.size())
	var t: PackedInt32Array = _store.levels["skin_body_0"]
	_bare = PackedByteArray()
	_bare.resize(_store.face_of.size())
	var bare: PackedByteArray = PackedByteArray()  # by point: its twins at the seams of the picture go with it
	bare.resize(_p.size())
	var dark: PackedByteArray = bare.duplicate()
	_dark = _seen.duplicate()
	for i: int in _store.face_of.size():
		var f: int = _store.face_of[i]
		if f < 0 or hidden[f] == 0:
			_bare[i] = 1
			bare[_store.corner_point[t[i * 3]]] = 1
			bare[_store.corner_point[t[i * 3 + 1]]] = 1
			bare[_store.corner_point[t[i * 3 + 2]]] = 1
		else:
			dark[_store.corner_point[t[i * 3]]] = 1
			dark[_store.corner_point[t[i * 3 + 1]]] = 1
			dark[_store.corner_point[t[i * 3 + 2]]] = 1
	for v: int in _seen.size():
		_seen[v] = bare[_store.corner_point[v]]
		_dark[v] = dark[_store.corner_point[v]]


# ---- the pieces of a level
func _pieces(level: int, worn: Array[Dictionary]) -> void:
	var face: Array[Dictionary] = []
	var rest: Array[Dictionary] = []
	for name: String in _store.piece_names:
		var t: PackedInt32Array = _store.levels["%s_%d" % [name, level]]
		if t.is_empty():
			continue
		if name == "brow" and _brows >= 0:  # only the hairs this face's brows have
			var kept: PackedInt32Array = PackedInt32Array()
			for i: int in range(0, t.size(), 3):
				var h: int = _store.corner_point[t[i]] - _store.count
				if _store.faces.bytes[_brows + h] > 10 and _store.hair_seed[h] * 255.0 <= _store.faces.bytes[_brows + h]:
					kept.append(t[i])
					kept.append(t[i + 1])
					kept.append(t[i + 2])
			t = kept
		elif name == "skin_body":
			var kept: PackedInt32Array = PackedInt32Array()
			for i: int in range(0, t.size(), 3):
				if (_bare[i / 3] == 1) if level == 0 else (_seen[t[i]] + _seen[t[i + 1]] + _seen[t[i + 2]] >= (1 if level == 1 else 2)):  # from afar a collar has gaps: rather its own inside there than skin
					kept.append(t[i])
					kept.append(t[i + 1])
					kept.append(t[i + 2])
			t = kept
		if not t.is_empty():
			(rest if name == "skin_body" else face).append(_core_piece(name, t, level))
	for w: Dictionary in worn:
		var g: PeopleStore.Garment = w["garment"]
		var t: PackedInt32Array = g.index if level == 0 else g.levels[level - 1]
		var gone: PackedByteArray = w["gone"]
		if not gone.is_empty():
			var kept: PackedInt32Array = PackedInt32Array()
			for i: int in range(0, t.size(), 3):
				if mini(gone[t[i]], mini(gone[t[i + 1]], gone[t[i + 2]])) < (2 if level < 2 else 1):
					kept.append(t[i])
					kept.append(t[i + 1])
					kept.append(t[i + 2])
			t = kept
		var slot: String = w["slot"]
		var piece: Dictionary = _cloth_piece(CLOTH[slot], t, w if w["cut"] == null or level == 0 else _shortened(w, t, level >= 2), level >= 2)
		if level < 2 and _model.laps.has(CLOTH[slot]):
			_out_of_body(PeoplePack.list(piece["arrays"]))
		if level < 2 and (slot == "top" or slot == "bottom" or slot == "full"):
			var arrays: Array = piece["arrays"]
			var use: PackedInt32Array = piece["use"]
			var faces: PackedInt32Array = arrays[Mesh.ARRAY_INDEX]
			var places: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
			var normals: PackedVector3Array = arrays[Mesh.ARRAY_NORMAL]
			_model.cloths[level][CLOTH[slot]] = PeopleCloth.work_out(_store, _model.joints, slot, str(_a.garment(slot)["name"]), w, use, faces, places, normals)
		rest.append(piece)
	if level < 2:
		_model.face_pieces[level] = face
		_model.body_pieces[level] = rest
	else:
		face.append_array(rest)
		_model.crowd_pieces[level - 2] = face


static func _wound(t: PackedInt32Array) -> PackedInt32Array:
	# the graphics engine counts a face the other way round
	for i: int in range(0, t.size(), 3):
		var a: int = t[i + 1]
		t[i + 1] = t[i + 2]
		t[i + 2] = a
	return t


static func _compact(t: PackedInt32Array, count: int, use: PackedInt32Array) -> PackedInt32Array:
	var to: PackedInt32Array = PackedInt32Array()
	to.resize(count)
	to.fill(-1)
	var index: PackedInt32Array = PackedInt32Array()
	index.resize(t.size())
	for i: int in t.size():
		var v: int = t[i]
		if to[v] < 0:
			to[v] = use.size()
			use.append(v)
		index[i] = to[v]
	return _wound(index)


func _core_piece(name: String, t: PackedInt32Array, level: int) -> Dictionary:
	var use: PackedInt32Array = PackedInt32Array()
	var index: PackedInt32Array = _compact(t, _store.corner_point.size(), use)
	var k: int = use.size()
	var p: PackedVector3Array = PackedVector3Array()
	var n: PackedVector3Array = PackedVector3Array()
	var uv: PackedVector2Array = PackedVector2Array()
	var own: PackedVector2Array = PackedVector2Array()
	var bones: PackedInt32Array = PackedInt32Array()
	var weights: PackedFloat32Array = PackedFloat32Array()
	var tangents: PackedFloat32Array = PackedFloat32Array()
	p.resize(k)
	n.resize(k)
	uv.resize(k)
	own.resize(k)
	bones.resize(k * 4)
	weights.resize(k * 4)
	var hairy: bool = HAIRY.has(name)
	var deep: bool = name == "mouth" or name == "teeth"
	var round_face: bool = name == "skin_face" and level >= 2  # few faces under a hard light draw hard lines: seen from afar a face is rounder
	var face_middle: Vector3 = _model.joints[11] + Vector3(0.0, 0.005, -0.055)
	if hairy:
		tangents.resize(k * 4)
	for i: int in k:
		var v: int = use[i]
		var a: int = _store.corner_point[v]
		var u: Vector2 = _store.corner_uv[v]
		p[i] = _p[a]
		n[i] = _n[a]
		if round_face:
			n[i] = _n[a].lerp((_p[a] - face_middle).normalized(), 0.5 * smoothstep(-0.115, -0.045, _p[a].y - _model.joints[11].y)).normalized()  # not down to the neck, where it would show the seam
		uv[i] = Vector2(u.x, 1.0 - u.y)
		var src: int = a if a < _store.count else _store.hair_point[(a - _store.count) * 4]
		for e: int in 4:
			bones[i * 4 + e] = _store.bones[src * 4 + e]
			weights[i * 4 + e] = _store.shares[src * 4 + e] / 65535.0
		if a < _store.count:
			var o: Vector3 = _store.own[a]
			own[i] = Vector2(o.z if deep else o.x, o.y) / 20.0 + Vector2(0.5, 0.5)
		if hairy:
			var h: int = a - _store.count
			var up: bool = u.y < 0.99
			var other: Vector3 = _p[_store.count + clampi(h + 1 if up else h - 1, 0, _store.hairs - 1)]
			var along: Vector3 = (other - _p[a] if up else _p[a] - other).normalized()
			var kept: float = _store.faces.bytes[_brows + h] / 255.0 if _brows >= 0 else 1.0  # the hairs this face's brows have; the others are never drawn
			own[i] = Vector2(_store.hair_width[h] * (0.01 if level == 0 else 0.046), _store.hair_seed[h] / kept if kept > 0.04 else 9.0)  # the shader gives the width, towards the camera
			tangents[i * 4] = along.x
			tangents[i * 4 + 1] = along.y
			tangents[i * 4 + 2] = along.z
			tangents[i * 4 + 3] = 1.0
		elif name == "skin_body" and level >= 1 and _dark[v] == 1:
			p[i] -= n[i] * UNDER[level] * (EDGE if _seen[v] == 1 else 1.0)
	var arrays: Array = []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = p
	arrays[Mesh.ARRAY_NORMAL] = n
	arrays[Mesh.ARRAY_TEX_UV] = uv
	if level < 2 and name != "skin_body":
		arrays[Mesh.ARRAY_TEX_UV2] = own
	if hairy:
		arrays[Mesh.ARRAY_TANGENT] = tangents
	if level < 2 and name.begins_with("skin"):
		arrays[Mesh.ARRAY_COLOR] = _rims(use, name == "skin_face")
	arrays[Mesh.ARRAY_BONES] = bones
	arrays[Mesh.ARRAY_WEIGHTS] = weights
	arrays[Mesh.ARRAY_INDEX] = index
	return {"name": name, "arrays": arrays, "shapes": _shapes(use, arrays, hairy, _model.modes[level]) if level < 2 and name != "skin_body" else []}


# What the cloth shader needs to keep legs inside: the way out of the body, and from which height on they matter.
func _out_of_body(arrays: Array) -> void:
	var p: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	var ways: PackedFloat32Array = PackedFloat32Array()
	var on: PackedVector2Array = arrays[Mesh.ARRAY_TEX_UV2]
	var hip: float = _model.joints[LEGS[0]].y
	var size: float = hip / 0.84
	for i: int in p.size():
		var v: Vector3 = p[i]
		var e: Vector3 = Vector3(v.x, 0.0, v.z - _model.joints[27].z).normalized()
		ways.append_array([e.x, 0.0, e.z, 1.0])
		on[i].x = 1.0 - smoothstep(hip - 0.10 * size, hip + 0.015 * size, v.y)
	arrays[Mesh.ARRAY_TANGENT] = ways
	arrays[Mesh.ARRAY_TEX_UV2] = on


# Red: how near the edge of a lid a point lies, 1 at 1.4 centimetres from the middle of the eye, 0 at 1.8: the wet rim of the lids is coloured by it. Green: how far it steps back behind the clothes over it.
func _rims(use: PackedInt32Array, face: bool) -> PackedColorArray:
	var out: PackedColorArray = PackedColorArray()
	for v: int in use:
		var i: int = _store.corner_point[v]
		var o: Vector3 = _store.own[i] if face else Vector3.ZERO
		var near: float = clampf((1.8 - Vector3(absf(o.x), o.y, o.z).distance_to(Vector3(3.095, 3.62, 8.1))) / 0.4, 0.0, 1.0) if o.z > 8.3 else 0.0
		out.append(Color(near, ((_veil[i] if i < _veil.size() else 0.0) + FORE) / VEIL, 0.0))
	return out


func _cloth_piece(name: String, t: PackedInt32Array, w: Dictionary, coarse: bool) -> Dictionary:
	var g: PeopleStore.Garment = w["garment"]
	var use: PackedInt32Array = PackedInt32Array()
	var index: PackedInt32Array = _compact(t, g.count, use)
	var k: int = use.size()
	var from_p: PackedVector3Array = w["far"] if coarse else w["p"]
	var from_n: PackedVector3Array = w["n"]
	if coarse:  # coarse cloth has lost its linings: light follows what is left
		from_n = PackedVector3Array()
		from_n.resize(g.count)
		for i: int in range(0, t.size(), 3):
			var f: Vector3 = (from_p[t[i + 1]] - from_p[t[i]]).cross(from_p[t[i + 2]] - from_p[t[i]])
			for e: int in 3:
				from_n[g.same[t[i + e]]] += f
	var from_b: PackedInt32Array = w["bones"]
	var from_w: PackedFloat32Array = w["weights"]
	var p: PackedVector3Array = PackedVector3Array()
	var n: PackedVector3Array = PackedVector3Array()
	var uv: PackedVector2Array = PackedVector2Array()
	var bones: PackedInt32Array = PackedInt32Array()
	var weights: PackedFloat32Array = PackedFloat32Array()
	p.resize(k)
	n.resize(k)
	uv.resize(k)
	bones.resize(k * 4)
	weights.resize(k * 4)
	for i: int in k:
		var v: int = use[i]
		p[i] = from_p[v]
		n[i] = from_n[g.same[v]].normalized() if coarse else from_n[v]
		uv[i] = g.uv[v]
		for e: int in 4:
			bones[i * 4 + e] = from_b[v * 4 + e]
			weights[i * 4 + e] = from_w[v * 4 + e]
	var arrays: Array = []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = p
	arrays[Mesh.ARRAY_NORMAL] = n
	arrays[Mesh.ARRAY_TEX_UV] = uv
	if w.has("back"):  # where the legs matter (see _out_of_body), and how far it steps back behind what is worn over it
		var from: PackedFloat32Array = w["back"]
		var on: PackedVector2Array = PackedVector2Array()
		for v: int in use:
			on.append(Vector2(0.0, from[v]))
		arrays[Mesh.ARRAY_TEX_UV2] = on
	arrays[Mesh.ARRAY_BONES] = bones
	arrays[Mesh.ARRAY_WEIGHTS] = weights
	arrays[Mesh.ARRAY_INDEX] = index
	return {"name": name, "arrays": arrays, "shapes": [], "use": use}


# ---- the thirteen expressions
var _move_p: Array[PackedVector3Array] = []
var _move_n: Array[PackedVector3Array] = []


func _with(name: String) -> PackedVector3Array:
	var q: PackedVector3Array = _p.duplicate()
	if name == "blink":
		for e: int in 2:
			for i: int in range(_store.body_points, _store.count):
				q[i] += _shut[e][i]
	else:
		_express(q, name, 1.0)
	if name == "surprise":  # nothing hangs over a wide open eye
		for e: int in 2:
			_express(q, "eyeBlink" + SIDES[e], -maxf(_lids[e], 0.0))
	return q


func _expressions() -> void:
	if not _move_p.is_empty():
		return
	for name: String in FACE:
		var q: PackedVector3Array = _with(name)
		_short_hairs(q)
		var touched: PackedByteArray = PackedByteArray()
		touched.resize(q.size())
		for i: int in range(_store.body_points, q.size()):
			if not q[i].is_equal_approx(_p[i]):
				touched[i] = 1
		var n: PackedVector3Array = PackedVector3Array()
		n.resize(q.size())
		var around: PackedByteArray = PackedByteArray()
		around.resize(q.size())
		var both: Array[PackedInt32Array] = [_store.scan_triangles, _store.inner_triangles]
		for t: PackedInt32Array in both:
			for i: int in range(0, t.size(), 3):
				var a: int = t[i]
				var b: int = t[i + 1]
				var c: int = t[i + 2]
				if touched[a] + touched[b] + touched[c] > 0:
					# the difference this face makes, so faces at rest need no work
					var f: Vector3 = (q[b] - q[a]).cross(q[c] - q[a])
					var g: Vector3 = (_p[b] - _p[a]).cross(_p[c] - _p[a])
					n[a] += f - g
					n[b] += f - g
					n[c] += f - g
					around[a] = 1
					around[b] = 1
					around[c] = 1
		var move: PackedVector3Array = PackedVector3Array()
		move.resize(q.size())
		var turn: PackedVector3Array = PackedVector3Array()
		turn.resize(q.size())
		for i: int in range(_store.body_points, q.size()):
			if touched[i] == 1:
				move[i] = q[i] - _p[i]
			if around[i] == 1:
				turn[i] = (_n[i] * _area(i) + n[i]).normalized() - _n[i]
		for i: int in _store.hairs:
			turn[_store.count + i] = turn[_store.hair_point[i * 4]]
		_move_p.append(move)
		_move_n.append(turn)


var _areas: PackedFloat32Array = PackedFloat32Array()


func _area(i: int) -> float:
	if _areas.is_empty():
		var n: PackedVector3Array = PackedVector3Array()
		n.resize(_p.size())
		_gather(_p, n, _store.scan_triangles)
		var m: PackedVector3Array = PackedVector3Array()
		m.resize(_p.size())
		_gather(_p, m, _store.inner_triangles)
		for j: int in _store.inner_points:
			n[j] = m[j]
		_areas.resize(_p.size())
		for j: int in n.size():
			_areas[j] = n[j].length()
	return _areas[i]


func _shapes(use: PackedInt32Array, base: Array, hairy: bool, modes: int) -> Array[Array]:
	_expressions()
	var from_p: PackedVector3Array = base[Mesh.ARRAY_VERTEX]
	var from_n: PackedVector3Array = base[Mesh.ARRAY_NORMAL]
	var out: Array[Array] = []
	for s: int in FACE.size():
		var p: PackedVector3Array = from_p.duplicate()
		var n: PackedVector3Array = from_n.duplicate()
		var move: PackedVector3Array = _move_p[s]
		var turn: PackedVector3Array = _move_n[s]
		for i: int in use.size():
			var a: int = _store.corner_point[use[i]]
			p[i] += move[a]
			n[i] = (n[i] + turn[a]).normalized()
		var arrays: Array = []
		arrays.resize(3)
		arrays[Mesh.ARRAY_VERTEX] = p
		arrays[Mesh.ARRAY_NORMAL] = n
		if hairy:
			arrays[Mesh.ARRAY_TANGENT] = base[Mesh.ARRAY_TANGENT]
		out.append(arrays)
	var lids: PackedVector2Array = _acted_lids(modes)
	for k: int in modes:  # what actors do; the light turns as it does on the neutral head
		var p: PackedVector3Array = from_p.duplicate()
		var n: PackedVector3Array = from_n.duplicate()
		var move: PackedVector3Array = _store.act_moves[k]
		var turn: PackedVector3Array = _store.act_turns[k]
		for i: int in use.size():
			var a: int = _store.corner_point[use[i]]
			if a < _store.count:
				p[i] += move[a - _store.body_points] * _head_scale + _more[0][a] * lids[k].x + _more[1][a] * lids[k].y
				n[i] = (n[i] + turn[a - _store.body_points]).normalized()
			else:
				var h: int = (a - _store.count) * 4
				var way: Vector3 = Vector3.ZERO
				for e: int in 4:
					var j: int = _store.hair_point[h + e]
					way += (move[j - _store.body_points] * _head_scale + _more[0][j] * lids[k].x + _more[1][j] * lids[k].y) * _store.hair_share[h + e]
				p[i] += way
				n[i] = (n[i] + turn[_store.hair_point[h] - _store.body_points]).normalized()
		var arrays: Array = []
		arrays.resize(3)
		arrays[Mesh.ARRAY_VERTEX] = p
		arrays[Mesh.ARRAY_NORMAL] = n
		if hairy:
			arrays[Mesh.ARRAY_TANGENT] = base[Mesh.ARRAY_TANGENT]
		out.append(arrays)
	return out


# How far each mode of the actors closes the left lid and the right one.
func _acted_lids(modes: int) -> PackedVector2Array:
	var out: PackedVector2Array = PackedVector2Array()
	if modes == 0:
		return out
	var d: PeoplePack = _store.pack("library/acting")
	var names: PackedStringArray = d.names("names")
	var basis: PackedByteArray = d.bytes
	var wide: int = str(PeoplePack.map(PeoplePack.map(d.head["arrays"])["basis"])["kind"]).right(1).to_int()
	var reach: PackedFloat32Array = _store.pack("library/levels").numbers("act_reach")
	for k: int in modes:
		var v: Vector2 = Vector2.ZERO
		for e: int in 2:
			var o: int = d.at("basis") + (k * names.size() + names.find("eyeBlink" + SIDES[e])) * wide
			v[e] = (basis.decode_s16(o) if wide == 2 else basis.decode_s8(o)) * d.number("basis_step") * reach[k]
		out.append(v)
	return out


# ---- strand hair: the guides at rest, as hair.js lays them
func _hair(worn: Array[Dictionary]) -> void:
	var style: String = _a.text("hair.style")
	if style == "none" or style == "":
		return
	style = _store.hair_file(style, _a.text("hair.part"), _a.number("hair.fringe"))
	var cut: PeoplePack = _store.haircut(style)
	var roots: PeoplePack = _store.roots
	var g: PackedVector3Array = _store.guides(style, "base")
	var sets: PackedStringArray = cut.names("sets")
	var part: String = _a.text("hair.part")
	var base: PackedVector3Array = g
	var side: int = 0
	if part != "" and sets.has(part):
		g = _store.guides(style, part)
		side = sets.find(part)
	var q: PackedVector3Array = g.duplicate()
	var volume: float = clampf((_a.number("hair.volume") - 1.0) / 0.8, -1.0, 1.6)
	if volume != 0.0 and sets.has("full"):
		var full: PackedVector3Array = _store.guides(style, "full")
		for i: int in q.size():
			q[i] += (full[i] - base[i]) * volume
	var r: PackedVector3Array = _warp(cut, q)
	var tied: PeoplePack = cut if cut.has("guide_point") else roots
	var points: PackedInt32Array = tied.ints("guide_point")
	var shares: PackedFloat32Array = tied.floats("guide_share")
	var length: float = _a.number("hair.length")
	var long: float = maxf(1.0, length)
	var cuts: Variant = _a.value("hair.cuts")
	var look: Dictionary = cut.head["style"]
	var bound: bool = ["tie", "bun"].has(look.get("kind", ""))
	var h: PersonModel.Hair = PersonModel.Hair.new()
	h.rest.resize(q.size() * 4)
	h.room.resize(q.size() * 4)
	h.fits = _fits()
	if cut.has("shape"):
		h.cut = style
		h.flip = -1.0 if _store.is_turned(_a.text("hair.style"), part) else 1.0
	var tags: PackedByteArray = PackedByteArray()
	tags.resize(640 * 2)
	var seg: PackedFloat32Array = PackedFloat32Array()
	seg.resize(q.size())
	var lefts: PackedFloat32Array = PackedFloat32Array()
	lefts.resize(640)
	var made: Dictionary = cut.head["style"]
	var firm: float = str(made["firm"]).to_float()
	var grow: Variant = _a.value("hair.grow")
	var tie: Variant = _a.value("hair.tie")
	var knots: PackedFloat32Array = PackedFloat32Array()
	knots.resize(640)
	var texels: PackedFloat32Array = PackedFloat32Array()
	texels.resize(q.size() * 4)
	var groups: int = cut.at("group") + side * 640
	var plain: PackedVector3Array = PackedVector3Array()  # the cut without what was combed: the strands beside each guide were measured there
	plain.resize(q.size())
	var by_hand: Dictionary = {}
	var combed: Variant = _a.value("hair.combed")
	if combed is Dictionary:
		by_hand = combed
	for i: int in 640:
		var o: int = i * 20
		var root: Vector3 = Vector3.ZERO
		for t: int in 3:
			root += _p[points[i * 3 + t]] * shares[i * 3 + t]
		var move: Vector3 = root - r[o]
		var last: Vector3 = r[o]
		for j: int in 20:
			r[o + j] += move * exp(-j * 0.5)
		last = r[o]
		var total: float = 0.0
		var longer: float = long
		if grow is Dictionary:
			var by_lock: Dictionary = grow
			longer *= PeoplePack.number_of(by_lock.get(str(i), 1.0))
		for j: int in range(1, 20):
			var l: float = q[o + j].distance_to(q[o + j - 1]) * _scale * longer
			var here: Vector3 = r[o + j]
			r[o + j] = r[o + j - 1] + (here - last).normalized() * l
			last = here
			h.rest[(o + j) * 4 + 3] = l
			seg[o + j] = l
			total += l
		h.room[o * 4 + 1] = total / _scale
		for j: int in 20:
			plain[o + j] = r[o + j]
		if by_hand.has(str(i)):  # what was combed by hand lies as it was combed, seen from its root
			var v: Array = by_hand[str(i)]
			for j: int in range(1, 20):
				r[o + j] = r[o] + Vector3(PeoplePack.number_of(v[j * 3]), PeoplePack.number_of(v[j * 3 + 1]), PeoplePack.number_of(v[j * 3 + 2])) * (0.1 * _scale * longer)
		if h.flip < 0.0:
			for j: int in 20:
				r[o + j].x = -r[o + j].x
				plain[o + j].x = -plain[o + j].x
		var left: float = minf(length, 1.0)
		if cuts is Dictionary:
			var by: Dictionary = cuts
			left *= str(by.get(str(i), 1.0)).to_float()
		lefts[i] = left
		tags[i * 2] = cut.bytes[groups + i]
		tags[i * 2 + 1] = int(clampf(left, 0.0, 1.0) * 255.0)
	if tie is Dictionary:
		var how: Dictionary = tie
		knots = PeopleTie.tie(_store, r, seg, h.fits, how, lefts)
	for i: int in 640:
		var o: int = i * 20
		# the root lies on this very skin, whatever the neutral grid says there: what it is wrong by is taken off along the way
		var on_way: float = 0.0
		var lies: float = 1.0
		var wrong: float = clampf(_store.skin_distance(r[o], h.fits, 0).w, -0.006, 0.006)
		for j: int in 20:
			var p: Vector3 = r[o + j]
			var room: float = 0.012
			var less: float = wrong * exp(-j * 0.25)
			if j > 0 and not by_hand.has(str(i)):
				for turn: int in 3:
					for c: int in 2:
						var d: Vector4 = _store.skin_distance(p, h.fits, c)
						var gap: float = 0.0018 - d.w + (less if c == 0 else 0.0)
						if gap > 0.0:
							p += Vector3(d.x, d.y, d.z) * gap
			var free: float = minf(_store.skin_distance(p, h.fits, 0).w - maxf(0.0, wrong), _store.skin_distance(p, h.fits, 1).w)
			room = minf(room, free)
			var e: int = (o + j) * 4
			on_way += h.rest[e + 3]
			h.rest[e] = p.x
			h.rest[e + 1] = p.y
			h.rest[e + 2] = p.z
			h.room[e] = clampf(room, 0.0, 0.012) * 0.85
			# what lies on the head stays there; the rest swings
			var on_head: float = 1.0 if bound else smoothstep(4.0, 10.0, (p.y - h.fits[1].y) / h.fits[0].y)
			lies = minf(lies, (1.0 if j / 19.0 <= knots[i] else 0.0) if knots[i] > 0.0 else (1.0 - smoothstep(0.014, 0.030, free)) * on_head) if j > 0 else 1.0
			h.room[e + 2] = 1.0 if j < 2 or lies > 0.5 and (bound or knots[i] > 0.0) else 0.0
			texels[e] = p.x
			texels[e + 1] = p.y
			texels[e + 2] = p.z
			texels[e + 3] = clampf(free, 0.0, minf(0.024, 0.55 * on_way))  # the height over the skin
		if not by_hand.has(str(i)):
			_unkink(h.rest, texels, r, o)
		for turn: int in 3:  # evened along the guide: the strands fill what lies below it
			var was: float = texels[o * 4 + 3]
			for j: int in range(1, 19):
				var e: int = (o + j) * 4 + 3
				var now: float = texels[e]
				texels[e] = (was + 2.0 * now + texels[e + 4]) / 4.0
				was = now
		h.room[(o + 1) * 4 + 1] = 1.0 if bound else 0.0
		h.room[(o + 2) * 4 + 1] = 1.0 if str(made["width"]).to_float() > 3.0 else 0.0
		h.room[(o + 3) * 4 + 1] = 1.0 if by_hand.has(str(i)) else 0.0
		var grown: Dictionary[int, float] = {}  # the three points of skin it stands between, each with its bones: with those of one alone it stood a millimetre over the skin, or under it
		for t: int in 12:
			var of: int = points[i * 3 + t / 4] * 4 + t % 4
			grown[_store.bones[of]] = grown.get(_store.bones[of], 0.0) + shares[i * 3 + t / 4] * _store.shares[of] / 65535.0
		var most: Array[int] = grown.keys()
		most.sort_custom(func(a: int, b: int) -> bool: return grown[a] > grown[b])
		for e: int in mini(4, most.size()):
			h.room[(o + 5 + e) * 4 + 1] = most[e] + minf(grown[most[e]], 0.9999)
		texels[o * 4 + 3] = h.room[o * 4 + 1]
		if h.cut != "hair":
			texels[(o + 2) * 4 + 3] = knots[i]
	h.picture = Image.create_from_data(20, 640, false, Image.FORMAT_RGBAF, texels.to_byte_array())
	if not by_hand.is_empty():
		for id: String in by_hand:
			for j: int in 20:
				var e: int = (id.to_int() * 20 + j) * 4
				texels[e] = plain[id.to_int() * 20 + j].x
				texels[e + 1] = plain[id.to_int() * 20 + j].y
				texels[e + 2] = plain[id.to_int() * 20 + j].z
		h.plain = Image.create_from_data(20, 640, false, Image.FORMAT_RGBAF, texels.to_byte_array())
	h.tags = Image.create_from_data(1, 640, false, Image.FORMAT_RG8, tags)
	h.style = cut.head["style"]
	var sizes: PackedFloat32Array = PackedFloat32Array()
	for i: int in 640:
		sizes.append(h.room[i * 80 + 1])
	sizes.sort()
	h.reach = sizes[576]
	h.tail_from = cut.number("tail_from")
	h.middle = _model.joints[11] + Vector3(0.0, 0.055, 0.01)
	if _model.close:
		var bare: PackedVector3Array = PackedVector3Array()
		var group: PackedByteArray = PackedByteArray()
		for i: int in q.size():
			bare.append(Vector3(h.rest[i * 4], h.rest[i * 4 + 1], h.rest[i * 4 + 2]))
		for i: int in 640:
			group.append(tags[i * 2])
		h.kin = PeopleTie.neighbours(bare, group)
		h.swings = firm < 0.4 and sizes[639] > 9.0
		h.solid = PeopleWorn.gather(_store, _p, _n, _model.joints, _head_scale, worn)
	_model.hair = h
	if not _model.close:
		_model.far_cut = style
		_cards(cut, h.flip)


# What had to come out of the skin takes its neighbours along: a lock has no kinks. The same as in hair.js.
static func _unkink(rest: PackedFloat32Array, texels: PackedFloat32Array, bare: PackedVector3Array, o: int) -> void:
	var m: PackedVector3Array = PackedVector3Array()
	var most: float = 0.0
	for j: int in 20:
		var e: int = (o + j) * 4
		m.append(Vector3(rest[e], rest[e + 1], rest[e + 2]) - bare[o + j])
		most = maxf(most, m[j].length())
	if most < 5e-4:
		return
	for turn: int in 6:
		var was: Vector3 = m[0]
		for j: int in range(1, 19):
			var now: Vector3 = m[j]
			for e: int in 3:
				var beside: float = (was[e] + m[j + 1][e]) / 2.0
				m[j][e] = beside if absf(beside) > absf(now[e]) else (beside * 2.0 + 6.0 * now[e]) / 8.0
			was = now
	for j: int in range(1, 20):
		var p: Vector3 = bare[o + j] + m[j]
		for e: int in 3:
			rest[(o + j) * 4 + e] = p[e]
			texels[(o + j) * 4 + e] = p[e]


# How this person's head and shoulders differ from the neutral ones, as one smooth bend of space: neighbours stay neighbours.
func _warp(cut: PeoplePack, q: PackedVector3Array, tie_name: String = "tie", share_name: String = "tie_share") -> PackedVector3Array:
	var anchor: PackedInt32Array = cut.ints("anchor")
	var rows: Array[PackedFloat64Array] = []
	for i: int in 10:
		var row: PackedFloat64Array = PackedFloat64Array()
		row.resize(13)
		row[i] = 1e-3
		rows.append(row)
	for o: int in anchor:
		var own: Vector3 = _store.own[o]
		var f: PackedFloat64Array = _terms(own)
		var off: Vector3 = _p[o] - own * _scale
		var w: float = 1.0 if own.y > -4.0 else 0.35
		for i: int in 10:
			for j: int in 10:
				rows[i][j] += w * f[i] * f[j]
			for e: int in 3:
				rows[i][10 + e] += w * f[i] * off[e]
	for i: int in 10:
		var best: int = i
		for j: int in range(i + 1, 10):
			if absf(rows[j][i]) > absf(rows[best][i]):
				best = j
		var swap: PackedFloat64Array = rows[i]
		rows[i] = rows[best]
		rows[best] = swap
		for j: int in 10:
			if j != i:
				var by: float = rows[j][i] / rows[i][i]
				for c: int in range(i, 13):
					rows[j][c] -= by * rows[i][c]
	var by_term: PackedVector3Array = PackedVector3Array()
	for i: int in 10:
		by_term.append(Vector3(rows[i][10], rows[i][11], rows[i][12]) / rows[i][i])
	# what the bend leaves over at each place goes along with the hair near it
	var left: PackedVector3Array = PackedVector3Array()
	for o: int in anchor:
		var f: PackedFloat64Array = _terms(_store.own[o])
		var v: Vector3 = _p[o] - _store.own[o] * _scale
		for t: int in 10:
			v -= by_term[t] * f[t]
		left.append(v)
	var tie: PackedInt32Array = cut.small(tie_name)
	var share: int = cut.at(share_name)
	var many: int = tie.size() / q.size()
	var out: PackedVector3Array = PackedVector3Array()
	out.resize(q.size())
	for i: int in q.size():
		var f: PackedFloat64Array = _terms(q[i])
		var v: Vector3 = q[i] * _scale
		for t: int in 10:
			v += by_term[t] * f[t]
		for t: int in range(i * many, (i + 1) * many):
			if cut.bytes[share + t] > 0:
				v += left[tie[t]] * (cut.bytes[share + t] / 255.0)
		out[i] = v
	return out


static func _terms(p: Vector3) -> PackedFloat64Array:
	var x: float = p.x * 0.1
	var y: float = p.y * 0.1 - 0.5
	var z: float = p.z * 0.1
	return [1.0, x, y, z, x * x, y * y, z * z, x * y, y * z, z * x]


# This person's head, chest and neck as a stretch of the neutral ones, axis by axis: scale and shift.
func _fits() -> PackedVector3Array:
	var out: PackedVector3Array = PackedVector3Array()
	for part: int in 3:
		var from: int = 0 if part == 1 else _store.body_points
		var to: int = _store.body_points if part == 1 else _store.body_points + 11144
		var low: float = PackedFloat32Array([-8.0, -45.0, -12.0])[part]
		var high: float = PackedFloat32Array([20.0, -15.0, -3.0])[part]
		var front: float = 1.0 if part == 2 else 99.0
		var n: float = 0.0
		var sx: Vector3 = Vector3.ZERO
		var sy: Vector3 = Vector3.ZERO
		var xx: Vector3 = Vector3.ZERO
		var xy: Vector3 = Vector3.ZERO
		for i: int in range(from, to):
			var a: Vector3 = _store.own[i]
			if a.y < low or a.y > high or absf(a.x) > 24.0 or a.z > front:
				continue
			var b: Vector3 = _p[i]
			n += 1.0
			sx += a
			sy += b
			xx += a * a
			xy += a * b
		var k: Vector3 = (xy * n - sx * sy) / (xx * n - sx * sx)
		out.append(k)
		out.append((sy - k * sx) / n)
	return out


# Flat locks along some of the guides, for the distance.
# A shorter cut has a shorter fringe: over the forehead the skin of hair is drawn up to where the strands now end. Centimetres, as the hull was made.
static func _trimmed(p: PackedVector3Array, longest: float) -> PackedVector3Array:
	if longest < 0.97:
		for i: int in p.size():
			var on: float = smoothstep(4.0, 7.0, p[i].z) * smoothstep(2.0, 4.0, p[i].y) * (1.0 - longest)
			var up: float = maxf(11.0 - p[i].y, 0.0) * on
			p[i] += Vector3(0.0, up, -0.22 * up)
	return p


func _cards(cut: PeoplePack, flip: float) -> void:
	# the hair as one skin (studio/generator/hair_hull.py), bent onto this head; where it is open and how it shines people_crowd.gdshader reads from the strands, by its place at rest
	_model.far_flip = flip
	var longest: float = clampf(_a.number("hair.length"), 0.05, 1.0)
	var neck: float = _model.joints[26].y
	for level: int in 2:
		var name: String = "_%d" % (level + 2)
		var bare: PackedVector3Array = cut.vectors("hull" + name)
		var p: PackedVector3Array = _warp(cut, _trimmed(bare.duplicate(), longest), "hull_tie" + name, "hull_share" + name)
		var u: PackedFloat32Array = cut.floats("hull_uv" + name)
		var index: PackedInt32Array = PackedInt32Array()
		var all: PackedInt32Array = cut.ints("hull_index" + name)
		for i: int in range(0, all.size(), 3):  # what is cut off is not there
			if longest >= 0.97 or minf(u[all[i] * 2 + 1], minf(u[all[i + 1] * 2 + 1], u[all[i + 2] * 2 + 1])) < longest * 0.97:
				index.append_array([all[i], all[i + 1], all[i + 2]])
		var uv: PackedVector2Array = PackedVector2Array()
		var rest: PackedFloat32Array = PackedFloat32Array()
		var bones: PackedInt32Array = PackedInt32Array()
		var weights: PackedFloat32Array = PackedFloat32Array()
		var n: PackedVector3Array = PackedVector3Array()
		n.resize(p.size())
		if flip < 0.0:
			for i: int in p.size():
				p[i].x = -p[i].x
			for i: int in range(0, index.size(), 3):
				var was: int = index[i]
				index[i] = index[i + 1]
				index[i + 1] = was
		for i: int in range(0, index.size(), 3):
			var o: Vector3 = (p[index[i + 1]] - p[index[i]]).cross(p[index[i + 2]] - p[index[i]])
			for e: int in 3:
				n[index[i + e]] += o
		for i: int in p.size():
			n[i] = n[i].normalized()
			p[i] += n[i] * 0.016 * smoothstep(neck + 0.01, neck - 0.07, p[i].y)  # it lies on the clothes, not in them
			uv.append(Vector2(0.5, 0.5))
			rest.append_array([bare[i].x, bare[i].y, bare[i].z, u[i * 2 + 1]])
			var low: float = smoothstep(neck + 0.02, neck - 0.10, p[i].y) * 0.65
			bones.append_array([11, 42, 0, 0])
			weights.append_array([1.0 - low, low, 0.0, 0.0])
		var arrays: Array = []
		arrays.resize(Mesh.ARRAY_MAX)
		arrays[Mesh.ARRAY_VERTEX] = p
		arrays[Mesh.ARRAY_NORMAL] = n
		arrays[Mesh.ARRAY_TEX_UV] = uv
		arrays[Mesh.ARRAY_BONES] = bones
		arrays[Mesh.ARRAY_WEIGHTS] = weights
		arrays[Mesh.ARRAY_INDEX] = _wound(index)
		_model.crowd_pieces[level].append({"name": "hair_cards", "arrays": arrays, "shapes": [], "rest": rest})


static func _column(low_hair: PackedFloat32Array, x: float) -> float:
	var at: float = clampf((x / 0.9 + 1.0) * 4.0, 0.0, 8.0)
	var i: int = mini(int(at), 7)
	return lerpf(low_hair[i], low_hair[i + 1], at - i)


func _beard() -> void:
	var style: String = _a.text("beard.style")
	if style == "none" or style == "":
		return
	var d: PeoplePack = _store.beard
	var which: int = d.names("sets").find(style)
	if which < 0:
		return
	var count: int = int(d.number("count"))
	var step: float = d.number("step")
	var long: float = _a.number("beard.length")
	var points: PackedInt32Array = d.ints("guide_point")
	var shares: PackedFloat32Array = d.floats("guide_share")
	var texels: PackedFloat32Array = PackedFloat32Array()
	texels.resize(count * 80)
	var high: int = d.at("high") + which * count * 20
	var high_step: float = d.number("high_step") * _scale
	var o: int = d.at("guides") + which * count * 120
	var tags: PackedByteArray = PackedByteArray()
	var b: PersonModel.Hair = PersonModel.Hair.new()
	b.root_moves.resize(FACE.size() * count)
	var faces: Array[PackedVector3Array] = []
	for name: String in FACE:
		faces.append(_with(name))
	for g: int in count:
		var root: Vector3 = Vector3.ZERO
		for t: int in 3:
			root += _p[points[g * 3 + t]] * shares[g * 3 + t]
			for s: int in FACE.size():
				b.root_moves[s * count + g] += (faces[s][points[g * 3 + t]] - _p[points[g * 3 + t]]) * shares[g * 3 + t]
		var first: Vector3 = Vector3(d.bytes.decode_s16(o), d.bytes.decode_s16(o + 2), d.bytes.decode_s16(o + 4))
		var last: Vector3 = Vector3.ZERO
		var total: float = 0.0
		for j: int in 20:
			var v: Vector3 = (Vector3(d.bytes.decode_s16(o), d.bytes.decode_s16(o + 2), d.bytes.decode_s16(o + 4)) - first) * step * long
			total += v.distance_to(last)
			last = v
			o += 6
			var e: int = (g * 20 + j) * 4
			texels[e] = root.x + v.x * _scale
			texels[e + 1] = root.y + v.y * _scale
			texels[e + 2] = root.z + v.z * _scale
			texels[e + 3] = d.bytes[high + g * 20 + j] * high_step
		texels[g * 80 + 3] = total
		tags.append(2)
		tags.append(255)
	for k: int in _model.modes[0]:
		var move: PackedVector3Array = PackedVector3Array()
		move.resize(count)
		var most: float = 0.0
		for g: int in count:
			for t: int in 3:
				move[g] += _store.act_moves[k][points[g * 3 + t] - _store.body_points] * (shares[g * 3 + t] * _head_scale)
			most = maxf(most, move[g].length_squared())
		if most > 0.0004 * 0.0004:
			b.acted.append(k)
			b.act_moves.append_array(move)
	b.picture = Image.create_from_data(20, count, false, Image.FORMAT_RGBAF, texels.to_byte_array())
	b.tags = Image.create_from_data(1, count, false, Image.FORMAT_RG8, tags)
	b.cut = "beard"
	b.middle = _model.joints[11] + Vector3(0.0, 0.055, 0.01)
	_model.beard = b


## The top seen as a drum round the hips: how far out its cloth hangs, by height and direction.
class Drum:
	const H: int = 48
	const A: int = 96
	var lows: PackedFloat32Array = PackedFloat32Array()  # how low the hem hangs over each point pushed
	var _r: PackedFloat32Array = PackedFloat32Array()
	var _hem: PackedFloat32Array = PackedFloat32Array()
	var _low: float
	var _high: float
	var _x: float
	var _z: float

	var _most: bool  # how far out a skirt goes, and not the inner side of a top

	func _init(p: PackedVector3Array, index: PackedInt32Array, pelvis: Vector3, most: bool = false) -> void:
		_most = most
		_low = pelvis.y - 0.75
		_high = pelvis.y + 0.16
		_x = pelvis.x
		_z = pelvis.z + 0.01
		_r.resize(H * A)
		_hem.resize(A)
		_hem.fill(9.0)
		for v: Vector3 in p:
			_put(v)
		for i: int in index.size():  # along the edges of its faces too: a plain front has few points
			var j: int = index[i - 2 if i % 3 == 2 else i + 1]
			if index[i] < j:
				for t: float in [0.25, 0.5, 0.75]:
					_put(p[index[i]].lerp(p[j], t))
		for turn: int in 40:
			var left: int = 0
			var q: PackedFloat32Array = _r.duplicate()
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
						_r[h * A + a] = s / k
					else:
						left += 1
			if left == 0:
				break

	func _put(v: Vector3) -> void:
		if v.y > _high or v.y < _low:
			return
		var d: Vector2 = Vector2(v.x - _x, v.z - _z)
		var r: float = d.length()
		if r > 0.45:
			return
		var a: int = int((atan2(d.x, d.y) / PI + 1.0) * A / 2.0) % A
		var h: int = mini(H - 1, int((v.y - _low) / (_high - _low) * H))
		var was: float = _r[h * A + a]
		_r[h * A + a] = r if was == 0.0 else maxf(was, r) if _most else minf(was, r)  # the inner side of its folds: nothing may stand out between them
		for k: int in range(-3, 4):  # wider than the gaps between the points of a hem
			var b: int = (a + k + A) % A
			_hem[b] = minf(_hem[b], v.y)

	## Pushes a bottom beneath the top; says which points nobody can see.
	func push(p: PackedVector3Array, room: float, off: PackedVector3Array, skirt: bool, lap: float) -> PackedByteArray:
		var gone: PackedByteArray = PackedByteArray()
		gone.resize(p.size())
		lows.resize(p.size())
		var way: float = 0.42 if skirt else 0.30 if room > 0.012 else 0.16
		for i: int in p.size():
			var v: Vector3 = p[i]
			var d: Vector2 = Vector2(v.x - _x, v.z - _z)
			var r: float = d.length()
			var f: float = (atan2(d.x, d.y) / PI + 1.0) * A / 2.0 - 0.5
			var a: int = (floori(f) + A) % A
			var b: int = (a + 1) % A
			var k: float = f - floorf(f)
			var low: float = _hem[a] * (1.0 - k) + _hem[b] * k
			lows[i] = low
			if v.y > low + (0.045 if skirt else 0.035):
				gone[i] = 2 if v.y > maxf(low + (0.045 if skirt else 0.10), lap) else 1  # near, all of it stays from the hip joint down: a hem rises on a lap
			var e: float = clampf((v.y - low + way + 0.005) / way, 0.0, 1.0)
			if e <= 0.0 or v.y > _high:
				continue
			var h: float = clampf((maxf(v.y, low) - _low) / (_high - _low) * H - 0.5, 0.0, H - 1.001)
			var h0: int = int(h)
			var t: float = h - h0
			var m: float = (_r[h0 * A + a] * (1.0 - k) + _r[h0 * A + b] * k) * (1.0 - t) + (_r[(h0 + 1) * A + a] * (1.0 - k) + _r[(h0 + 1) * A + b] * k) * t - room
			if r > m:
				var q: float = 1.0 + (m / r - 1.0) * e * e * (3.0 - 2.0 * e)
				q = maxf(q, 1.0 - maxf(0.0, Vector2(off[i].x, off[i].z).length() - 0.003) / r)  # it gives up its room, never the body's
				p[i] = Vector3(_x + d.x * q, v.y, _z + d.y * q)
		return gone

	## The place of a top's point so that this skirt has room beneath it.
	func outside(v: Vector3, cover: Drum) -> Vector3:
		var d: Vector2 = Vector2(v.x - _x, v.z - _z)
		var r: float = d.length()
		var f: float = (atan2(d.x, d.y) / PI + 1.0) * A / 2.0 - 0.5
		var a: int = (floori(f) + A) % A
		var e: float = clampf((lerpf(cover._hem[a], cover._hem[(a + 1) % A], f - floorf(f)) + 0.15 - v.y) / 0.11, 0.0, 1.0)
		if e <= 0.0 or v.y > _high:
			return v
		var h0: int = int(clampf((v.y - _low) / (_high - _low) * H - 0.5, 0.0, H - 1.001))
		var m: float = 0.0
		for o: int in range(-1, 3):
			m = maxf(m, maxf(_r[h0 * A + (a + o + A) % A], _r[(h0 + 1) * A + (a + o + A) % A]))
		m += 0.006
		if r >= m:
			return v
		d *= 1.0 + (m / r - 1.0) * e * e * (3.0 - 2.0 * e)
		return Vector3(_x + d.x, v.y, _z + d.y)

	## For the coarse levels: what lies under the hem is folded down to it, well inside, so big flat faces cannot cut through the top.
	func tucked(p: PackedVector3Array) -> PackedVector3Array:
		var out: PackedVector3Array = p.duplicate()
		for i: int in p.size():
			var v: Vector3 = p[i]
			var low: float = lows[i]
			var e: float = clampf((v.y - low + 0.05) / 0.05, 0.0, 1.0)
			if e <= 0.0:
				continue
			var d: Vector2 = Vector2(v.x - _x, v.z - _z)
			var f: float = (atan2(d.x, d.y) / PI + 1.0) * A / 2.0 - 0.5
			var a: int = (floori(f) + A) % A
			var h: int = int(clampf((low - _low) / (_high - _low) * H, 0.0, H - 1.0))
			var m: float = lerpf(_r[h * A + a], _r[h * A + (a + 1) % A], f - floorf(f)) - 0.030
			if d.length() > m:
				d *= 1.0 + (m / d.length() - 1.0) * e
			out[i] = Vector3(_x + d.x, minf(v.y, low + 0.02), _z + d.y)
		return out
