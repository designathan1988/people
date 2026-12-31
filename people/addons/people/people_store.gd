@warning_ignore_start("integer_division", "return_value_discarded")
class_name PeopleStore
extends RefCounted
## The library's data in memory, once each, for every worker that composes a person.


class Garment:
	var count: int
	var index: PackedInt32Array
	var levels: Array[PackedInt32Array] = []
	var uv: PackedVector2Array
	var tie: PackedInt32Array
	var tie_share: PackedFloat32Array
	var bones: PackedInt32Array
	var weights: PackedFloat32Array
	var same: PackedInt32Array  # the first point that shares each point's place: seams of the picture are none of the cloth
	var hides: PackedInt32Array
	var lies: PackedInt32Array  # laced shoes: the point of the leather each point of a lace lies on, itself for the rest
	var look: Dictionary
	var slot: String
	var metres: float
	var fits: Dictionary[String, PackedVector3Array] = {}
	var veil: PackedInt32Array = PackedInt32Array()  # how far the skin at each point of the body steps back behind it, in quarters of a millimetre: what lies beneath cloth is never drawn before it
	var layer: PackedInt32Array = PackedInt32Array()  # the same for shirt and tie of a jacket behind the jacket
	var sewn: PackedInt32Array = PackedInt32Array()  # rows of four points: one of a button or a strip, and the three corners of the face it is sewn to
	var stands: PackedInt32Array = PackedInt32Array()  # how far a shoe stands off the foot at each point of the solid, quarters of a millimetre

	func fit(which: String) -> PackedVector3Array:
		return fits[cut_for(which)]


	## The cut somebody of this kind gets: their own, or the nearest there is.
	func cut_for(which: String) -> String:
		if fits.has(which):
			return which
		var next: Dictionary[String, String] = {"g": "f", "b": "m", "f": "m", "m": "f"}
		var other: String = next[which]
		return other if fits.has(other) else str(fits.keys()[0])


	## The same garment cut shorter: what the cut changed, and the faces it left.
	func recut(new: Dictionary, cut: PeopleTailor) -> Garment:
		var g: Garment = Garment.new()
		for q: Dictionary in get_property_list():
			if PeoplePack.count_of(q["usage"]) & PROPERTY_USAGE_SCRIPT_VARIABLE:
				g.set(str(q["name"]), get(str(q["name"])))
		g.uv = new["uv"]
		g.bones = new["bones"]
		g.weights = new["weights"]
		if cut != null:
			g.index = cut.kept(index)
			g.levels = levels.duplicate()
			for i: int in levels.size():
				g.levels[i] = cut.kept(levels[i])
		return g


const INNER: PackedStringArray = ["mouth", "teeth", "eye", "cornea", "tear"]

var folder: String
var core: PeoplePack
var faces: PeoplePack
var roots: PeoplePack
var beard: PeoplePack
var paint: PeoplePack
var acting: PeopleActing  # null when the library holds no acting.people
var act_moves: Array[PackedVector3Array] = []  # for each mode what it does to the scan's points, metres of the neutral head
var act_turns: Array[PackedVector3Array] = []  # and to their light
var act_modes: PackedInt32Array = PackedInt32Array([0, 0])  # how many of them close and near show
var body_points: int
var count: int
var scan: int
var hairs: int
var scan_scale: float
var give: PackedFloat32Array
var own: PackedVector3Array
var bones: PackedInt32Array
var shares: PackedInt32Array
var corner_point: PackedInt32Array
var corner_uv: PackedVector2Array
var face_of: PackedInt32Array
var expressions: PackedStringArray
var expression_step: float
var expression_at: PackedInt32Array
var expression_point: PackedInt32Array
var eye_from: PackedInt32Array = PackedInt32Array()  # of the left and the right: the points of ball and cornea, of the iris' rim, round the ball's middle, and of the edges of the lids
var eye_to: PackedInt32Array = PackedInt32Array()
var eye_ring: Array[PackedInt32Array] = []
var eye_belt: Array[PackedInt32Array] = []
var eye_front: Array[PackedInt32Array] = []
var eye_back: Array[PackedInt32Array] = []
var lid_up: Array[PackedInt32Array] = []
var lid_low: Array[PackedInt32Array] = []
var expression_move: int
var hair_point: PackedInt32Array
var hair_share: PackedFloat32Array
var hair_offset: PackedVector3Array
var hair_width: PackedFloat32Array
var hair_seed: PackedFloat32Array
var skin_triangles: PackedInt32Array
var solid: PackedInt32Array  # the body as clothes feel it (studio/generator/solid.py): its points,
var solid_part: PackedInt32Array  # the part each belongs to: 0 the trunk, 1 to 4 the legs, 5 to 8 the arms, 9 the head,
var solid_faces: PackedInt32Array
var solid_ring: PackedInt32Array = PackedInt32Array()  # the other two corners of every face round each point, -1 after the last,
var solid_ring_from: PackedInt32Array = PackedInt32Array()  # and where they begin
var groove: PackedInt32Array
var groove_at: PackedInt32Array
var part_of: PackedInt32Array = PackedInt32Array()  # of every bone
var scan_triangles: PackedInt32Array
var inner_triangles: PackedInt32Array
var inner_points: PackedInt32Array
var _scan_skin: PackedInt32Array
var _drawn: PackedByteArray = PackedByteArray()
var levels: Dictionary[String, PackedInt32Array] = {}
var piece_names: PackedStringArray
var grid: PackedFloat32Array  # distance to the neutral skin
var grid_low: Vector3
var grid_size: Vector3i
var grid_cell: float

var _lock: Mutex = Mutex.new()
var _packs: Dictionary[String, PeoplePack] = {}
var _garments: Dictionary[String, Garment] = {}
var _guides: Dictionary[String, PackedVector3Array] = {}
var _book: Dictionary = {}
var _fits: PackedStringArray


func _init(folder_: String, fits: PackedStringArray) -> void:
	folder = folder_
	_fits = fits
	if FileAccess.file_exists(folder.path_join("library/acting.people")):
		var l: PeoplePack = pack("library/levels")
		var a: PeoplePack = pack("library/acting")
		var sum: int = 0
		for v: int in a.small("basis"):
			sum += absi(v)
		if l.has("act_moves") and PeoplePack.count_of(l.head["act_of"]) == sum:
			acting = PeopleActing.new(a, l.numbers("act_reach"))
		else:
			push_error("People: library/levels.people belongs to another acting.people. Run studio/generator/build_levels.py body.")


## The kind of cut a body wears: "f", "m", "g" (girls) or "b" (boys).
func fit_of(body: int) -> String:
	return _fits[body]


func pack(name: String) -> PeoplePack:
	_lock.lock()
	if not _packs.has(name):
		_packs[name] = PeoplePack.open(folder.path_join(name + ".people"))
	var p: PeoplePack = _packs[name]
	_lock.unlock()
	return p


func shape(body: int) -> PeoplePack:
	return pack("library/shapes/shape_%02d" % body)


## The file that holds a cut parted this way, or with a fringe.
func hair_file(style: String, part: String, fringe: float) -> String:
	_lock.lock()
	if _book.is_empty():
		_book = JSON.parse_string(FileAccess.get_file_as_string(folder.path_join("hair/hair.json")))
	_lock.unlock()
	if not _book.has(style):
		return style
	var cut: Dictionary = _book[style]
	if fringe >= 0.5 and cut.has("fringe"):
		return str(cut["fringe"])
	if (part == "left" or part == "right") and cut.has("side"):
		return str(cut["side"])
	if part == "middle" and cut.has("middle"):
		return str(cut["middle"])
	return style


## Whether a cut is worn as in a mirror: some were measured parted on the other side.
func is_turned(style: String, part: String) -> bool:
	if part != "left" and part != "right":
		return false
	hair_file(style, part, 0.0)  # reads the book
	var other: bool = _book.has(style) and PeoplePack.map(_book[style]).has("turned")
	return (part == "right") != other


func haircut(style: String) -> PeoplePack:
	return pack("hair/" + style)


## The points of the body that are drawn. The body's own head is not: the scanned one stands in its place, and nothing may lie on what nobody sees.
func drawn_body() -> PackedByteArray:
	if _drawn.is_empty():
		var used: PackedByteArray = PackedByteArray()
		used.resize(body_points)
		var t: PackedInt32Array = levels["skin_body_0"]
		for i: int in t:
			if corner_point[i] < body_points:
				used[corner_point[i]] = 1
		_drawn = used
	return _drawn


## Whether a point of the head is on its skin, not in the mouth or the eyes.
func of_skin(i: int) -> bool:
	return _scan_skin[i - body_points] != 0


## One set of a haircut's guides, in the scan's centimetres.
func guides(style: String, set_name: String) -> PackedVector3Array:
	var cut: PeoplePack = haircut(style)
	var key: String = style + " " + set_name
	_lock.lock()
	if not _guides.has(key):
		var n: int = 640 * 20
		var o: int = cut.at("guides") + maxi(0, cut.names("sets").find(set_name)) * n * 6
		var step: float = cut.number("step")
		var out: PackedVector3Array = PackedVector3Array()
		out.resize(n)
		for i: int in n:
			out[i] = Vector3(cut.bytes.decode_s16(o), cut.bytes.decode_s16(o + 2), cut.bytes.decode_s16(o + 4)) * step
			o += 6
		_guides[key] = out
	var g: PackedVector3Array = _guides[key]
	_lock.unlock()
	return g


func garment(name: String) -> Garment:
	var p: PeoplePack = pack("outfits/" + name)
	_lock.lock()
	if not _garments.has(name):
		_garments[name] = _read_garment(p)
	var g: Garment = _garments[name]
	_lock.unlock()
	return g


static func _read_garment(p: PeoplePack) -> Garment:
	var g: Garment = Garment.new()
	g.index = p.small("index")
	for i: int in range(1, 4):
		g.levels.append(p.small("index_%d" % i) if p.has("index_%d" % i) else g.index)  # a new garment before build_levels.py saw it: all its faces everywhere
	var uv: PackedInt32Array = p.small("uv")
	g.count = uv.size() / 2
	g.uv.resize(g.count)
	for i: int in g.count:
		g.uv[i] = Vector2(uv[i * 2] / 65535.0, 1.0 - uv[i * 2 + 1] / 65535.0)
	g.tie = p.small("tie")
	var share: PackedInt32Array = p.small("tie_share")
	g.tie_share.resize(share.size())
	for i: int in share.size():
		g.tie_share[i] = share[i] / 65535.0
	g.bones = p.small("bones")
	var part: PackedInt32Array = p.small("shares")
	g.weights.resize(part.size())
	for i: int in part.size():
		g.weights[i] = part[i] / 255.0
	var bits: PackedInt32Array = p.small("hides")
	for i: int in bits.size() * 8:
		if (bits[i >> 3] >> (i & 7)) & 1:
			g.hides.append(i)
	g.look = p.head["look"]
	g.slot = p.head["slot"]
	if p.has("lies"):
		g.lies = p.small("lies")
	g.metres = p.number("metres")
	if p.has("veil"):
		g.veil = p.small("veil")
	if p.has("layer"):
		g.layer = p.small("layer")
	if p.has("sewn"):
		g.sewn = p.small("sewn")
	if p.has("stands"):
		g.stands = p.small("stands")
	var step: float = p.number("step")
	var first: PackedInt32Array = PackedInt32Array()
	for k: String in ["f", "m", "g", "b"]:
		if not p.has("fit_" + k):
			continue
		var raw: PackedInt32Array = p.small("fit_" + k)
		if first.is_empty():
			first = raw
		var v: PackedVector3Array = PackedVector3Array()
		v.resize(g.count)
		for i: int in g.count:
			v[i] = Vector3(raw[i * 3], raw[i * 3 + 1], raw[i * 3 + 2]) * step
		g.fits[k] = v
	var seen: Dictionary[Vector4i, int] = {}
	var fine: bool = p.head.has("hang")  # many points are tied to one face of the skin, told apart by their shares
	g.same.resize(g.count)
	for i: int in g.count:
		var key: Vector4i = Vector4i(first[i * 3], first[i * 3 + 1], first[i * 3 + 2], g.tie[i * 4] + (((share[i * 4] + share[i * 4 + 1] * 3) & 0xffff) << 16 if fine else 0))
		if not seen.has(key):
			seen[key] = i
		g.same[i] = seen[key]
	return g


const PARTS: Array[Array] = [[43], [3, 1, 7], [44], [4, 2, 8], [51], [18, 9, 12, 14, 16, 20, 22, 24, 34, 36, 38, 28, 30, 32, 46, 48, 50], [52], [19, 10, 13, 15, 17, 21, 23, 25, 35, 37, 39, 29, 31, 33, 45, 47, 49], [11]]


func _rings() -> void:
	part_of.resize(53)
	for k: int in PARTS.size():
		for b: int in PARTS[k]:
			part_of[b] = k + 1
	var many: PackedInt32Array = PackedInt32Array()
	many.resize(solid.size())
	for v: int in solid_faces:
		many[v] += 1
	solid_ring_from.resize(solid.size())
	var sum: int = 0
	for i: int in solid.size():
		solid_ring_from[i] = sum
		sum += many[i] + 1
	solid_ring.resize(sum)
	solid_ring.fill(-1)
	many.fill(0)
	for i: int in range(0, solid_faces.size(), 3):
		for e: int in 3:
			var a: int = solid_faces[i + e]
			solid_ring[solid_ring_from[a] + many[a]] = solid_faces[i + (e + 1) % 3] | solid_faces[i + (e + 2) % 3] << 16
			many[a] += 1


## Read by the first worker that needs it; the others wait.
func load_core() -> void:
	var c: PeoplePack = pack("library/core")
	var f: PeoplePack = pack("faces/faces")
	var r: PeoplePack = pack("hair/roots")
	var b: PeoplePack = pack("hair/beard")
	var l: PeoplePack = pack("library/levels")
	var small: PeoplePack = pack("library/paint")
	_lock.lock()
	if core == null:
		faces = f
		roots = r
		beard = b
		paint = small
		_read_core(c)
		if PeoplePack.count_of(l.head.get("corners", 0)) != corner_point.size():
			push_error("People: library/levels.people belongs to another core.people. Run studio/generator/build_levels.py body.")
		for name: String in l.names("names"):
			piece_names.append(name)
			for i: int in 4:
				levels["%s_%d" % [name, i]] = l.ints("%s_%d" % [name, i])
		_read_grid(r)
		_read_acting(l)
		core = c
	_lock.unlock()


func _read_acting(l: PeoplePack) -> void:
	if acting == null:
		return
	var step: float = l.number("act_step")
	act_modes = PackedInt32Array([acting.modes, int(l.number("act_near"))])
	var o: int = l.at("act_moves")
	var u: int = l.at("act_turns")
	var raw: PackedByteArray = l.bytes
	for k: int in acting.modes:
		var move: PackedVector3Array = PackedVector3Array()
		var turn: PackedVector3Array = PackedVector3Array()
		move.resize(scan)
		turn.resize(scan)
		for i: int in scan:
			if raw.decode_u32(o) != 0 or raw.decode_u16(o + 4) != 0:
				move[i] = Vector3(raw.decode_s16(o), raw.decode_s16(o + 2), raw.decode_s16(o + 4)) * step
			if raw.decode_u16(u) != 0 or raw[u + 2] != 0:
				turn[i] = Vector3(raw.decode_s8(u), raw.decode_s8(u + 1), raw.decode_s8(u + 2)) / 127.0
			o += 6
			u += 3
		act_moves.append(move)
		act_turns.append(turn)


static func _lists(c: PeoplePack, name: String) -> Array[PackedInt32Array]:
	var out: Array[PackedInt32Array] = []
	for l: Array in c.head[name]:
		var one: PackedInt32Array = PackedInt32Array()
		for v: Variant in l:
			one.append(PeoplePack.count_of(v))
		out.append(one)
	return out


func _read_core(c: PeoplePack) -> void:
	body_points = int(c.number("body_points"))
	scan_scale = c.number("scan_scale")
	give = c.floats("give")
	own = c.vectors("own")
	count = own.size()
	scan = count - body_points
	bones = c.small("bones")
	shares = c.small("shares")
	corner_point = c.ints("point")
	var uv: PackedFloat32Array = c.floats("uv")
	corner_uv.resize(corner_point.size())
	for i: int in corner_uv.size():
		corner_uv[i] = Vector2(uv[i * 2], uv[i * 2 + 1])
	face_of = c.ints("face_of")
	expressions = c.names("expressions")
	expression_step = c.number("expression_step")
	expression_at = c.ints("expression_at")
	expression_point = c.ints("expression_point")
	for ends: Array in c.head["eye_points"]:
		eye_from.append(PeoplePack.count_of(ends[0]))
		eye_to.append(PeoplePack.count_of(ends[1]))
	eye_ring = _lists(c, "eye_ring")
	eye_belt = _lists(c, "eye_belt")
	for poles: Array in c.head["eye_pole"]:
		for k: int in 2:
			var one: PackedInt32Array = PackedInt32Array()
			for v: Variant in poles[k]:
				one.append(PeoplePack.count_of(v))
			(eye_front if k == 0 else eye_back).append(one)
	lid_up = _lists(c, "lid_up")
	lid_low = _lists(c, "lid_low")
	expression_move = c.at("expression_move")
	hair_point = c.ints("hair_point")
	hair_share = c.floats("hair_share")
	hair_offset = c.vectors("hair_offset")
	hair_width = c.floats("hair_width")
	hair_seed = c.floats("hair_seed")
	hairs = hair_width.size()
	skin_triangles = c.ints("skin_triangles")
	solid = c.small("solid")
	solid_part = c.small("solid_part")
	solid_faces = c.small("solid_faces")
	groove = c.small("groove")
	groove_at = c.small("groove_at")
	_rings()
	for i: int in range(0, skin_triangles.size(), 3):
		if mini(skin_triangles[i], mini(skin_triangles[i + 1], skin_triangles[i + 2])) >= body_points:
			scan_triangles.append(skin_triangles[i])
			scan_triangles.append(skin_triangles[i + 1])
			scan_triangles.append(skin_triangles[i + 2])
	var index: PackedInt32Array = c.ints("index")
	_scan_skin = c.small("scan_skin")
	var is_skin: PackedInt32Array = _scan_skin
	var seen: Dictionary[int, bool] = {}
	for piece: Dictionary in PeoplePack.list(c.head["pieces"]):
		if not INNER.has(str(piece["name"])):
			continue
		var from: int = int(str(piece["start"]).to_float())
		for i: int in range(from, from + int(str(piece["count"]).to_float())):
			var a: int = corner_point[index[i]]
			inner_triangles.append(a)
			if not seen.has(a):
				seen[a] = true
				if a < body_points or is_skin[a - body_points] == 0:
					inner_points.append(a)


func _read_grid(r: PeoplePack) -> void:
	var raw: PackedInt32Array = r.small("grid")
	var step: float = r.number("grid_step")
	grid.resize(raw.size())
	for i: int in raw.size():
		grid[i] = raw[i] * step
	var low: Array = r.head["grid_low"]
	var size: Array = r.head["grid_size"]
	grid_low = Vector3(str(low[0]).to_float(), str(low[1]).to_float(), str(low[2]).to_float())
	grid_size = Vector3i(int(str(size[0]).to_float()), int(str(size[1]).to_float()), int(str(size[2]).to_float()))
	grid_cell = r.number("grid_cell")


## How far a place of the rest pose is from the skin of the head (part 0) or of neck and chest (part 1), metres, and which way is out.
## `fits` tells this person's head, chest and neck as a stretch of the neutral ones; they pass into one another down the neck, whose front belongs to the jaw.
func skin_distance(p: Vector3, fits: PackedVector3Array, part: int) -> Vector4:
	var k: Vector3 = fits[part * 2]
	var q: Vector3 = (p - fits[1]) / fits[0]
	var neck: Vector3 = (p - fits[5]) / fits[4]
	q = q.lerp(neck, smoothstep(0.0, -4.0, q.y) * smoothstep(3.0, -1.0, q.z))
	q = q.lerp((p - fits[3]) / fits[2], smoothstep(-8.0, -13.0, neck.y))
	if (part == 0 and q.y < -9.0) or (part == 1 and q.y > -9.0):
		return Vector4(0.0, 0.0, 0.0, 9.0)
	var a: Vector3 = (q - grid_low) / grid_cell
	var i: Vector3i = Vector3i(a.floor())
	if i.x < 0 or i.y < 0 or i.z < 0 or i.x > grid_size.x - 2 or i.y > grid_size.y - 2 or i.z > grid_size.z - 2:
		return Vector4(0.0, 0.0, 0.0, 9.0)
	var f: Vector3 = a - Vector3(i)
	var y: int = grid_size.x
	var z: int = y * grid_size.y
	var o: int = i.z * z + i.y * y + i.x
	var v0: float = grid[o]
	var v1: float = grid[o + 1]
	var v2: float = grid[o + y]
	var v3: float = grid[o + y + 1]
	var v4: float = grid[o + z]
	var v5: float = grid[o + z + 1]
	var v6: float = grid[o + z + y]
	var v7: float = grid[o + z + y + 1]
	var x00: float = lerpf(v0, v1, f.x)
	var x10: float = lerpf(v2, v3, f.x)
	var x01: float = lerpf(v4, v5, f.x)
	var x11: float = lerpf(v6, v7, f.x)
	var y0: float = lerpf(x00, x10, f.y)
	var y1: float = lerpf(x01, x11, f.y)
	var d: Vector3 = Vector3(lerpf(lerpf(v1 - v0, v3 - v2, f.y), lerpf(v5 - v4, v7 - v6, f.y), f.z), lerpf(x10 - x00, x11 - x01, f.z), y1 - y0).normalized()
	return Vector4(d.x, d.y, d.z, lerpf(y0, y1, f.z) * k.x)
