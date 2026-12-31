@warning_ignore_start("integer_division", "return_value_discarded")
class_name PeopleLibrary
extends Node
## Reads people.json and everything beside it, hands out meshes, pictures and movements, each loaded once.
## Put one in the scene; every PersonView and the crowd hang on it.

## The model of an appearance is finished; its view shows it by itself.
signal model_ready(model: PersonModel)

## A frame longer than this (seconds) is a hitch: hair comes to rest anew instead of being whipped by a second of movement at once.
const HITCH: float = 0.1
const LEVEL_NAMES: PackedStringArray = ["close", "near", "medium", "far"]
const DENIM: String = "denim"
const KEPT: int = 8  # composed people kept after the last one let go
const UNDER_BEARD: Dictionary[String, float] = {"moustache": 0.15, "goatee": 0.25, "short": 1.35, "full": 1.7, "long": 1.7}  # how dark the roots leave the skin below a beard

## Wind in the world, metres a second squared on the hair.
@export var wind: Vector3 = Vector3.ZERO
## How many people may be composed at the same time.
@export_range(1, 8) var workers: int = 3
## Move the hair by its weight. Off: it keeps its shape and turns with the head.
@export var simulate_hair: bool = true
@export var simulate_cloth: bool = true  ## clothes with weight for people at close and near; otherwise they go stiffly with the body

var book: Dictionary = {}
var crowd: PeopleCrowd = PeopleCrowd.new()
var sims: Array[PeopleHairSim] = []
## Everybody whose clothes move now.
var solids: Array[PeopleSolid] = []
var _cloth_box: Array[RID] = []
var _solid_box: Array[RID] = []

var _store: PeopleStore
var _variety: Dictionary = {}
var _ground: PackedFloat32Array = []
var _cast: Array[PersonAppearance] = []
var _fits: PackedStringArray = PackedStringArray()
var _sexes: PackedStringArray = PackedStringArray()
var _models: Dictionary[String, PersonModel] = {}
var _uses: Dictionary[String, int] = {}
var _waiting: Array[PersonModel] = []
var _working: Dictionary[int, PersonModel] = {}
var _crowd_looks: Dictionary[String, Array] = {}
var _idle: Array[String] = []  # composed, held by nobody
var _crowd_picks: Dictionary[int, Array] = {}
var _motions: Dictionary[String, PeopleMotion] = {}
var _crowd_motion: PeoplePack
var _ways: Dictionary[int, Vector3] = {}
var _strands: Dictionary[String, WeakRef] = {}  # they live as long as somebody close wears them
var _weaves: Dictionary = {}
var _far_hair: Dictionary[String, ImageTexture] = {}  # what a cut looks like from afar; they are small and stay
# only touched on the render thread
var _shader_box: Array[RID] = []  # pipeline, shader
var _field_box: Array[RID] = []
var _seconds: float = 0.0
var _shaders: Dictionary[String, Shader] = {}  # they stay compiled when nobody wears them for a while


## The folder people.json is in: the one that holds this addon.
static func home() -> String:
	var here: Script = PeopleLibrary
	return here.resource_path.get_base_dir().get_base_dir().get_base_dir()


func _init() -> void:
	var folder: String = home()
	book = _json(folder.path_join("people.json"))
	_variety = _json(folder.path_join("library/variety.json"))
	_weaves = _json(folder.path_join("outfits/weaves/weaves.json"))
	for b: Dictionary in PeoplePack.list(_variety["bodies"]):
		_fits.append(str(b["fit"]))
		_sexes.append(str(b["sex"]))
		_ground.append(str(b.get("ground", 0.0)).to_float())
	for c: Dictionary in PeoplePack.list(_json(folder.path_join("library/cast.json"))["cast"]):
		_cast.append(PersonAppearance.from_data(PeoplePack.map(c["appearance"])))
	_store = PeopleStore.new(folder, _fits)
	_crowd_motion = PeoplePack.open(folder.path_join("library/crowd_motion.people"))


func _ready() -> void:
	process_priority = 900  # after everybody was posed, before the crowd is sent
	add_child(crowd)
	crowd.forgotten.connect(forget_look)


# Light under the skin needs a further set of variants of every shader. Godot starts to compile it when it first draws such a skin, for all shaders in use and behind all work already waiting.
# If in the next frame somebody new appears, the main thread holds that person's shader until it is compiled, while every worker thread waits for the same shader: the game stands still for ever.
# (Godot 4.7: ShaderRD::enable_group and version_is_valid. It happens on a first start, without a shader cache, the more easily the fewer threads there are.)
# So one tiny triangle of Godot's own material with light under it is drawn in a viewport of its own, before any shader of a person exists. From then on every shader is compiled whole at once.
static func _ask_for_skin() -> void:
	if RenderingServer.get_rendering_device() == null:
		return
	var arrays: Array = []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = PackedVector3Array([Vector3(-1.0, -1.0, -2.0), Vector3(0.0, 1.0, -2.0), Vector3(1.0, -1.0, -2.0)])
	arrays[Mesh.ARRAY_NORMAL] = PackedVector3Array([Vector3.BACK, Vector3.BACK, Vector3.BACK])
	var look: StandardMaterial3D = StandardMaterial3D.new()
	look.subsurf_scatter_enabled = true
	look.subsurf_scatter_strength = 0.5
	look.cull_mode = BaseMaterial3D.CULL_DISABLED
	var mesh: ArrayMesh = ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	mesh.surface_set_material(0, look)
	var scenario: RID = RenderingServer.scenario_create()
	var camera: RID = RenderingServer.camera_create()
	var triangle: RID = RenderingServer.instance_create2(mesh.get_rid(), scenario)
	var view: RID = RenderingServer.viewport_create()
	RenderingServer.viewport_set_size(view, 8, 8)
	RenderingServer.viewport_set_scenario(view, scenario)
	RenderingServer.viewport_attach_camera(view, camera)
	RenderingServer.viewport_set_update_mode(view, RenderingServer.VIEWPORT_UPDATE_ALWAYS)
	RenderingServer.viewport_set_active(view, true)
	RenderingServer.force_draw(false)
	for thing: RID in [triangle, view, camera, scenario]:
		RenderingServer.free_rid(thing)


static func _json(path: String) -> Dictionary:
	var text: String = FileAccess.get_file_as_string(path)
	var data: Variant = JSON.parse_string(text)
	if not data is Dictionary:
		push_error("People: cannot read %s" % path)
		return {}
	return data


# ---- what there is
## How high the soles of a body are over the ground at rest, in metres: the skeletons differ in how low the ankle lies, so each person is lifted by it.
func ground_of(body: int) -> float:
	return _ground[body] if body >= 0 and body < _ground.size() else 0.0


## The sixteen people that come ready, in the order of their bodies.
func cast() -> Array[PersonAppearance]:
	return _cast


## Always the same person for the same number. `body` from 0 to 15 fixes the body, -1 draws one.
func person(seed_: int, body: int = -1) -> PersonAppearance:
	return PersonAppearance.from_seed(seed_, _variety, body)


## The look as it may be worn, a copy; every look comes through here, wherever it was made. Nobody goes without what covers the trunk, and a child wears children's clothes only, no beard and no makeup:
## what a text, a save or another program put on them from an adult's wardrobe is changed for the child's own.
func dressed(a: PersonAppearance) -> PersonAppearance:
	var d: PersonAppearance = a.duplicated()
	var own: PersonAppearance = _cast[d.body]
	if is_child(d.body):
		var lists: Dictionary = _variety["children"]
		var may: Array = lists[_fits[d.body]]
		for slot: String in ["top", "bottom", "full", "shoes", "accessory"]:
			var g: Dictionary = d.garment(slot)
			if not g.is_empty() and not may.has(g.get("name", "")):
				d.put("outfit." + slot, null)
		d.put("beard.style", "none")
		d.put("beard.shadow", 0.0)
		for part: String in ["lips", "gloss", "blush", "eyes", "mascara"]:
			d.put("makeup." + part, 0.0)
	if str(d.garment("full").get("name", "")) == "":
		var bare: Array[String] = []
		bare.assign(["top", "bottom"].filter(func(slot: String) -> bool: return str(d.garment(slot).get("name", "")) == ""))
		if bare.size() == 2 and not own.garment("full").is_empty():
			bare.assign(["full"])
		for slot: String in bare:
			d.put("outfit." + slot, own.garment(slot).duplicate(true))
	return d


func clip_names() -> PackedStringArray:
	var out: PackedStringArray = PackedStringArray()
	for c: Dictionary in PeoplePack.list(_crowd_motion.head["clips"]):
		out.append(str(c["name"]))
	return out


## How long a movement lasts for this body, seconds.
func clip_seconds(body: int, clip: StringName) -> float:
	return _crowd_clip(_fits[body], clip)[2]


## How fast a person must be moved so that the feet do not slide: metres a second, x to the left, z ahead. Zero for movements on the spot.
func clip_speed(a: PersonAppearance, clip: StringName) -> Vector3:
	var c: PackedFloat32Array = _crowd_clip(_fits[a.body], clip)
	var size: float = _store.shape(a.body).vectors("joints")[PersonView.PELVIS].y / c[6] * a.stature
	return Vector3(c[5], 0.0, c[4]) * size


## How much further than its limit a level is kept, and how much nearer the next one: who stands on the line does not change to and fro.
const MARGIN: float = 0.05
## Seconds in which one level goes over into another, point by point; 0: at once.
var blend_seconds: float = 0.25


## Which level a person deserves at a distance, metres. `now`: the level they are shown at.
func level_for(distance: float, now: int = -1) -> int:
	var levels: Dictionary = book["levels"]
	for i: int in 3:
		if distance <= str(levels[LEVEL_NAMES[i]]).to_float() * (1.0 if now < 0 else 1.0 + MARGIN if now <= i else 1.0 - MARGIN):
			return i
	return 3


func motion_of(body: int) -> PeopleMotion:
	var who: String = "woman" if is_woman(body) else "man"
	if _fits[body] == "g" or _fits[body] == "b":  # children have movements worked out on their own bodies, where the library holds them
		var own: String = "girl" if _fits[body] == "g" else "boy"
		who = own if FileAccess.file_exists(home().path_join("library/motion_%s.people" % own)) else who
	if not _motions.has(who):
		_motions[who] = PeopleMotion.new(_store.pack("library/motion_" + who))
	return _motions[who]


## What this body adds to every movement: how much farther out its arms hang and how much it stoops (degrees), and how much higher its hands lie on the thighs (metres).
func ways_of(body: int) -> Vector3:
	if not _ways.has(body):
		var head: Dictionary = _store.shape(body).head
		_ways[body] = Vector3(str(head.get("arms", 0.0)).to_float(), str(head.get("stoop", 0.0)).to_float(), str(head.get("lap", 0.0)).to_float())
	return _ways[body]


func is_woman(body: int) -> bool:
	return _sexes[body] == "f"


func is_child(body: int) -> bool:
	return _fits[body] == "g" or _fits[body] == "b"


## The acted faces, or null when the library holds none.
func acting() -> PeopleActing:
	return _store.acting


func parents() -> Array:
	return _store.pack("library/core").head["parents"]


func bone_names() -> PackedStringArray:
	return _store.pack("library/core").names("bone_names")


var _down: PackedInt32Array = PackedInt32Array()


## Every bone after the one it hangs from.
func bones_down() -> PackedInt32Array:
	if _down.is_empty():
		var up: Array = parents()
		while _down.size() < up.size():
			for b: int in up.size():
				if not _down.has(b) and (PeoplePack.count_of(up[b]) < 0 or _down.has(PeoplePack.count_of(up[b]))):
					_down.append(b)
	return _down


## The faces round each point of a body as clothes feel it.
func solid_ring() -> PackedInt32Array:
	return _store.solid_ring


# ---- models, composed on worker threads
## `close`: with expressions and strands, for close and near; otherwise the light one for medium and far.
func acquire(appearance: PersonAppearance, close: bool) -> PersonModel:
	var look: PersonAppearance = dressed(appearance)
	var key: String = look.shape_key() + ("" if close else "|far")
	if not _models.has(key):
		var m: PersonModel = PersonModel.new()
		m.appearance = look
		m.key = key
		m.close = close
		_models[key] = m
		_uses[key] = 0
		_waiting.append(m)
	_uses[key] += 1
	_idle.erase(key)
	return _models[key]


func let_go(model: PersonModel) -> void:
	if not _uses.has(model.key):
		return
	_uses[model.key] -= 1
	if _uses[model.key] > 0:
		return
	_idle.append(model.key)
	if not model.ready or _idle.size() > KEPT:  # the last few are kept for who comes back
		var gone: String = _idle.pop_back() if not model.ready else _idle.pop_front()
		_waiting.erase(_models[gone])
		_uses.erase(gone)
		_models.erase(gone)


func busy() -> int:
	return _waiting.size() + _working.size()


func _compose(model: PersonModel) -> void:
	PeopleComposer.new(_store, model).run()


func _process(delta: float) -> void:
	for id: int in _working.keys():
		if WorkerThreadPool.is_task_completed(id):
			WorkerThreadPool.wait_for_task_completion(id)
			var m: PersonModel = _working[id]
			_working.erase(id)
			if not m.close:
				for i: int in 2:
					m.crowd_meshes[i] = _crowd_mesh(m.crowd_pieces[i], _half_closed(m.appearance.body, m.joints), m.laps)
				m.crowd_pieces = [[], []]
			m.ready = true
			model_ready.emit(m)
			break  # one a frame
	while _working.size() < workers and not _waiting.is_empty():
		var next: PersonModel = _waiting.pop_front()
		_working[WorkerThreadPool.add_task(_compose.bind(next), false, "compose a person")] = next
	_seconds += delta
	_move_cloth(delta)
	if not sims.is_empty():
		var orders: Array[Dictionary] = []
		for s: PeopleHairSim in sims:
			if delta > HITCH:
				s.restart()
			var o: Dictionary = s.order(delta, wind, _seconds)
			if not o.is_empty():
				orders.append(o)
		if not orders.is_empty():
			RenderingServer.call_on_render_thread(PeopleHairSim.run.bind(orders, _shader_box, _field_box))


func _move_cloth(delta: float) -> void:
	if solids.is_empty():
		return
	var steps: int = clampi(roundi(delta * 60.0), 1, 3)
	var orders: Array[Dictionary] = []
	for d: PeopleSolid in solids:
		var o: Dictionary = d.order(steps, wind, fmod(_seconds, 3600.0), delta > HITCH)
		if not o.is_empty():
			orders.append(o)
	if not orders.is_empty():
		RenderingServer.call_on_render_thread(PeopleSolid.run.bind(orders, _cloth_box))


func _notification(what: int) -> void:
	if what != NOTIFICATION_PREDELETE:
		return
	for id: int in _working:
		WorkerThreadPool.wait_for_task_completion(id)
	_working.clear()
	for s: PeopleHairSim in sims.duplicate():
		s.release()
	for d: PeopleSolid in solids.duplicate():
		d.release()
	if is_instance_valid(crowd) and crowd.get_parent() == null:
		crowd.free()
	var boxes: Array[Array] = [_field_box, _shader_box, _cloth_box, _solid_box]
	RenderingServer.call_on_render_thread(PeopleHairSim.free_shared.bind(boxes))


# ---- pictures and materials
func picture(path: String) -> Texture2D:
	return load(home().path_join(path))


func shader(kind: String) -> Shader:
	if _shaders.is_empty():
		_ask_for_skin()
	if not _shaders.has(kind):
		_shaders[kind] = load(home().path_join("addons/people/shaders/people_%s.gdshader" % kind))
	return _shaders[kind]


static func _vec(c: Color, by: float = 1.0) -> Vector3:
	return Vector3(c.r, c.g, c.b) * by


## The material of one named surface for one person.
func material(surface: String, a: PersonAppearance) -> ShaderMaterial:
	var m: ShaderMaterial = ShaderMaterial.new()
	var p: Dictionary[String, Variant] = {}
	match surface:
		"skin_face", "skin_body":
			m.shader = shader("skin")
			var part: String = "face" if surface == "skin_face" else "body"
			for age: String in ["young", "old"]:
				p["pigment_" + age] = picture("skins/%s_%s_pigment.jpg" % [part, age])
				p["relief_" + age] = picture("skins/%s_%s_relief.jpg" % [part, age])
			if part == "face":
				_beard_from_afar(p, a)
				p["photo"] = picture("faces/%s_skin.jpg" % a.text("face.base"))
			var hair: Color = a.colour("hair.color")
			var style: String = a.text("hair.style")
			var under: float = UNDER_BEARD.get(a.text("beard.style"), 0.0)
			p.merge({"marks": picture("skins/%s_marks.png" % part), "is_face": part == "face", "tone": Vector2(a.number("skin.melanin"), a.number("skin.blood")), "freckles": a.number("skin.freckles"), "aged": a.number("skin.age"),
				"pores": a.number("skin.pores"), "oil": a.number("skin.oil"), "stubble": maxf(a.number("beard.shadow"), under), "gloss": a.number("makeup.gloss"), "lipstick": a.number("makeup.lips"), "blush": a.number("makeup.blush"),
				"eye_shadow": a.number("makeup.eyes"), "lip_colour": _vec(a.colour("makeup.lip_color")), "shadow_colour": _vec(a.colour("makeup.eye_color")), "beard_colour": _vec(hair, 0.8),
				"hair_colour": _vec(hair.lerp(Color(0.33, 0.322, 0.308), a.number("hair.grey"))), "scalp": 0.0 if style == "none" or style == "" else 2.0 if style.begins_with("cur") and style != "curtains" or style == "afro" else 1.8 if style.begins_with("bun") or style.begins_with("ponytail") or style == "buzz" else 1.0 if style == "braids" else 1.6})
		"eye":
			m.shader = shader("eye")
			p.merge({"eye_map": picture("skins/eye_map.png"), "iris_dark": _vec(a.colour("eyes.dark")), "iris_light": _vec(a.colour("eyes.light")), "pupil": a.number("eyes.pupil"), "veins": a.number("eyes.veins"), "aged": a.number("skin.age")})
		"tear":
			m.shader = shader("tear")
			m.render_priority = 1
		"cornea":
			m.shader = shader("cornea")
			m.render_priority = 2  # its lights lie over the shade of the lids
		"mouth", "teeth":
			m.shader = shader("mouth")
			p.merge({"is_teeth": surface == "teeth", "yellow": 0.12 + a.number("skin.age") * 0.5})
		"lash", "brow":
			m.shader = shader("lashes")
			m.render_priority = 3  # over the lids' shade and the eye's lights
			var brow: Vector3 = _vec(a.brow_colour())
			var mascara: float = a.number("makeup.mascara")
			var own: Color = a.colour("brows.color", a.text("hair.color"))
			var grey: float = minf(1.0, a.number("hair.grey") * 0.8)
			var man: bool = not is_woman(a.body)
			var paint: bool = mascara > 0.3
			# lashes stay dark when the hair turns grey; a man's are fewer and lighter. The same numbers in renderer.js
			var lash: Vector3 = _vec(own, 0.07 if paint else 0.30 if man else 0.24) + (Vector3.ZERO if paint else Vector3(0.010, 0.008, 0.007) * grey)
			p.merge({"colour": lash, "dense": 1.0 if paint else (0.68 if man else 0.88) - 0.15 * grey, "rooted": 0.3 + 0.6 * mascara, "opaque": 0.88 + 0.12 * mascara} if surface == "lash" else {"colour": brow, "dense": a.number("brows.density")})
		_:
			m.shader = shader("cloth")
			var slots: Dictionary[String, String] = {"cloth_top": "top", "cloth_bottom": "bottom", "cloth_full": "full", "shoes": "shoes", "accessory": "accessory"}
			var g: Dictionary = a.garment(slots[surface])
			var file: String = g["name"]
			var d: PeopleStore.Garment = _store.garment(file)
			var look: Dictionary = d.look
			var weave: String = str(g["weave"]) if g.get("weave") != null else str(look["weave"])
			var worn: Variant = g.get("worn", look.get("worn", 0.0))
			p.merge({"fold": picture("outfits/%s_fold.png" % file), "info": picture("outfits/%s_info.png" % file), "weave": picture("outfits/weaves/%s.png" % weave), "colour": _vec(PeoplePaint.tint(g, look, "colour")),
				"colour_2": _vec(PeoplePaint.tint(g, look, "tint2")), "colour_3": _vec(PeoplePaint.tint(g, look, "tint3")), "scale": Vector2(d.metres / str(_weaves.get(weave, 0.015)).to_float(), d.metres),
				"rough": PeopleTailor.number(g, "rough", PeoplePack.number_of(look.get("rough", 0.8))), "fuzz": PeopleTailor.number(g, "fuzz", PeoplePack.number_of(look.get("fuzz", 0.2))),
				"colour_print": _vec(PeoplePaint.tint(g, look, "print_colour" if g.get("print_colour") != null else "tint2")), "print_size": maxf(0.2, PeopleTailor.number(g, "print_size", 1.0)), "worn": str(worn).to_float(), "stitched": weave == DENIM, "is_shoe": look.has("shoe"), "pattern": PeoplePaint.pattern_of(g, look)})
	for key: String in p:
		m.set_shader_parameter(key, p[key])
	return m


# ---- hair
func can_move_cloth() -> bool:
	return simulate_cloth and RenderingServer.get_rendering_device() != null


func can_simulate() -> bool:
	return simulate_hair and RenderingServer.get_rendering_device() != null


## What the hair's movement cost the graphics card in the last frame it finished.
func hair_milliseconds() -> float:
	var rd: RenderingDevice = RenderingServer.get_rendering_device()
	if rd == null or sims.is_empty():
		return 0.0
	for i: int in rd.get_captured_timestamps_count() - 1:
		if rd.get_captured_timestamp_name(i) == "PeopleHair":
			return (rd.get_captured_timestamp_gpu_time(i + 1) - rd.get_captured_timestamp_gpu_time(i)) / 1e6
	return 0.0


## The strands of a cut on the graphics card. They lie in no order, so the first third is a third of the hair: who is not close needs no more.
class Strands:
	extends RefCounted
	const NEAR: float = 0.36
	var count: int = 0
	var texels: int = 5  # points of the picture a strand takes
	var picture: ImageTexture
	var shape: ImageTexture  # measured cuts: what each strand has beside its guides
	var points: int = 0  # of a measured strand
	var columns: int = 1
	var _d: PeoplePack
	var _array: String
	var _here: float = 0.0

	## At least this part of them must be there. The pictures keep their names, so whoever wears the cut sees them grow.
	func need(part: float) -> void:
		if part <= _here:
			return
		_here = part
		var wanted: int = ceili(count * part)
		var rows: int = mini(ceili(wanted * texels / 1000.0), _d.count(_array) / 4000)
		var from: int = _d.at(_array)
		_put(picture, Image.create_from_data(1000, rows, false, Image.FORMAT_RGBAF, _d.bytes.slice(from, from + rows * 16000)))
		if shape == null:
			return
		var wide: int = columns * points * 4
		rows = ceili(wanted / float(columns))
		from = _d.at("shape")
		var raw: PackedByteArray = _d.bytes.slice(from, from + mini(rows * wide, _d.count("shape")))
		raw.resize(rows * wide)
		_put(shape, Image.create_from_data(columns * points, rows, false, Image.FORMAT_RGBA8, raw))

	static func _put(into: ImageTexture, image: Image) -> void:
		into.set_image(image)


## "hair" and "beard" are combed; any other name is a measured cut with strands of its own.
func strands(kind: String) -> Strands:
	if _strands.has(kind):
		var known: Strands = _strands[kind].get_ref()
		if known != null:
			return known
	var s: Strands = Strands.new()
	var combed: bool = kind == "hair" or kind == "beard"
	var d: PeoplePack = _store.pack("library/strands") if combed else _store.haircut(kind)
	s._d = d
	s._array = kind if combed else "strands_game"
	s.picture = ImageTexture.new()
	if combed:
		s.count = PeoplePack.count_of(PeoplePack.map(d.head["many"])[kind])
	else:
		s.count = int(d.number("strands"))
		s.texels = 2
		s.points = int(d.number("shape_points"))
		s.columns = 4096 / s.points
		s.shape = ImageTexture.new()
	s.need(1.0 if combed else Strands.NEAR)
	_strands[kind] = weakref(s)
	return s


## How much of each hair a beard keeps.
func beard_fade(style: String) -> ImageTexture:
	var d: PeoplePack = _store.pack("library/strands")
	var array: String = "fade_" + style
	return ImageTexture.create_from_image(Image.create_from_data(1000, d.count(array) / 1000, false, Image.FORMAT_R8, d.raw(array)))


func grid_low() -> Vector3:
	return _store.grid_low


func grid_size() -> Vector3:
	return Vector3(_store.grid_size)


func grid_cell() -> float:
	return _store.grid_cell


## Render thread: pipeline and shader for the head's surface.
func solid_box(rd: RenderingDevice) -> Array[RID]:
	if _solid_box.is_empty():
		_solid_box.append_array(_made(rd, "people_solid"))
	return _solid_box


## Render thread: pipeline, shader and scratch cells for what is round the chest.
func field_box(rd: RenderingDevice) -> Array[RID]:
	if _field_box.is_empty():
		_field_box.append_array(_made(rd, "people_field"))
		_field_box.append(rd.storage_buffer_create(PeopleWorn.BODY.x * PeopleWorn.BODY.y * PeopleWorn.BODY.z * 8))
	return _field_box


func _made(rd: RenderingDevice, name_: String) -> Array[RID]:
	var file: RDShaderFile = load(home().path_join("addons/people/shaders/%s.glsl" % name_))
	var shader_: RID = rd.shader_create_from_spirv(file.get_spirv())
	return [rd.compute_pipeline_create(shader_), shader_]


## Render thread.
func cloth_shader(rd: RenderingDevice) -> RID:
	if _cloth_box.is_empty():
		var file: RDShaderFile = load(home().path_join("addons/people/shaders/people_cloth.glsl"))
		var made: RID = rd.shader_create_from_spirv(file.get_spirv())
		_cloth_box.append(rd.compute_pipeline_create(made))
		_cloth_box.append(made)
	return _cloth_box[1]


## Render thread.
func sim_shader(rd: RenderingDevice) -> RID:
	if _shader_box.is_empty():
		var file: RDShaderFile = load(home().path_join("addons/people/shaders/people_hair_sim.glsl"))
		var made: RID = rd.shader_create_from_spirv(file.get_spirv())
		_shader_box.append(rd.compute_pipeline_create(made))
		_shader_box.append(made)
	return _shader_box[1]


# ---- the crowd
## Everything a far person needs: the mesh of a level and its material. Empty until the person is composed.
func crowd_look(a: PersonAppearance, model: PersonModel, level: int) -> Array:
	var key: String = look_key(a) + str(level)
	if _crowd_looks.has(key):
		return _crowd_looks[key]
	if model == null or not model.ready:
		return []
	var meshes: Array = [model.crowd_meshes[0], null, model.crowd_meshes[1]] if level == 2 else [model.crowd_meshes[1], null]  # a medium person throws the shadow of a far one
	var other: String = look_key(a) + str(5 - level)
	if _crowd_looks.has(other):
		meshes[1] = _crowd_looks[other][1]
		_crowd_looks[key] = meshes
		return meshes
	var m: ShaderMaterial = ShaderMaterial.new()
	m.shader = shader("crowd")
	m.set_shader_parameter("picture", ImageTexture.create_from_image(model.atlas_of(_store, a)))
	var fit: String = _fits[a.body]
	var pictures: Array = _crowd_pictures(fit)
	m.set_shader_parameter("turns", pictures[0])
	m.set_shader_parameter("places", pictures[1])
	var keep: Array = _crowd_motion.head["keep"]
	var own: PackedVector3Array = PackedVector3Array()
	for i: Variant in keep:
		own.append(model.joints[int(str(i).to_float())])
	m.set_shader_parameter("joints", own)
	if not model.leg_radii.is_empty():
		m.set_shader_parameter("leg_radius", model.leg_radii)
	m.set_shader_parameter("tall", model.joints[27].y / _crowd_motion.vectors("joints_" + fit)[12].y)
	_hair_from_afar(m, a, model)
	for slot: String in ["bottom", "full", "top"]:  # a print is finer than the small picture
		var g: Dictionary = a.garment(slot)
		if not g.has("name"):
			continue
		var d: PeopleStore.Garment = _store.garment(str(g["name"]))
		var kind: int = PeoplePaint.pattern_of(g, d.look)
		if kind >= PeoplePaint.FINE:
			var r: Rect2 = PeopleComposer.ATLAS[PeopleComposer.CLOTH[slot]]
			m.set_shader_parameter("pattern", kind)
			m.set_shader_parameter("print_more", _vec(PeoplePaint.ink_of(g, d.look)) - _vec(PeoplePaint.tint(g, d.look, "colour")))
			m.set_shader_parameter("print_box", Vector4(r.position.x + 6.0, r.position.y + 6.0, r.size.x - 12.0, r.size.y - 12.0) / 1024.0)
			m.set_shader_parameter("print_metres", d.metres / maxf(0.2, PeopleTailor.number(g, "print_size", 1.0)))
	meshes[1] = m
	_crowd_looks[key] = meshes
	return meshes


# How much of the skin this beard covers and in what colour: from some metres off its hairs are finer than a point of the screen, and the skin has to show them.
func _beard_from_afar(p: Dictionary[String, Variant], a: PersonAppearance) -> void:
	var all: PeoplePack = _store.pack("library/hair_far")
	var name_: String = "beard_" + a.text("beard.style")
	if not all.has(name_):
		return
	if not _far_hair.has(name_):
		var image: Image = Image.create_from_data(112, 112, false, Image.FORMAT_R8, all.raw(name_))
		image.generate_mipmaps()
		_far_hair[name_] = ImageTexture.create_from_image(image)
	p["beard_map"] = _far_hair[name_]
	p["beard_seen"] = _vec(a.colour("beard.color", a.text("hair.color")), 0.9).lerp(Vector3(0.33, 0.322, 0.308), minf(1.0, a.number("hair.grey") * 1.3))


# The picture of this cut's strands and its colours, the same as PeopleHair gives the strands.
func _hair_from_afar(m: ShaderMaterial, a: PersonAppearance, model: PersonModel) -> void:
	var all: PeoplePack = _store.pack("library/hair_far")
	if model.far_cut == "" or not all.has(model.far_cut):
		return
	var about: Dictionary = PeoplePack.map(PeoplePack.map(all.head["cuts"])[model.far_cut])
	if not _far_hair.has(model.far_cut):
		var image: Image = Image.create_from_data(int(all.number("wide")), PeoplePack.count_of(about["rows"]), false, Image.FORMAT_RGBA8, all.raw(model.far_cut))
		image.generate_mipmaps()
		_far_hair[model.far_cut] = ImageTexture.create_from_image(image)
	var root: Color = a.colour("hair.color")
	var tip: Vector3 = _vec(root, 1.35) + Vector3.ONE * 0.003 if a.text("hair.tip_color") == "" else _vec(a.colour("hair.tip_color"))
	var dyed: Vector3 = _vec(a.colour("hair.streak_color", "#a5763f"))
	var streaks: float = a.number("hair.streaks") * 0.4
	var grey: float = a.number("hair.grey")
	for key: String in ["strands", "strands_deep", "strands_rough", "hair_flip", "hair_length", "hair_root", "hair_tip", "hair_grey"]:
		m.set_shader_parameter(key, {"strands": _far_hair[model.far_cut], "strands_deep": PeoplePack.number_of(about["deep"]), "strands_rough": PeoplePack.number_of(about["rough"]), "hair_flip": model.far_flip,
			"hair_length": clampf(a.number("hair.length"), 0.05, 1.0), "hair_root": (_vec(root, 0.8) + Vector3.ONE * 0.001).lerp(dyed, streaks), "hair_tip": tip.lerp(dyed, streaks), "hair_grey": grey * (0.40 + 0.60 * smoothstep(0.2, 0.8, grey))}[key])


## People who share this share one draw at a distance.
func look_key(a: PersonAppearance) -> String:
	var d: Dictionary = a.data.duplicate()
	d.erase("id")
	d.erase("stature")
	return JSON.stringify(d, "", true)


## Nobody has this look any more.
func forget_look(key: String) -> void:
	_crowd_looks.erase(key)


## The row of the crowd's pictures where a clip stands at a time. Women and men have their own movements, of different lengths.
func crowd_row(body: int, clip: StringName, seconds: float) -> float:
	var c: PackedFloat32Array = _crowd_clip(_fits[body], clip)
	var t: float = fposmod(seconds, c[2]) if c[3] > 0.5 else clampf(seconds, 0.0, c[2])
	return c[0] + minf(t / c[2] * (c[1] - 1.0), c[1] - 1.001)


var _crowd_clips: Dictionary[String, Dictionary] = {}


## By fit: women, men, girls and boys each walk on their own bodies, at their own speed.
func _crowd_clip(fit: String, clip: StringName) -> PackedFloat32Array:
	if _crowd_clips.is_empty():
		for f: String in ["f", "m", "g", "b"]:
			var clips: Dictionary[StringName, PackedFloat32Array] = {}
			for c: Dictionary in PeoplePack.list(_crowd_motion.head["clips" if f == "m" else "clips_" + f]):
				clips[StringName(str(c["name"]))] = PackedFloat32Array([str(c["start"]).to_float(), str(c["frames"]).to_float(), str(c["seconds"]).to_float(), 1.0 if c["loops"] else 0.0, str(c["speed"]).to_float(), str(c["side"]).to_float(), str(c["height"]).to_float()])
			_crowd_clips[f] = clips
	var all: Dictionary[StringName, PackedFloat32Array] = _crowd_clips[fit]
	if not all.has(clip):
		push_error("People: there is no movement called %s" % clip)
		return all[&"idle"]
	return all[clip]


func _crowd_pictures(fit: String) -> Array:
	var i: int = ["f", "m", "g", "b"].find(fit)
	if not _crowd_picks.has(i):
		var out: Array = []
		for k: String in ["turn_", "place_"]:
			out.append(ImageTexture.create_from_image(Image.create_from_data(1000, _crowd_motion.count(k + fit) / 4000, false, Image.FORMAT_RGBAH, _crowd_motion.raw(k + fit))))
		_crowd_picks[i] = out
	return _crowd_picks[i]


# The crowd's movement ends at the hands. Their fingers hang as those of who stands at ease, not spread as the body was modelled: for each bone of a finger how it lies against its hand.
func _half_closed(body: int, joints: PackedVector3Array) -> Dictionary[int, Transform3D]:
	var turns: Array[Quaternion] = []
	turns.resize(PeopleMotion.BONES)
	motion_of(body).sample(&"idle", 1.0, turns)
	var names: PackedStringArray = bone_names()
	var above: Array = parents()
	var lies: Dictionary[int, Transform3D] = {}
	for b: int in names.size():  # a finger's bones come after those they hang on
		if ["thumb", "index", "middle", "ring", "pinky"].has(names[b].get_slice("_", 0)):
			var p: int = PeoplePack.count_of(above[b])
			var from: Transform3D = lies[p] if lies.has(p) else Transform3D(Basis.IDENTITY, joints[p])
			lies[b] = from * Transform3D(Basis(turns[b]), joints[b] - joints[p])
	for b: int in lies:
		lies[b] = lies[b].translated_local(-joints[b])
	return lies


# One surface for the whole person: two bones a point, told in CUSTOM0.
func _crowd_mesh(pieces: Array, fingers: Dictionary[int, Transform3D], laps: Dictionary[String, float]) -> ArrayMesh:
	var to: Array = _crowd_motion.head["home"]
	var bone_home: PackedInt32Array = PackedInt32Array()
	for v: Variant in to:
		bone_home.append(int(str(v).to_float()))
	var p: PackedVector3Array = PackedVector3Array()
	var n: PackedVector3Array = PackedVector3Array()
	var uv: PackedVector2Array = PackedVector2Array()
	var custom: PackedFloat32Array = PackedFloat32Array()
	var more: PackedFloat32Array = PackedFloat32Array()  # a skirt hangs between both thighs and both shins: two bones and their shares besides
	var index: PackedInt32Array = PackedInt32Array()
	var hairy: bool = pieces.any(func(piece: Dictionary) -> bool: return piece.has("rest"))
	for piece: Dictionary in pieces:
		var surface: String = piece["name"]
		var a: Array = piece["arrays"]
		var from: int = p.size()
		var q: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
		var u: PackedVector2Array = a[Mesh.ARRAY_TEX_UV]
		var bones: PackedInt32Array = a[Mesh.ARRAY_BONES]
		var weights: PackedFloat32Array = a[Mesh.ARRAY_WEIGHTS]
		var light: PackedVector3Array = a[Mesh.ARRAY_NORMAL]
		if surface == "skin_body":
			for i: int in q.size():
				if not (fingers.has(bones[i * 4]) or fingers.has(bones[i * 4 + 1])):
					continue
				var place: Vector3 = Vector3.ZERO
				var turned: Vector3 = Vector3.ZERO
				for e: int in 4:
					var t: Transform3D = fingers.get(bones[i * 4 + e], Transform3D.IDENTITY)
					place += t * q[i] * weights[i * 4 + e]
					turned += t.basis * light[i] * weights[i * 4 + e]
				q[i] = place
				light[i] = turned.normalized()
		p.append_array(q)
		n.append_array(light)
		var r: Rect2 = PeopleComposer.ATLAS[surface]
		for i: int in u.size():
			u[i] = (r.position + Vector2(6.0, 6.0) + u[i].clampf(0.0, 1.0) * (r.size - Vector2(12.0, 12.0))) / 1024.0
		uv.append_array(u)
		for i: int in PeoplePack.whole(a[Mesh.ARRAY_INDEX]):
			index.append(from + i)
		var kind: float = 1.0 if surface == "hair_cards" else 0.0
		if laps.has(surface):
			kind = 2.0 + laps[surface] + 0.007  # coarse faces cut corners: more room than close by
		for i: int in q.size():
			var sum: Dictionary[int, float] = {}
			for e: int in 4:
				var b: int = bone_home[bones[i * 4 + e]]
				sum[b] = sum.get(b, 0.0) + weights[i * 4 + e]
			var one: int = -1
			var two: int = -1
			for b: int in sum:
				if one < 0 or sum[b] > sum[one]:
					two = one
					one = b
				elif two < 0 or sum[b] > sum[two]:
					two = b
			if two < 0:
				two = one
			if piece.has("rest"):  # hair: its place at rest
				var still: PackedFloat32Array = piece["rest"]
				more.append_array(still.slice(i * 4, i * 4 + 4))
			elif hairy or not laps.is_empty():
				var rest: PackedFloat32Array = PackedFloat32Array([0.0, 0.0, 0.0, 0.0])
				if kind > 1.5:
					for b: int in sum:
						if b != one and b != two:
							var at: int = 0 if rest[2] == 0.0 else 1
							rest[at] = b
							rest[at + 2] = sum[b]
				more.append_array(rest)
			custom.append_array([one, two, sum[one] / maxf(sum[one] + sum[two], 1e-6) if two != one else 1.0, kind])
	var arrays: Array = []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = p
	arrays[Mesh.ARRAY_NORMAL] = n
	arrays[Mesh.ARRAY_TEX_UV] = uv
	arrays[Mesh.ARRAY_CUSTOM0] = custom
	arrays[Mesh.ARRAY_INDEX] = index
	var form: int = Mesh.ARRAY_CUSTOM_RGBA_FLOAT << Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT
	if not more.is_empty():
		arrays[Mesh.ARRAY_CUSTOM1] = more
		form |= Mesh.ARRAY_CUSTOM_RGBA_FLOAT << Mesh.ARRAY_FORMAT_CUSTOM1_SHIFT
	var mesh: ArrayMesh = ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays, [], {}, form)
	return mesh
