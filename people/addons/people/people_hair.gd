@warning_ignore_start("integer_division", "return_value_discarded")
class_name PeopleHair
extends Node3D
## Strand hair or a beard of one person. Up to 60,000 strands follow 640 guides; a compute shader moves the guides.
## Without a rendering device (the Compatibility renderer) the hair keeps its shape and turns with the head.

## Fewer hairs are wider ones: at 1.0 they cover as much skin as all of them did.
const COVER: float = 0.95
const K: int = 20
const BUNCH: int = 16
## Triangles for the hair of a head that fills the picture; for a beard; for a long one. The same rule is in studio/src/hair.js.
const MOST: float = 900000.0
const MOST_BEARD: float = 240000.0
const MOST_LONG_BEARD: float = 400000.0
## Up to these sizes of a point of the picture, in metres at the head, a strand keeps this part of its bends.
const BENDS: Dictionary[float, float] = {0.0004: 1.0, 0.0009: 0.8, 0.0018: 0.62, 1e9: 0.46}

static var _bunches: Dictionary[int, ArrayMesh] = {}

var strands_shown: int = 0
var triangles_shown: int = 0

var _library: PeopleLibrary
var _data: PersonModel.Hair
var _own: PeopleLibrary.Strands  # keeps the pictures of the strands alive
var _is_beard: bool = false
var _all: int = 0
var _share: float = 1.0
var _asked: float = 1.0  # what the scene allows
var _point: float = 0.0003  # what can be told apart from here: a point of the picture, in metres at the head
var _most: float = MOST
var _width: float = 0.000105
var _points: int = 16
var _points_shown: int = 0
var _material: ShaderMaterial
var _shadow_material: ShaderMaterial
var _strands: MultiMeshInstance3D
var _shadow: MultiMeshInstance3D
var _guides: Texture2D
var _still: ImageTexture
var _sim: PeopleHairSim
var _beard_picture: PackedByteArray = PackedByteArray()
var _beard_weights: PackedFloat32Array = PackedFloat32Array()


func setup(library: PeopleLibrary, model: PersonModel, appearance: PersonAppearance, is_beard: bool) -> void:
	_library = library
	_is_beard = is_beard
	_data = model.beard if is_beard else model.hair
	_still = ImageTexture.create_from_image(_data.picture)
	_guides = _still
	if not is_beard and library.can_simulate() and _data.swings:  # short hair stands as it was cut
		_sim = PeopleHairSim.new(library, _data)
		_guides = _sim.texture
	var a: PersonAppearance = appearance
	var style: Dictionary = _data.style
	var curl: float = a.number("hair.curl")
	var wave: float = a.number("hair.wave")
	var long: bool = a.text("beard.style") == "long"
	_own = library.strands(_data.cut)
	_all = _own.count
	if is_beard:
		_points = 14 if long else 6
		_most = MOST_LONG_BEARD if long else MOST_BEARD
	else:
		_share = str(style["share"]).to_float()
		_points = maxi(int(str(style.get("bends", minf(str(style["points"]).to_float(), 18.0))).to_float()), 40 if curl > 0.05 else 26 if wave > 0.2 else 0)
	_material = ShaderMaterial.new()
	_material.shader = library.shader("beard" if is_beard else "hair_strands")
	var m: Dictionary[String, Variant] = {
		"guides": _guides, "rest": _still if _data.plain == null else ImageTexture.create_from_image(_data.plain), "tags": ImageTexture.create_from_image(_data.tags), "strands": _own.picture, "texels": _own.texels, "measured": _own.points, "columns": _own.columns, "shapes": _own.shape, "flip": _data.flip, "simulated": _sim != null or is_beard, "bunch": BUNCH, "centimetre": model.scale}
	var root: Color = a.colour("hair.color")
	if is_beard:
		root = a.colour("beard.color", a.text("hair.color"))
		m.merge({"fades": library.beard_fade(a.text("beard.style")), "is_beard": true, "clump": 0.55 if long else 0.15, "bind": 0.30 if long else 0.05, "drift": 0.35 if long else 0.0, "wave": 0.22 if long else 0.05, "wave_step": 3.2,
			"curl": 0.10 if long else 0.05, "curl_step": 2.2, "frizz": 0.07 if long else 0.05, "wild": 0.20 if a.text("beard.style") == "short" else 0.22, "lean": 0.2, "taper": 0.55, "width": 0.000092, "shine": 0.7,
			"root_colour": _light(root, 1.1, 0.003), "tip_colour": _light(root, 1.87, 0.0081), "streaks": 0.7, "streak_colour": _streak(root), "grey": minf(1.0, a.number("hair.grey") * 1.3)})
	else:
		var own_curl: float = str(style["curl"]).to_float()
		m.merge({"clump": style["clump"], "bind": style["bind"], "drift": style["drift"], "lean": 0.07 if _own.points > 0 else 0.26, "wave": str(style["wave"]).to_float() + wave, "wave_step": style["wave_step"], "curl": own_curl + curl * 0.8, "curl_step": 3.2 if curl > 0.0 and own_curl == 0.0 else str(style["curl_step"]).to_float(),
			"warp": 0.0 if str(style["kind"]) == "bun" or str(style["points"]).to_float() > 28.0 or curl > 0.05 else 1.0, "frizz": style["frizz"], "taper": style["taper"], "tail_from": _data.tail_from, "width": 0.000105 * str(style["width"]).to_float(), "shine": a.number("hair.shine"),
			"root_colour": _light(root, 0.8, 0.001), "tip_colour": _light(root, 1.35, 0.003) if a.text("hair.tip_color") == "" else _light(a.colour("hair.tip_color"), 1.0, 0.0), "grey": a.number("hair.grey"), "reach": _data.reach,
			"streaks": a.number("hair.streaks"), "streak_colour": _light(a.colour("hair.streak_color", "#a5763f"), 1.0, 0.0)})
	for key: String in m:
		_material.set_shader_parameter(key, m[key])
	if _sim != null:
		_material.set_shader_parameter("solid", true)
		_material.set_shader_parameter("tight", ["tie", "bun"].has(str(style["kind"])))
		_material.set_shader_parameter("head_field", _sim.fields[0])
		_material.set_shader_parameter("worn_field", _sim.fields[1])
		_material.set_shader_parameter("head_box", _data.solid.head_box)
		_material.set_shader_parameter("worn_box", _data.solid.body_box)
	_shadow_material = _material.duplicate()
	_shadow_material.shader = library.shader("hair_strands")
	_shadow_material.set_shader_parameter("width", 0.00050 if is_beard else 0.0010)
	_width = 0.000092 if is_beard else 0.000105 * str(style["width"]).to_float()
	_shadow_material.set_shader_parameter("least", 0.5)
	_strands = _bundle(_points, _all, _material, GeometryInstance3D.SHADOW_CASTING_SETTING_OFF)
	_points_shown = _points
	_shadow = _bundle(maxi(5, roundi(_points * 0.55)), int(_all * (0.18 if is_beard else 0.30)), _shadow_material, GeometryInstance3D.SHADOW_CASTING_SETTING_SHADOWS_ONLY)
	set_share(1.0)
	if is_beard:
		_beard_picture = _data.picture.get_data()
		_beard_weights.resize(PeopleComposer.FACE.size())


## In a beard one hair in four or so is redder.
static func _streak(root: Color) -> Vector3:
	var own: Vector3 = _light(root, 1.1, 0.003)
	return Vector3(own.x * 2.4 + 0.006, own.y * 1.6 + 0.002, own.z * 1.2 + 0.001)


static func _light(c: Color, by: float, more: float) -> Vector3:
	return Vector3(c.r, c.g, c.b) * by + Vector3(more, more, more)


func _bundle(points: int, strands: int, material: ShaderMaterial, shadow: GeometryInstance3D.ShadowCastingSetting) -> MultiMeshInstance3D:
	var many: MultiMesh = MultiMesh.new()
	many.transform_format = MultiMesh.TRANSFORM_3D
	many.mesh = _bunch(points)
	material.set_shader_parameter("bends", points)
	many.instance_count = strands / BUNCH
	var still: PackedFloat32Array = PackedFloat32Array()
	still.resize(many.instance_count * 12)
	for i: int in many.instance_count:
		still[i * 12] = 1.0
		still[i * 12 + 5] = 1.0
		still[i * 12 + 10] = 1.0
	many.buffer = still
	var node: MultiMeshInstance3D = MultiMeshInstance3D.new()
	node.multimesh = many
	node.material_override = material
	node.cast_shadow = shadow
	node.custom_aabb = AABB(Vector3(-1.2, -0.2, -1.2), Vector3(2.4, 2.8, 2.4))
	add_child(node)
	return node


# Sixteen strands as one mesh, so the graphics card fills its batches.
static func _bunch(points: int) -> ArrayMesh:
	if _bunches.has(points):
		return _bunches[points]
	var p: PackedVector3Array = PackedVector3Array()
	var index: PackedInt32Array = PackedInt32Array()
	for s: int in BUNCH:
		for i: int in points:
			var a: int = p.size()
			p.append(Vector3(-0.5, float(i) / (points - 1), s))
			p.append(Vector3(0.5, float(i) / (points - 1), s))
			if i < points - 1:
				index.append_array([a, a + 1, a + 2, a + 2, a + 1, a + 3])
	var arrays: Array = []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = p
	arrays[Mesh.ARRAY_INDEX] = index
	var mesh: ArrayMesh = ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	_bunches[points] = mesh
	return mesh


## Draws this part of the strands; the rest get no work at all. Fewer strands are a little thicker.
func set_share(share: float) -> void:
	_asked = clampf(share, 0.0, 1.0)
	_share_out()


## How many strands, of how many bends: what a point of the picture can tell apart.
func _share_out() -> void:
	var part: float = 1.0
	for upto: float in BENDS:
		if _point < upto:
			part = BENDS[upto]
			break
	var points: int = mini(_points, maxi(7, roundi(_points * part)))
	if points != _points_shown:
		_points_shown = points
		_strands.multimesh.mesh = _bunch(points)
		_material.set_shader_parameter("bends", points)
	var full: float = _all * _share
	var most: float = _most * (1.0 if _is_beard else lerpf(2.6, 1.0, smoothstep(0.0005, 0.0010, _point)))  # a face that fills the picture has all the hair the page gives it; at arm's length the street's measure holds
	var n: float = minf(full, clampf(most * pow(0.00031 / _point, 1.0 if not _is_beard else 0.75), _most * 0.07, most * 2.2) / (2 * points - 2)) * _asked
	var bunches: int = maxi(1, int(n / BUNCH))
	if _strands.multimesh.visible_instance_count != bunches:
		_strands.multimesh.visible_instance_count = bunches
		_shadow.multimesh.visible_instance_count = maxi(1, int(full * (0.17 if _is_beard else 0.28) * sqrt(clampf(2.0 * n / full, 0.1, 1.0)) / BUNCH))
		_material.set_shader_parameter("width", _width * clampf(pow(full / maxf(n, 1.0), COVER), 1.0, 3.2))
		_material.set_shader_parameter("least", (0.62 if _is_beard else 0.85) * lerpf(1.3, 1.0, clampf(n / full * 3.0, 0.0, 1.0)))
	strands_shown = bunches * BUNCH
	triangles_shown = strands_shown * (points - 1) * 2


# A hair thinner than a point of the picture is drawn a point wide, so from further off fewer cover the same.
func _see(point: float) -> void:
	if absf(point / _point - 1.0) > 0.04:
		_point = maxf(point, 1e-6)
		_share_out()


## Called once a frame: where the head and the chest have turned to, from their places at rest.
## The simulated garment over the chest, or null.
func wear(cloth: PeopleCloth) -> void:
	if _sim != null:
		_sim.wear(cloth)


func follow(head: Transform3D, chest: Transform3D, world: Transform3D, poses: Array[Transform3D], joints: PackedVector3Array) -> void:
	_material.set_shader_parameter("head", head)
	_shadow_material.set_shader_parameter("head", head)
	var middle: Vector3 = head * _data.middle
	_material.set_shader_parameter("middle", middle)
	var camera: Camera3D = get_viewport().get_camera_3d() if is_inside_tree() else null
	if camera != null:  # a long lens brings nearer
		var half: float = camera.global_position.distance_to(world * middle) * tan(deg_to_rad(camera.fov * 0.5)) if camera.projection == Camera3D.PROJECTION_PERSPECTIVE else camera.size * 0.5
		_see(2.0 * half / maxf(get_viewport().get_visible_rect().size.y, 1.0))
	if _sim != null:
		_sim.follow(head, chest, world, poses, joints)
		for m: ShaderMaterial in [_material, _shadow_material]:
			m.set_shader_parameter("parts", [head, chest])
	elif _is_beard:
		_place_beard(head)


## Beards grow from a moving face.
func face(weights: PackedFloat32Array) -> void:
	if _is_beard:
		_beard_weights = weights.duplicate()


func settle() -> void:
	if _sim != null:
		_sim.restart()


func _place_beard(head: Transform3D) -> void:
	var count: int = _data.root_moves.size() / PeopleComposer.FACE.size()
	var from: PackedFloat32Array = _data.picture.get_data().to_float32_array()
	for g: int in count:
		var move: Vector3 = Vector3.ZERO
		for s: int in _beard_weights.size():
			if _beard_weights[s] != 0.0:
				move += _data.root_moves[s * count + g] * _beard_weights[s]
		for j: int in range(g * K * 4, (g + 1) * K * 4, 4):
			var p: Vector3 = head * (Vector3(from[j], from[j + 1], from[j + 2]) + move)
			from[j] = p.x
			from[j + 1] = p.y
			from[j + 2] = p.z
	_still.update(Image.create_from_data(K, count, false, Image.FORMAT_RGBAF, from.to_byte_array()))


func release() -> void:
	if _sim != null:
		_sim.release()
		_sim = null
