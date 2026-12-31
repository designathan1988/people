@warning_ignore_start("integer_division", "return_value_discarded")
class_name PersonView
extends Node3D
## One person in the scene. The game says where, in which movement, with which face and at which level; the rest happens here.

## Shown at the level asked for, for the first time.
signal shown

const HEAD: int = 11
const CHEST: int = 42
const NECK: int = 26
const PELVIS: int = 27

const BLINK: int = 0  # places in PeopleComposer.FACE
const JOY: int = 1
const SADNESS: int = 2
const ANGER: int = 3
const SURPRISE: int = 4
const BROW_RAISE: int = 5
const LOOK: int = 11  # and the ones after it

## How much of the actors' faces is seen under what face() asks for: 0 is the still face of the game's thirteen expressions.
var acting: float = 1.0
## Where the game has put a seat under who sits, about the person's own feet, so that clothes lie on it. Left empty, movements that sit bring a plain one the size of a stool, a car's seat or a saddle.
var seat: AABB = AABB()
var appearance: PersonAppearance
var level: int = -1

var _library: PeopleLibrary
var _model: PersonModel  # for close and near
var _far: PersonModel  # for medium and far
var _ticket: PeopleCrowd.Ticket
var _ticket_level: int = -1
var _there: float = 1.0  # how much of who stands in the crowd is seen while the level changes, point by point
var _going: PeopleCrowd.Ticket  # who stood there at the level before
var _going_there: float = 0.0
var _parts_leave: bool = false  # the crowd grows over the parts, then they go
var _changed_at: int = 0
var _skeleton: Skeleton3D
var _face: MeshInstance3D
var _body: MeshInstance3D
var _parts_level: int = -1
var _hair: PeopleHair
var _beard: PeopleHair
var _beard_moves: PersonModel.Hair  # this person's own: the place of the blink, which moves no beard, carries what the acted face does to it
var _weights: PackedFloat32Array = PackedFloat32Array()
var _shown_weights: PackedFloat32Array = PackedFloat32Array()
var _act: PeopleActing.Moment = PeopleActing.Moment.new()
var _next_act: PeopleActing.Moment = PeopleActing.Moment.new()
var _own_seconds: float = 0.0
var _solid: PeopleSolid  # who wears it, as clothes feel them; moves the clothes
var _skirts: Array[ShaderMaterial] = []  # they have to know where the legs are
var _neck_tilt: Quaternion = Quaternion.IDENTITY  # everybody holds the head a little their own way
var _head_tilt: Quaternion = Quaternion.IDENTITY
var _loft: float = 0.0  # how much higher the hands lie on the trousers this person wears
var _face_due: bool = false
var _turns: Array[Quaternion] = []
var _other: Array[Quaternion] = []
var _root: Transform3D = Transform3D.IDENTITY
var _clip: StringName = &"idle"
var _seconds: float = 0.0
var _next: StringName = &""
var _next_seconds: float = 0.0
var _blend: float = 0.0
var _hair_share: float = 1.0
var _was_shown: bool = false


func _init() -> void:
	_weights.resize(PeopleComposer.FACE.size())
	_turns.resize(PeopleMotion.BONES)
	_other.resize(PeopleMotion.BONES)


## Gives this node its person. Calling it again changes the person: clothes, face, hair.
func setup(library: PeopleLibrary, appearance_: PersonAppearance) -> void:
	var asked: int = level
	release()
	_library = library
	appearance = library.dressed(appearance_)
	if not library.model_ready.is_connected(_on_model_ready):
		library.model_ready.connect(_on_model_ready)
	level = asked if asked >= 0 else 2
	_own_seconds = fposmod(appearance.number("seed") * 3.7, 20.0)
	var h: PackedFloat32Array = PeopleComposer.habit(appearance.number("seed"))
	_neck_tilt = Quaternion(Vector3.BACK, h[6] * 0.022) * Quaternion(Vector3.UP, h[7] * 0.015)
	_head_tilt = Quaternion(Vector3.BACK, h[6] * 0.030) * Quaternion(Vector3.UP, h[7] * 0.022)
	var lofts: Dictionary[String, float] = PeopleMotion.LOFT_WOMEN if library.is_woman(appearance.body) and not library.is_child(appearance.body) else PeopleMotion.LOFT
	var below: Dictionary = appearance.garment("full")
	_loft = lofts.get(str((below if not below.is_empty() else appearance.garment("bottom")).get("name", "")), 0.0)
	_refresh()


## Where the person stands (feet on the ground, looking to +Z), and what they do. `blend` goes from the clip to the next one.
func pose(root: Transform3D, clip: StringName, seconds: float, next_clip: StringName = &"", next_seconds: float = 0.0, blend: float = 0.0) -> void:
	_root = root
	_clip = clip
	_seconds = seconds
	_next = next_clip
	_next_seconds = next_seconds
	_blend = blend if next_clip != &"" else 0.0
	_place()


## The thirteen expressions, 0 to 1, in the order of PeopleComposer.FACE. They lie on top of the acted face, which gives way to a feeling that is asked for.
## Cheapest just before pose(), which shows both at once.
func face(weights: PackedFloat32Array) -> void:
	_weights = weights.duplicate()
	_weights.resize(PeopleComposer.FACE.size())
	_face_due = true
	_show_due_face.call_deferred()


func _show_due_face() -> void:
	if _face_due:
		_show_face()


# The same as Person.express and Person.folding in studio/src/person.js.
func _show_face() -> void:
	_face_due = false
	if _face == null:
		return
	var actors: PeopleActing = _library.acting()
	var asked: float = 0.0
	for i: int in range(JOY, LOOK):
		asked = maxf(asked, _weights[i] if i <= SURPRISE else _weights[i] * 1.5)
	var much: float = acting * (1.0 - clampf(asked, 0.0, 1.0))
	var w: PackedFloat32Array = _weights.duplicate()
	var smile: float = clampf(w[JOY] * 0.9 - 0.12, 0.0, 1.15)
	var folds: PackedFloat32Array = PackedFloat32Array([smile, clampf(smile * 0.45 - 0.12, 0.0, 1.15), clampf((w[SURPRISE] + w[BROW_RAISE]) * 0.8 + w[SADNESS] * 0.3 - 0.08, 0.0, 1.15),
		clampf(w[ANGER] * 0.9 + w[SADNESS] * 0.3 - 0.08, 0.0, 1.15), maxf(w[ANGER] * 0.4, smile * 0.15)])
	if actors != null:
		if _act.modes.size() != actors.modes:
			_act.modes.resize(actors.modes)
		w[BLINK] = maxf(w[BLINK] - actors.blink(_act) * much, 0.0)  # the actors blink by themselves: two blinks at once do not close more
		for i: int in PeopleActing.FOLDS:
			folds[i] = minf(1.15, folds[i] + _act.folds[i] * much)
		for i: int in actors.modes:
			w.append(_act.modes[i] * much)
	if _shown_weights.size() != w.size():
		_shown_weights = PackedFloat32Array()
		_shown_weights.resize(w.size())
		_shown_weights.fill(-9.0)
	for i: int in mini(w.size(), _face.get_blend_shape_count()):
		if absf(w[i] - _shown_weights[i]) > 0.001:
			_face.set_blend_shape_value(i, w[i])
			_shown_weights[i] = w[i]
	_face.set_instance_shader_parameter(&"fold", Vector4(folds[0], folds[1], folds[2], folds[3]))
	_face.set_instance_shader_parameter(&"sneer", folds[4])
	if _beard != null:
		_grow_with_face(much)


# The roots of a beard go with the acted face.
func _grow_with_face(much: float) -> void:
	var moved: PackedVector3Array = _beard_moves.root_moves
	_beard_moves.root_moves = PackedVector3Array()  # so that writing copies nothing
	var count: int = moved.size() / PeopleComposer.FACE.size()
	for g: int in count:
		moved[g] = Vector3.ZERO
	for i: int in _beard_moves.acted.size():
		var v: float = _act.modes[_beard_moves.acted[i]] * much
		if absf(v) < 0.01:
			continue
		var o: int = i * count
		for g: int in count:
			moved[g] += _beard_moves.act_moves[o + g] * v
	_beard_moves.root_moves = moved
	var w: PackedFloat32Array = _weights.duplicate()
	w[BLINK] = 1.0
	_beard.face(w)


## 0 close, 1 near, 2 medium, 3 far.
func set_level(level_: int) -> void:
	level_ = clampi(level_, 0, 3)
	if level_ == level:
		return
	level = level_
	if _library != null:
		_refresh()


## Of all the strands, how many are drawn (0 to 1) when close. For very slow machines, or a face that fills only part of the picture.
func set_hair_share(share: float) -> void:
	_hair_share = clampf(share, 0.02, 1.0)
	_share_hair()


## Lets go of everything the library lent. The node stays and can be set up again.
func release() -> void:
	_drop_parts()
	_drop_ticket()
	_let_go_models()
	if _library != null and _library.model_ready.is_connected(_on_model_ready):
		_library.model_ready.disconnect(_on_model_ready)
	_library = null


func _notification(what: int) -> void:
	if what == NOTIFICATION_PREDELETE and is_instance_valid(_library):
		release()


func is_composed() -> bool:
	return _parts_level == level if level < 2 else _ticket_level == level


## Triangles of skin, clothes and strands now drawn for this person.
func count_triangles() -> int:
	var n: int = 0
	if _parts_level >= 0:
		for part: MeshInstance3D in [_face, _body]:
			var mesh: ArrayMesh = part.mesh
			for i: int in mesh.get_surface_count():
				n += mesh.surface_get_array_index_len(i) / 3
		for h: PeopleHair in [_hair, _beard]:
			n += h.triangles_shown if h != null else 0
	return n


## Strands of hair and beard now drawn for this person.
func count_strands() -> int:
	var n: int = 0
	for h: PeopleHair in [_hair, _beard]:
		n += h.strands_shown if h != null else 0
	return n


func _on_model_ready(model: PersonModel) -> void:
	if model == _model or model == _far:
		_refresh()


# Shows the level asked for, or the best there is until the person is composed. The crowd's points come and go one by one over what else shows the person.
func _refresh() -> void:
	if level < 2 and _model == null:
		_model = _library.acquire(appearance, true)
	elif level >= 2 and _far == null:
		_far = _library.acquire(appearance, false)
	if level < 2 and _model.ready:
		_parts_leave = false
		var fresh: bool = _parts_level < 0
		_make_parts()
		if _ticket != null and fresh:
			_send_away()
		elif _ticket != null:
			_drop_ticket()
	else:
		var wanted: int = maxi(level, 2)
		if _ticket_level != wanted:
			var look: Array = _library.crowd_look(appearance, _far, wanted)
			if not look.is_empty():
				var over: bool = _ticket != null or _parts_level >= 0
				_send_away()
				_ticket = _library.crowd.join(_library.look_key(appearance) + str(wanted), look)
				_ticket_level = wanted
				_there = 0.0 if over and _library.blend_seconds > 0.0 else 1.0
				_changed_at = Time.get_ticks_msec()
		_parts_leave = level >= 2 and _ticket_level == level  # until then who was near stays as they were
		if _parts_leave and _there >= 1.0:
			_drop_near()
	_place()
	if not _was_shown and (_ticket != null and level >= 2 or _parts_level >= 0):
		_was_shown = true
		shown.emit()


# Who stood in the crowd goes, point by point, under what is there now.
func _send_away() -> void:
	if _going != null:
		_library.crowd.leave(_going)
		_going = null
	if _ticket == null:
		return
	if _library.blend_seconds > 0.0:
		_going = _ticket
		_going_there = _there
		_changed_at = Time.get_ticks_msec()
	else:
		_library.crowd.leave(_ticket)
	_ticket = null
	_ticket_level = -1


func _drop_near() -> void:
	_parts_leave = false
	_drop_parts()
	if _model != null:
		_library.let_go(_model)
		_model = null


# How far the change of level has come. Between two levels of the crowd the new one is whole before the old one goes: there is never a hole.
func _change() -> void:
	var on: float = clampf((Time.get_ticks_msec() - _changed_at) / maxf(_library.blend_seconds * 1000.0, 1.0), 0.0, 1.0)
	if _ticket != null and _there < 1.0:
		_there = on
		if _there >= 1.0:
			if _parts_leave:
				_drop_near()
			if _going != null:
				_library.crowd.leave(_going)
				_going = null
	elif _going != null:
		_going_there = 1.0 - on
		if on >= 1.0:
			_library.crowd.leave(_going)
			_going = null


func _let_go_models() -> void:
	for m: PersonModel in [_model, _far]:
		if m != null:
			_library.let_go(m)
	_model = null
	_far = null


func _drop_ticket() -> void:
	if _going != null:
		_library.crowd.leave(_going)
		_going = null
	if _ticket != null:
		_library.crowd.leave(_ticket)
		_ticket = null
		_ticket_level = -1


func _drop_parts() -> void:
	for h: PeopleHair in [_hair, _beard]:
		if h != null:
			h.release()
	_hair = null
	_beard = null
	_beard_moves = null
	_skirts.clear()
	_drop_cloths()
	if _skeleton != null:
		_skeleton.queue_free()
		_skeleton.visible = false
	_skeleton = null
	_face = null
	_body = null
	_parts_level = -1


func _drop_cloths() -> void:
	if _solid != null:
		_solid.release()
	_solid = null


func _make_parts() -> void:
	if _parts_level == level:
		return
	if _skeleton == null:
		_skeleton = _new_skeleton()
		add_child(_skeleton)
		_face = MeshInstance3D.new()
		_body = MeshInstance3D.new()
		var skin: Skin = _skeleton.create_skin_from_rest_transforms()
		for part: MeshInstance3D in [_face, _body]:
			part.skin = skin
			part.custom_aabb = AABB(Vector3(-1.2, -0.2, -1.2), Vector3(2.4, 2.8, 2.4))
			_skeleton.add_child(part)
			part.skeleton = part.get_path_to(_skeleton)
		if _model.hair != null:
			_hair = PeopleHair.new()
			_skeleton.add_child(_hair)
			_hair.setup(_library, _model, appearance, false)
		if _model.beard != null:
			_beard = PeopleHair.new()
			_skeleton.add_child(_beard)
			_beard_moves = _model.beard.apart()
			var grown: PersonModel = PersonModel.new()
			grown.beard = _beard_moves
			grown.scale = _model.scale
			_beard.setup(_library, grown, appearance, true)
	var before: Dictionary[String, Material] = {}
	for part: MeshInstance3D in [_face, _body]:
		if part.mesh != null:
			for i: int in part.mesh.get_surface_count():
				var known: ArrayMesh = part.mesh
				before[known.surface_get_name(i)] = part.get_surface_override_material(i)
	_face.mesh = _model.mesh(level, true)
	_body.mesh = _model.mesh(level, false)
	_skirts.clear()
	_drop_cloths()
	var over: PeopleCloth = null
	var worn: Array[PeopleCloth] = []
	var looks: Array[ShaderMaterial] = []
	for part: MeshInstance3D in [_face, _body]:
		var mesh: ArrayMesh = part.mesh
		for i: int in mesh.get_surface_count():
			var name_: String = mesh.surface_get_name(i)
			var look: ShaderMaterial = before[name_] if before.has(name_) else _library.material(name_, appearance)
			if name_ == "eye":
				look.set_shader_parameter("iris_wide", _model.iris_wide)
			part.set_surface_override_material(i, look)
			if _model.laps.has(name_):
				look.set_shader_parameter("lap", _model.laps[name_])
				look.set_shader_parameter("leg_radius", _model.leg_radii)
				_skirts.append(look)
			if name_.begins_with("cloth_"):
				var weighty: bool = _library.can_move_cloth() and _model.cloths[level].has(name_)
				look.set_shader_parameter("draped", weighty)
				if weighty:
					var made: PeopleCloth.Data = _model.cloths[level][name_]
					var d: PeopleCloth = PeopleCloth.new(made)
					worn.append(d)
					if name_ == PeopleComposer.CLOTH["top"] or name_ == PeopleComposer.CLOTH["full"]:
						over = d
					looks.append(look)
	if not worn.is_empty():
		_solid = PeopleSolid.new(_library, _model, worn)
		for i: int in worn.size():  # their pictures exist only now
			looks[i].set_shader_parameter("cloth_place", worn[i].place)
			looks[i].set_shader_parameter("cloth_way", worn[i].outward)
	if _hair != null:
		_hair.wear(over)
	_parts_level = level
	_share_hair()
	_shown_weights = PackedFloat32Array()
	_show_face()


func _share_hair() -> void:
	if level == 0 and _hair != null:
		_library.strands(_model.hair.cut).need(1.0)
	for h: PeopleHair in [_hair, _beard]:
		if h != null:
			h.set_share(_hair_share if level == 0 or h == _beard else minf(_hair_share, 1.0 / 3.0))  # a third of a beard would be single black dots on bare skin


func _seat() -> AABB:
	return seat if seat.size.y > 0.0 else _library.motion_of(appearance.body).seat(_next if _blend > 0.5 else _clip, _model.joints)


func _new_skeleton() -> Skeleton3D:
	var s: Skeleton3D = Skeleton3D.new()
	var names: PackedStringArray = _library.bone_names()
	for n: String in names:
		s.add_bone(n)
	var parents: Array = _library.parents()
	for i: int in names.size():
		var p: int = int(str(parents[i]).to_float())
		if p >= 0:
			s.set_bone_parent(i, p)
		var at: Vector3 = _model.joints[i] - (_model.joints[p] if p >= 0 else Vector3.ZERO)
		s.set_bone_rest(i, Transform3D(Basis.IDENTITY, at))
		s.set_bone_pose_position(i, at)
	return s


func _place() -> void:
	if _library == null:
		return
	var size: float = appearance.stature
	var at: Transform3D = _root.scaled_local(Vector3(size, size, size)).translated_local(Vector3(0.0, -_library.ground_of(appearance.body), 0.0))
	if _going != null or _there < 1.0:
		_change()
	if _ticket != null or _going != null:
		var row: float = _library.crowd_row(appearance.body, _clip, _seconds)
		var next_row: float = _library.crowd_row(appearance.body, _next, _next_seconds) if _blend > 0.0 else row
		if _ticket != null:
			_library.crowd.place(_ticket, at, row, next_row, _blend, _there)
		if _going != null:
			_library.crowd.place(_going, at, row, next_row, _blend, _going_there)
	if _parts_level < 0:
		return
	if is_inside_tree():
		global_transform = at
	else:
		transform = at
	var motion: PeopleMotion = _library.motion_of(appearance.body)
	var ways: Vector3 = _library.ways_of(appearance.body)
	ways.z += _loft * _model.joints[PELVIS].y / 0.95
	var hip: Vector3 = motion.lived(_clip, _turns, motion.sample(_clip, _seconds, _turns), _model.joints, ways)
	if _blend > 0.0:
		hip = hip.lerp(motion.lived(_next, _other, motion.sample(_next, _next_seconds, _other), _model.joints, ways), _blend)
		for b: int in PeopleMotion.BONES:
			_turns[b] = _turns[b].slerp(_other[b], _blend)
	_turns[NECK] *= _neck_tilt
	_turns[HEAD] *= _head_tilt
	for b: int in PeopleMotion.BONES:
		_skeleton.set_bone_pose_rotation(b, _turns[b])
	if acting > 0.0 and _library.acting() != null:
		var actors: PeopleActing = _library.acting()
		var woman: bool = _library.is_woman(appearance.body)
		actors.sample(_clip, woman, motion.within(_clip, _seconds), motion.clip(_clip).loops, _seconds, _own_seconds, _act)
		if _blend > 0.0:
			actors.sample(_next, woman, motion.within(_next, _next_seconds), motion.clip(_next).loops, _next_seconds, _own_seconds, _next_act)
			PeopleActing.mix(_act, _next_act, _blend)
	_show_face()
	_skeleton.set_bone_pose_position(PELVIS, _skeleton.get_bone_rest(PELVIS).origin + hip * (_model.joints[PELVIS].y / motion.rest_height))
	if not _skirts.is_empty():
		var legs: PackedVector3Array = PackedVector3Array()
		for b: int in PeopleComposer.LEGS:
			legs.append(_skeleton.get_bone_global_pose(b).origin)
		for look: ShaderMaterial in _skirts:
			look.set_shader_parameter("legs", legs)
	var poses: Array[Transform3D] = []
	if _solid != null or _hair != null:
		for b: int in PeopleMotion.BONES:
			poses.append(_skeleton.get_bone_global_pose(b))
		if _solid != null:
			_solid.seat = _seat()
			_solid.follow(poses, at, _skeleton)
	if _hair == null and _beard == null:
		return
	var head: Transform3D = _skeleton.get_bone_global_pose(HEAD).translated_local(-_model.joints[HEAD])
	var chest: Transform3D = _skeleton.get_bone_global_pose(CHEST).translated_local(-_model.joints[CHEST])
	if _hair != null:
		_hair.follow(head, chest, at, poses, _model.joints)
	if _beard != null:
		_beard.follow(head, chest, at, poses, _model.joints)
