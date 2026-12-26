@warning_ignore_start("integer_division")
class_name PeopleHairSim
extends RefCounted
## The guides of one head of hair on the graphics card: buffers, and what changes every frame.

## Runs at once for whoever appears, so that nobody sees the hair come to rest: a second of falling.
const SETTLE: int = 60
const CALM: int = 14  # the first of them without swing: what began inside a shoulder only comes out of it
const PARTS: int = 2  # runs of the shader in a sixtieth of a second
const GUIDES: int = 640
const POINTS: int = 20

var texture: Texture2DRD = Texture2DRD.new()
var fields: Array[Texture3DRD] = [Texture3DRD.new(), Texture3DRD.new()]  # the head, what is round the chest

var _library: PeopleLibrary
var _firm: float
var _form: float
var _bones: PackedFloat32Array = PackedFloat32Array()
var _constants: PackedFloat32Array = PackedFloat32Array()
var _head: Transform3D
var _chest: Transform3D
var _world: Transform3D
var _world_before: Transform3D
var _head_before: Transform3D
var _chest_before: Transform3D
var _first: bool = true
var _alive: bool = true
var _due: bool = false
# only touched on the render thread
var _set: RID
var _person: RID
var _own: Array[RID] = []
var _worn: PeopleWorn = PeopleWorn.new()
var _round: int = 0


func _init(library: PeopleLibrary, data: PersonModel.Hair) -> void:
	_library = library
	_firm = str(data.style["firm"]).to_float()
	var curls: bool = str(data.style["curl"]).to_float() > 0.2 or str(data.style["points"]).to_float() > 28.0
	_form = 12.0 if curls else 4.0 if str(data.style["wave"]).to_float() > 0.3 else 2.0
	_constants.resize(16 * 5 + 4 * 3)
	_vector(80, Vector3(data.solid.head_box.x, data.solid.head_box.y, data.solid.head_box.z), data.solid.head_box.w)
	_vector(84, Vector3(data.solid.body_box.x, data.solid.body_box.y, data.solid.body_box.z), data.solid.body_box.w)
	_bones.resize(159 * 4)
	RenderingServer.call_on_render_thread(_create.bind(data.rest.to_byte_array(), data.room.to_byte_array(), data.begin.to_byte_array(), data.kin.to_byte_array(), data.solid))
	library.sims.append(self)


func _vector(at: int, v: Vector3, w: float) -> void:
	_constants[at] = v.x
	_constants[at + 1] = v.y
	_constants[at + 2] = v.z
	_constants[at + 3] = w


func _matrix(at: int, t: Transform3D) -> void:
	_vector(at, t.basis.x, 0.0)
	_vector(at + 4, t.basis.y, 0.0)
	_vector(at + 8, t.basis.z, 0.0)
	_vector(at + 12, t.origin, 1.0)


func restart() -> void:
	_first = true


## The simulated garment over the chest, or null: from now on hair falls on that.
func wear(drape: PeopleDrape) -> void:
	RenderingServer.call_on_render_thread(_wear.bind(drape))


func _wear(drape: PeopleDrape) -> void:
	if not _alive:
		return
	var rd: RenderingDevice = RenderingServer.get_rendering_device()
	var shared: Array[RID] = _library.field_box(rd)
	if drape == null or not drape.place.texture_rd_rid.is_valid():
		_worn.wear(rd, shared[1], shared[2], RID(), RID(), 0)
	else:
		_worn.wear(rd, shared[1], shared[2], drape.place.texture_rd_rid, drape.outward.texture_rd_rid, drape.corners())


## `poses`: every bone's place now; `joints`: where they are on the standing person.
func follow(head: Transform3D, chest: Transform3D, world: Transform3D, poses: Array[Transform3D], joints: PackedVector3Array) -> void:
	for b: int in 53:
		var t: Transform3D = poses[b].translated_local(-joints[b])
		var m: Basis = t.basis
		for r: int in 3:
			var o: int = (b * 3 + r) * 4
			_bones[o] = m.x[r]
			_bones[o + 1] = m.y[r]
			_bones[o + 2] = m.z[r]
			_bones[o + 3] = t.origin[r]
	_head = head
	_chest = chest
	_world = world
	_due = true


## Main thread, once a frame for those that moved. Returns what the render thread needs, or nothing.
func order(steps: int, wind: Vector3) -> Dictionary:
	if not _due:
		return {}
	_due = false
	# a movement that starts without blending throws the head across the room; the hair begins anew instead of flying after it
	if _first or _head_before.origin.distance_squared_to(_head.origin) > 0.0144 or _head_before.basis.y.dot(_head.basis.y) < 0.85 or _head_before.basis.z.dot(_head.basis.z) < 0.8 or _world_before.origin.distance_squared_to(_world.origin) > 1.0:
		_first = true
		_world_before = _world
		_head_before = _head
		_chest_before = _chest
	_matrix(0, _head_before)
	_matrix(16, _head)
	_matrix(32, _chest_before)
	_matrix(48, _chest)
	_matrix(64, _world.affine_inverse() * _world.interpolate_with(_world_before, 1.0 / (steps * PARTS)))  # the way walked since the last frame, shared among this frame's runs
	var local: Vector3 = _world.basis.inverse() * wind
	_vector(88, local.normalized(), local.length())
	_world_before = _world
	_head_before = _head
	_chest_before = _chest
	var o: Dictionary = {"sim": self, "constants": _constants.to_byte_array(), "bones": _bones.to_byte_array(), "first": _first, "steps": SETTLE if _first else steps}
	_first = false
	return o


func _create(rest: PackedByteArray, room: PackedByteArray, begin: PackedByteArray, kin: PackedByteArray, solid: PeopleWorn.Data) -> void:
	var rd: RenderingDevice = RenderingServer.get_rendering_device()
	_own = [rd.storage_buffer_create(rest.size(), rest), rd.storage_buffer_create(room.size(), room), rd.storage_buffer_create(rest.size() * 4), rd.storage_buffer_create(begin.size(), begin), rd.storage_buffer_create(kin.size(), kin), rd.storage_buffer_create(GUIDES * POINTS * 8)]
	_person = rd.uniform_buffer_create(_constants.size() * 4)
	var format: RDTextureFormat = RDTextureFormat.new()
	format.width = POINTS
	format.height = GUIDES
	format.format = RenderingDevice.DATA_FORMAT_R32G32B32A32_SFLOAT
	format.usage_bits = RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_CAN_UPDATE_BIT
	var picture: RID = rd.texture_create(format, RDTextureView.new(), [begin])
	var head: RID = PeopleWorn.draw_head(rd, _library.solid_box(rd), solid)
	_worn.create(rd, solid)
	var smooth: RDSamplerState = RDSamplerState.new()
	smooth.min_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
	smooth.mag_filter = RenderingDevice.SAMPLER_FILTER_LINEAR
	var sampler: RID = rd.sampler_create(smooth)
	var uniforms: Array[RDUniform] = []
	for i: int in 5:
		uniforms.append(_uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, i, _own[i]))
	uniforms.append(_uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, 9, _own[5]))
	uniforms.append(_uniform(RenderingDevice.UNIFORM_TYPE_UNIFORM_BUFFER, 5, _person))
	uniforms.append(_uniform(RenderingDevice.UNIFORM_TYPE_IMAGE, 6, picture))
	for i: int in 2:
		var u: RDUniform = _uniform(RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 7 + i, sampler)
		u.add_id(head if i == 0 else _worn.picture)
		uniforms.append(u)
	_set = rd.uniform_set_create(uniforms, _library.sim_shader(rd), 0)
	_own.append_array([picture, head, sampler])
	fields[0].texture_rd_rid = head
	fields[1].texture_rd_rid = _worn.picture
	texture.texture_rd_rid = picture


static func _uniform(type: RenderingDevice.UniformType, binding: int, id: RID) -> RDUniform:
	var u: RDUniform = RDUniform.new()
	u.uniform_type = type
	u.binding = binding
	u.add_id(id)
	return u


## Render thread: first what all of them fall on, then all heads of hair in one list.
static func run(orders: Array[Dictionary], shared: Array[RID], field: Array[RID], seconds: float) -> void:
	var rd: RenderingDevice = RenderingServer.get_rendering_device()
	var some: Array[Dictionary] = []
	var most: int = 0
	for o: Dictionary in orders:
		var sim: PeopleHairSim = o["sim"]
		if not sim._alive or not sim._set.is_valid():
			continue
		var constants: PackedByteArray = o["constants"]
		rd.buffer_update(sim._person, 0, constants.size(), constants)
		var bones: PackedByteArray = o["bones"]
		sim._worn.update(rd, bones)
		some.append(o)
		most = maxi(most, PeoplePack.count_of(o["steps"]))
	if some.is_empty():
		return
	rd.capture_timestamp("PeopleHair")
	var list: int = rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(list, field[0])
	for o: Dictionary in some:
		var sim: PeopleHairSim = o["sim"]
		sim._worn.stand(rd, list)
	rd.compute_list_end()
	list = rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(list, shared[0])
	for part: int in most * PARTS:
		for o: Dictionary in some:
			var sim: PeopleHairSim = o["sim"]
			var parts: int = PeoplePack.count_of(o["steps"]) * PARTS
			if part >= parts:
				continue
			var first: bool = o["first"] and part == 0
			var push: PackedByteArray = PackedFloat32Array([seconds + part / 120.0, sim._firm, sim._form, 1.0 if first else 0.0, float(part) / parts, float(part + 1) / parts, 1.0 if o["first"] and part < CALM * PARTS else 0.0, GUIDES,
				sim._round, 1.0 if (part + 1) % PARTS == 0 else 0.0, 1.0 if o["first"] else 0.0, 0.0]).to_byte_array()
			sim._round = 1 - sim._round
			rd.compute_list_bind_uniform_set(list, sim._set, 0)
			rd.compute_list_set_push_constant(list, push, push.size())
			rd.compute_list_dispatch(list, GUIDES / 32, 1, 1)
		rd.compute_list_add_barrier(list)
	rd.compute_list_end()
	rd.capture_timestamp("PeopleHairEnd")


func release() -> void:
	if not _library.sims.has(self):
		return
	_library.sims.erase(self)
	texture.texture_rd_rid = RID()
	for f: Texture3DRD in fields:
		f.texture_rd_rid = RID()
	RenderingServer.call_on_render_thread(_free.bind(self))


# Bound to itself, so it lives until the render thread has been here.
static func _free(sim: PeopleHairSim) -> void:
	sim._alive = false
	var rd: RenderingDevice = RenderingServer.get_rendering_device()
	if sim._set.is_valid() and rd.uniform_set_is_valid(sim._set):
		rd.free_rid(sim._set)
	for id: RID in sim._own + [sim._person]:
		rd.free_rid(id)
	sim._worn.free_all(rd)
	sim._own.clear()


# The numbers are kept in arrays: the render thread may come by after this node is gone.
static func free_shared(boxes: Array[Array]) -> void:
	var rd: RenderingDevice = RenderingServer.get_rendering_device()
	if rd == null:
		return
	for box: Array in boxes:
		for id: RID in box:
			rd.free_rid(id)
		box.clear()
