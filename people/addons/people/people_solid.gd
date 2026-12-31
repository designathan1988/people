@warning_ignore_start("integer_division", "return_value_discarded")
class_name PeopleSolid
extends RefCounted
## A person as clothes feel them, on the graphics card: the whole surface as it stands now, the floor, the seat, and the garments worn, which it moves. The same as studio/src/solid.js and the end of outfit.js.

const BONES: int = 53
const PELVIS: int = 27
const MOMENTS: int = 5  # poses told at once: the standing person and four on the way into the pose; else the one before and the one now
const BUCKETS: int = 32768
const SIT: int = 30  # sixtieths of a second for a seat to come up under who sits
const PACE: float = 0.02  # nobody walks into a pose faster than that, metres in a sixtieth of a second
const SKIN: int = 48  # bytes a point of the skin takes
const FINGERS: PackedInt32Array = [12, 13, 14, 15, 16, 17, 20, 21, 22, 23, 24, 25, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 45, 46, 47, 48, 49, 50]
const THICK: float = 0.007  # a finger is thinner than the way from thread to thread: for cloth it is this much thicker, metres

enum { CLEAR = 0, STAND = 1, GAP = 2, FREE = 3, KEEP = 4, CARRY = 5, THREADS = 8, BEND = 9, EVEN = 11, LAST = 12, WEAR = 14, SHOW = 15 }
const MOST: int = 128  # steps told at once
# what is done with a garment that is put on, and in every step: how, from which stretch, to which, what else
const MADE: Array[Vector4i] = [Vector4i(GAP, 0, 3, 0), Vector4i(FREE, 3, 4, 0), Vector4i(FREE, 4, 3, 0), Vector4i(FREE, 3, 4, 0), Vector4i(FREE, 4, 3, 0), Vector4i(KEEP, 3, 0, 0)]
const SMALL: Array[Vector4i] = [Vector4i(THREADS, 3, 4, 0), Vector4i(THREADS, 4, 3, 0), Vector4i(THREADS, 3, 4, 0), Vector4i(THREADS, 4, 3, 1), Vector4i(BEND, 3, 4, 0), Vector4i(THREADS, 4, 3, 0), Vector4i(THREADS, 3, 4, 0), Vector4i(THREADS, 4, 3, 0), Vector4i(THREADS, 3, 4, 1), Vector4i(BEND, 4, 3, 0)]  # two small steps, there and back
const AFTER: Array[Vector4i] = [Vector4i(EVEN, 1, 4, 0), Vector4i(EVEN, 4, 1, 0), Vector4i(EVEN, 1, 4, 0), Vector4i(EVEN, 4, 1, 0), Vector4i(LAST, 1, 0, 0)]

var cloths: Array[PeopleCloth] = []
## Where the person sits, about their own feet; no size: nowhere, or by itself where the movement asks for one.
var seat: AABB = AABB()

var _library: PeopleLibrary
var _model: PersonModel
var _poses: PackedFloat32Array = PackedFloat32Array()
var _now: PackedFloat32Array = PackedFloat32Array()
var _before: PackedFloat32Array = PackedFloat32Array()
var _world: Transform3D
var _world_before: Transform3D
var _hip: Transform3D
var _hip_before: Transform3D
var _steps: int = 0  # on the way from standing into the pose
var _first: bool = true  # clothes have to be put on anew
var _walking: bool = false  # and the way into the pose is worked out
var _due: bool = false
var _alive: bool = true
var _rise: float = 0.0
var _sat: AABB = AABB()
var _floor: float = 0.0
# only touched on the render thread
var _set: RID
var _own: Array[RID] = []
var _count: int = 0
var _asked: Array[Dictionary] = []  # for each garment: what was asked of the graphics card, ready to be asked again


## The skin for cloth to lie on, worked out once for a shape on a worker thread. The same as build in solid.js.
static func skin_of(store: PeopleStore, p: PackedVector3Array, stands: PackedInt32Array) -> PackedByteArray:
	var n: int = store.solid.size()
	var at: PackedVector3Array = PackedVector3Array()
	var out: PackedVector3Array = PackedVector3Array()
	at.resize(n)
	out.resize(n)
	for i: int in n:
		at[i] = p[store.solid[i]]
	for q: int in store.groove_at.size():  # cloth lies over the groove between the buttocks, never in it
		var i: int = store.groove[q * 3]
		at[i].z = minf(at[i].z, lerpf(p[store.solid[store.groove[q * 3 + 1]]].z, p[store.solid[store.groove[q * 3 + 2]]].z, store.groove_at[q] / 255.0))
	for i: int in range(0, store.solid_faces.size(), 3):
		var a: int = store.solid_faces[i]
		var b: int = store.solid_faces[i + 1]
		var c: int = store.solid_faces[i + 2]
		var f: Vector3 = (at[b] - at[a]).cross(at[c] - at[a])
		out[a] += f
		out[b] += f
		out[c] += f
	var raw: PackedByteArray = PackedByteArray()
	raw.resize(n * SKIN)
	for i: int in n:
		var o: int = i * SKIN
		var v: int = store.solid[i] * 4
		var way: Vector3 = out[i].normalized()
		for k: int in 4:
			if FINGERS.has(store.bones[v + k]):
				at[i] += way * (THICK * store.shares[v + k] / 65535.0)
		if i < stands.size():  # a foot is as thick as its shoe
			at[i] += way * (stands[i] * 0.00025)
		var told: PackedFloat32Array = PackedFloat32Array([at[i].x, at[i].y, at[i].z, float(store.solid_part[i]), way.x, way.y, way.z, 0.0])
		for k: int in 8:
			raw.encode_float(o + k * 4, told[k])
		for k: int in 4:
			raw[o + 32 + k] = store.bones[v + k]
			raw.encode_u16(o + 36 + k * 2, store.shares[v + k])
		raw.encode_u32(o + 44, store.solid_ring_from[i])
	return raw


func _init(library: PeopleLibrary, model: PersonModel, worn: Array[PeopleCloth]) -> void:
	_library = library
	_model = model
	cloths = worn
	_floor = library.ground_of(model.appearance.body)
	_poses.resize(BONES * 12 * MOMENTS)
	RenderingServer.call_on_render_thread(_create)
	library.solids.append(self)


## Clothes are put on anew with the next pose.
func restart() -> void:
	_first = true


static func _rows(into: PackedFloat32Array, from: int, b: int, t: Transform3D) -> void:
	var m: Basis = t.basis
	for r: int in 3:
		var o: int = from + (b * 3 + r) * 4
		into[o] = m.x[r]
		into[o + 1] = m.y[r]
		into[o + 2] = m.z[r]
		into[o + 3] = t.origin[r]


## `poses`: every bone's place now; `skeleton`: the same with its turns.
func follow(poses: Array[Transform3D], world: Transform3D, skeleton: Skeleton3D) -> void:
	_now.resize(BONES * 12)
	for b: int in BONES:
		_rows(_now, 0, b, poses[b].translated_local(-_model.joints[b]))
	_hip = poses[PELVIS].translated_local(-_model.joints[PELVIS])
	_world = world
	if _first or _hip_before.origin.distance_squared_to(_hip.origin) > 0.0225 or _hip_before.basis.y.dot(_hip.basis.y) < 0.8 or _world_before.origin.distance_squared_to(_world.origin) > 1.0:
		_walk(poses, skeleton)
	_due = true


# Clothes are put on the standing person, where they are made to fit, and both walk from there into the pose. The same as dress in outfit.js.
func _walk(poses: Array[Transform3D], skeleton: Skeleton3D) -> void:
	_first = false
	_walking = true
	var joints: PackedVector3Array = _model.joints
	var far: float = 0.0
	for b: int in BONES:
		far = maxf(far, (poses[b].origin - poses[PELVIS].origin - joints[b] + joints[PELVIS]).length())
	_steps = clampi(ceili(far / PACE), 6, MOST - SIT - 2)
	for b: int in BONES:
		_rows(_poses, 0, b, Transform3D.IDENTITY)
	for k: int in range(1, MOMENTS):
		var part: float = float(k) / (MOMENTS - 1)
		var there: Array[Transform3D] = []
		there.resize(BONES)
		for b: int in _library.bones_down():
			var up: int = skeleton.get_bone_parent(b)
			var own: Transform3D = Transform3D(Basis(Quaternion.IDENTITY.slerp(skeleton.get_bone_pose_rotation(b), part)), skeleton.get_bone_rest(b).origin.lerp(skeleton.get_bone_pose_position(b), part))
			there[b] = own if up < 0 else there[up] * own
			_rows(_poses, k * BONES * 12, b, there[b].translated_local(-joints[b]))


static func _put(into: PackedFloat32Array, v: Vector3, w: float) -> void:
	into.append_array([v.x, v.y, v.z, w])


# In how many steps the body gets from the pose before to this one: after a picture that took long, in as many as cloth can follow.
func _far() -> int:
	var far: float = 0.0
	for b: int in BONES:
		var j: Vector3 = _model.joints[b]
		var d: Vector3 = Vector3.ZERO
		for r: int in 3:
			var o: int = (b * 3 + r) * 4
			d[r] = (_now[o] - _before[o]) * j.x + (_now[o + 1] - _before[o + 1]) * j.y + (_now[o + 2] - _before[o + 2]) * j.z + _now[o + 3] - _before[o + 3]
		far = maxf(far, d.length())
	return clampi(ceili(far / PACE), 3, 40)


## Main thread, once a frame for those that moved. `late`: the picture before took long.
func order(steps: int, wind: Vector3, seconds: float, late: bool) -> Dictionary:
	if not _due:
		return {}
	_due = false
	if seat != _sat:
		_sat = seat
		_rise = 2.0 if seat.size.y > 0.0 else 0.0
	var turns: Array[Vector3] = []  # for each step: the moment before, the moment now, how far below its place the seat is
	var last: float = MOMENTS - 1.0
	var first: bool = _walking
	if first:
		_world_before = _world
		for i: int in _steps + 1:
			turns.append(Vector3(maxi(0, i - 1) * last / _steps, i * last / _steps, 9.0))
		for i: int in (SIT if seat.size.y > 0.0 else 1):
			turns.append(Vector3(last, last, 1.0 - float(i + 1) / SIT))
		_rise = 0.0
	else:
		if late:
			steps = _far()
		_poses = _before.duplicate()
		_poses.append_array(_now)
		for i: int in steps:
			_rise = maxf(0.0, _rise - 1.0 / SIT)
			turns.append(Vector3(float(i) / steps, float(i + 1) / steps, _rise))
	var there: Basis = _world.basis.inverse()
	var person: PackedFloat32Array = PackedFloat32Array()
	_put(person, there * wind, seconds)
	_put(person, (there * (_world_before.origin - _world.origin) * (0.25 / steps)).limit_length(0.02), _floor)  # a quarter of the person's own way through the world is left for the cloth to feel
	_put(person, seat.position, 0.0)
	_put(person, seat.end, 1.0 if seat.size.y > 0.0 else 0.0)
	for t: Vector3 in turns:
		_put(person, t, 0.0)
	var o: Dictionary = {"solid": self, "poses": _poses.to_byte_array(), "person": person.to_byte_array(), "first": first, "steps": turns.size()}
	_before = _now.duplicate()
	_hip_before = _hip
	_world_before = _world
	_walking = false
	_poses.resize(BONES * 12 * MOMENTS)
	return o


func _create() -> void:
	var rd: RenderingDevice = RenderingServer.get_rendering_device()
	var shader: RID = _library.cloth_shader(rd)
	var skin: PackedByteArray = _model.solid
	_count = skin.size() / SKIN
	var ring: PackedInt32Array = _library.solid_ring().duplicate()
	var all: int = _count
	for c: PeopleCloth in cloths:
		_asked.append({} as Dictionary[Vector4i, PackedByteArray])
		c.create(rd, shader)
		if not c.data.over:
			ring.append_array(c.data.faces)
			all += c.data.count
	var bytes: PackedByteArray = ring.to_byte_array()
	_own = [rd.storage_buffer_create(BONES * 48 * MOMENTS), rd.uniform_buffer_create(64 + MOST * 16), rd.storage_buffer_create(skin.size(), skin), rd.storage_buffer_create(bytes.size(), bytes), rd.storage_buffer_create(all * 16), rd.storage_buffer_create(all * 16), rd.storage_buffer_create(BUCKETS * 4), rd.storage_buffer_create(all * 4)]
	var uniforms: Array[RDUniform] = []
	for i: int in _own.size():
		uniforms.append(PeopleHairSim._uniform(RenderingDevice.UNIFORM_TYPE_UNIFORM_BUFFER if i == 1 else RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, i, _own[i]))
	_set = rd.uniform_set_create(uniforms, shader, 1)


# One thing for one garment, or for the body itself.
func _do(rd: RenderingDevice, list: int, which: int, q: Vector4i, step: int, size: int) -> void:
	var c: PeopleCloth = cloths[which]
	var key: Vector4i = Vector4i(q.x | step << 8, q.y, q.z, q.w)
	if not _asked[which].has(key):
		var over: bool = c.data.over and q.x != GAP and cloths.any(func(x: PeopleCloth) -> bool: return not x.data.over)
		_asked[which][key] = PackedInt32Array([q.x, c.data.count, q.y, q.z, q.w, c.data.corners, _count, 1 if over else 0, step, _library.solid_ring().size()]).to_byte_array()
	var push: PackedByteArray = _asked[which][key]
	c.bind(rd, list)
	rd.compute_list_bind_uniform_set(list, _set, 1)
	rd.compute_list_set_push_constant(list, push, push.size())
	rd.compute_list_dispatch(list, (size + 63) / 64, 1, 1)


static func _each(rd: RenderingDevice, list: int, all: Array[PeopleSolid], over: bool, q: Vector4i, step: int, putting_on: Dictionary = {}) -> void:
	var busy: bool = false
	for s: PeopleSolid in all:
		for i: int in s.cloths.size():
			if s.cloths[i].data.over == over:
				s._do(rd, list, i, q if not putting_on.has(s) else Vector4i(q.x, q.y, q.z, 1), step, s.cloths[i].data.count)
				busy = true
	if busy:
		rd.compute_list_add_barrier(list)


## Render thread: everybody's clothes in one list, whatever does not wait for something else side by side.
static func run(orders: Array[Dictionary], shared: Array[RID]) -> void:
	var rd: RenderingDevice = RenderingServer.get_rendering_device()
	var some: Array[PeopleSolid] = []
	var steps: PackedInt32Array = PackedInt32Array()
	var new: Array[PeopleSolid] = []
	var putting_on: Dictionary[PeopleSolid, bool] = {}
	var most: int = 0
	for o: Dictionary in orders:
		var s: PeopleSolid = o["solid"]
		if not s._alive or not s._set.is_valid() or not s.cloths.all(func(c: PeopleCloth) -> bool: return c.ready(rd)):
			continue
		var poses: PackedByteArray = o["poses"]
		rd.buffer_update(s._own[0], 0, poses.size(), poses)
		var person: PackedByteArray = o["person"]
		rd.buffer_update(s._own[1], 0, person.size(), person)
		some.append(s)
		steps.append(PeoplePack.count_of(o["steps"]))
		most = maxi(most, steps[-1])
		if o["first"]:
			new.append(s)
			putting_on[s] = true
	if some.is_empty():
		return
	rd.capture_timestamp("PeopleCloth")
	var list: int = rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(list, shared[0])
	if not new.is_empty():
		_stand(rd, list, new, 0)  # the first step is the standing person
		for q: Vector4i in MADE:
			_each(rd, list, new, false, q, 0)
			_each(rd, list, new, true, q, 0)
	for step: int in most:
		var all: Array[PeopleSolid] = some
		if most > 1:
			all = []
			for i: int in some.size():
				if steps[i] > step:
					all.append(some[i])
		_stand(rd, list, all, step)
		for over: bool in [false, true]:  # what is worn beneath has found its place before what is worn over it
			_each(rd, list, all, over, Vector4i(CARRY, 0, 3, 0), step, putting_on if step == 0 else {})
			for two: int in 2:
				for q: Vector4i in SMALL:
					_each(rd, list, all, over, q if two == 0 or q.x != BEND or q.y != 4 else Vector4i(BEND, 4, 3, 1), step)  # the last one makes room for what the body pushes out
			for q: Vector4i in AFTER:
				_each(rd, list, all, over, q, step)
			if over:
				continue
			for s: PeopleSolid in all:
				if s.cloths.size() > 1:
					for i: int in s.cloths.size():
						if not s.cloths[i].data.over:
							s._do(rd, list, i, Vector4i(WEAR, 0, 0, 0), step, s.cloths[i].data.count)
			rd.compute_list_add_barrier(list)
	for s: PeopleSolid in some:
		for i: int in s.cloths.size():
			s._do(rd, list, i, Vector4i(SHOW, 0, 0, 0), 0, s.cloths[i].data.corners)
	rd.compute_list_end()
	rd.capture_timestamp("PeopleClothEnd")


# The skin of all of them where it is at that step.
static func _stand(rd: RenderingDevice, list: int, all: Array[PeopleSolid], step: int) -> void:
	for what: int in [CLEAR, STAND]:
		for s: PeopleSolid in all:
			s._do(rd, list, 0, Vector4i(what, 0, 0, 0), step, BUCKETS if what == CLEAR else s._count)
		rd.compute_list_add_barrier(list)


func release() -> void:
	if not _library.solids.has(self):
		return
	_library.solids.erase(self)
	for c: PeopleCloth in cloths:
		c.release()
	RenderingServer.call_on_render_thread(_free.bind(self))


# Bound to itself, so it lives until the render thread has been here.
static func _free(s: PeopleSolid) -> void:
	var rd: RenderingDevice = RenderingServer.get_rendering_device()
	s._alive = false
	for c: PeopleCloth in s.cloths:
		c.free_all(rd)
	if s._set.is_valid() and rd.uniform_set_is_valid(s._set):
		rd.free_rid(s._set)
	s._set = RID()
	for r: RID in s._own:
		if r.is_valid():
			rd.free_rid(r)
	s._own.clear()
