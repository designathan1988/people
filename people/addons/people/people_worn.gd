@warning_ignore_start("integer_division", "return_value_discarded")
class_name PeopleWorn
extends RefCounted
## What hair lies on, as pictures of space on the graphics card: the head by itself, worked out once, and round the chest skin and simulated clothes as they stand in each moment.
## The points are gathered by the composer. The same as studio/src/worn.js.

const HEAD: Vector3i = Vector3i(40, 48, 46)
const BODY: Vector3i = Vector3i(53, 48, 30)
const SPREAD: int = 7  # cells the inside is filled beyond the surface


class Data:
	var head: PackedFloat32Array = PackedFloat32Array()
	var points: PackedByteArray = PackedByteArray()  # skin, then clothes: 24 bytes each
	var skin: int
	var cloth: int
	var head_box: Vector4  # lowest corner and the size of a cell
	var body_box: Vector4
	var middle: Vector4
	var top: float


var picture: RID

var _data: Data
var _at: RID
var _points: RID
var _bones: RID
var _none: RID
var _sampler: RID
var _set: RID
var _corners: int = 0
var _room: int = 0


static func _add(d: Data, p: Vector3, n: Vector3, bones: PackedInt32Array, shares: PackedInt32Array, at: int) -> void:
	var o: int = d.points.size()
	d.points.resize(o + 24)
	d.points.encode_float(o, p.x)
	d.points.encode_float(o + 4, p.y)
	d.points.encode_float(o + 8, p.z)
	for e: int in 3:
		d.points.encode_s8(o + 12 + e, roundi(clampf(n[e], -1.0, 1.0) * 127.0))
	for e: int in 4:
		d.points[o + 16 + e] = bones[at + e]
		d.points[o + 20 + e] = roundi(shares[at + e] / 257.0)


static func gather(store: PeopleStore, p: PackedVector3Array, n: PackedVector3Array, joints: PackedVector3Array, head_scale: float, worn: Array[Dictionary]) -> Data:
	var d: Data = Data.new()
	var size: float = joints[11].y / 1.5
	d.body_box = Vector4(-0.42 * size, 0.86 * size, -0.24 * size + joints[42].z, 0.016 * size)
	d.top = joints[11].y - 0.015 * size
	var cell: float = 0.0070 * head_scale
	d.head_box = Vector4(-20.0 * cell, joints[11].y - 0.055 * head_scale, joints[11].z - 0.115 * head_scale, cell)
	d.middle = Vector4(0.0, joints[11].y + 0.075 * head_scale, joints[11].z + 0.02 * head_scale, head_scale)
	var low: float = d.body_box.y - 0.03
	var drawn: PackedByteArray = store.drawn_body()
	for i: int in store.body_points:
		if drawn[i] == 1 and p[i].y > low and absf(p[i].x) < 0.48 * size:
			_add(d, p[i], n[i], store.bones, store.shares, i * 4)
	for i: int in range(store.body_points, store.count):  # jaw and chin close the neck: over an open edge nobody could tell inside from outside
		if store.of_skin(i) and p[i].y < joints[11].y + 0.06 * size:
			_add(d, p[i], n[i], store.bones, store.shares, i * 4)
	d.skin = d.points.size() / 24
	for i: int in range(store.body_points, store.count):
		if store.of_skin(i):
			d.head.append_array([p[i].x, p[i].y, p[i].z, 0.0, n[i].x, n[i].y, n[i].z, 0.0])
	for w: Dictionary in worn:
		if w["slot"] != "top" and w["slot"] != "full":
			continue
		var g: PeopleStore.Garment = w["garment"]
		var at: PackedVector3Array = w["p"]
		var out: PackedVector3Array = w["n"]
		var bones: PackedInt32Array = w["bones"]
		var weights: PackedFloat32Array = w["weights"]
		var seen: PackedByteArray = PackedByteArray()
		seen.resize(g.count)
		var four: PackedInt32Array = PackedInt32Array([0, 0, 0, 0])
		var of: PackedInt32Array = PackedInt32Array([0, 0, 0, 0])
		for i: int in g.index:
			var s: int = g.same[i]
			if seen[s] == 0 and at[s].y > low:
				seen[s] = 1
				var up: Vector3 = Vector3.ZERO
				for e: int in 4:
					up += n[g.tie[s * 4 + e]] * g.tie_share[s * 4 + e]
				if up.dot(out[s]) < 0.0:  # a fold at an edge that looks at the skin tells nothing of what is outside: one such point would throw the hair off a shoulder
					continue
				for e: int in 4:
					of[e] = bones[s * 4 + e]
					four[e] = roundi(clampf(weights[s * 4 + e], 0.0, 1.0) * 65535.0)
				_add(d, at[s], out[s], of, four, 0)
	d.cloth = d.points.size() / 24 - d.skin
	return d


## Render thread.
static func space(rd: RenderingDevice, size: Vector3i) -> RID:
	var f: RDTextureFormat = RDTextureFormat.new()
	f.texture_type = RenderingDevice.TEXTURE_TYPE_3D
	f.width = size.x
	f.height = size.y
	f.depth = size.z
	f.format = RenderingDevice.DATA_FORMAT_R16_SFLOAT
	f.usage_bits = RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_STORAGE_BIT
	return rd.texture_create(f, RDTextureView.new())


## Render thread. The head, once.
static func draw_head(rd: RenderingDevice, box: Array[RID], d: Data) -> RID:
	var out: RID = space(rd, HEAD)
	var raw: PackedByteArray = d.head.to_byte_array()
	var buffer: RID = rd.storage_buffer_create(raw.size(), raw)
	var set_: RID = rd.uniform_set_create([PeopleHairSim._uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, 0, buffer), PeopleHairSim._uniform(RenderingDevice.UNIFORM_TYPE_IMAGE, 1, out)], box[1], 0)
	var list: int = rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(list, box[0])
	rd.compute_list_bind_uniform_set(list, set_, 0)
	for z: int in HEAD.z:
		var push: PackedByteArray = PackedFloat32Array([d.head_box.x, d.head_box.y, d.head_box.z, d.head_box.w, d.middle.x, d.middle.y, d.middle.z, d.middle.w]).to_byte_array()
		push.append_array(PackedInt32Array([d.head.size() / 8, z, 0, 0]).to_byte_array())
		rd.compute_list_set_push_constant(list, push, push.size())
		rd.compute_list_dispatch(list, ceili(HEAD.x / 8.0), ceili(HEAD.y / 8.0), 1)
	rd.compute_list_end()
	rd.free_rid(set_)
	rd.free_rid(buffer)
	return out


## Render thread.
func create(rd: RenderingDevice, data: Data) -> void:
	_data = data
	picture = space(rd, BODY)
	_points = rd.storage_buffer_create(data.points.size(), data.points)
	_bones = rd.uniform_buffer_create(159 * 16)
	var s: RDSamplerState = RDSamplerState.new()
	_sampler = rd.sampler_create(s)
	var f: RDTextureFormat = RDTextureFormat.new()
	f.format = RenderingDevice.DATA_FORMAT_R32G32B32A32_SFLOAT
	f.usage_bits = RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT
	var empty: PackedByteArray = PackedByteArray()
	empty.resize(16)
	_none = rd.texture_create(f, RDTextureView.new(), [empty])


## Render thread. From which pictures the garment over the chest is read, once it is simulated.
func wear(rd: RenderingDevice, shader: RID, cells: RID, place: RID, outward: RID, corners: int) -> void:
	if _set.is_valid() and rd.uniform_set_is_valid(_set):
		rd.free_rid(_set)
	_corners = corners
	var most: int = _data.skin + maxi(corners, _data.cloth)
	if most > _room:
		if _at.is_valid():
			rd.free_rid(_at)
		_room = most
		_at = rd.storage_buffer_create(most * 16)
	var u: Array[RDUniform] = [PeopleHairSim._uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, 0, _points), PeopleHairSim._uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, 1, _at), PeopleHairSim._uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, 2, cells),
		PeopleHairSim._uniform(RenderingDevice.UNIFORM_TYPE_IMAGE, 3, picture), PeopleHairSim._uniform(RenderingDevice.UNIFORM_TYPE_UNIFORM_BUFFER, 4, _bones)]
	for i: int in 2:
		var t: RDUniform = PeopleHairSim._uniform(RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 5 + i, _sampler)
		t.add_id((place if i == 0 else outward) if corners > 0 else _none)
		u.append(t)
	_set = rd.uniform_set_create(u, shader, 0)


## Render thread.
func stand(rd: RenderingDevice, list: int) -> void:
	if not _set.is_valid() or not rd.uniform_set_is_valid(_set):
		return
	var b: Vector4 = _data.body_box
	rd.compute_list_bind_uniform_set(list, _set, 0)
	var cloth: int = _corners if _corners > 0 else _data.cloth
	var work: Array[int] = [0, 1, 2]
	for i: int in SPREAD:
		work.append(3)
	for mode: int in work:
		var push: PackedByteArray = PackedInt32Array([mode, _data.skin, cloth, 1 if _corners > 0 else 0]).to_byte_array()
		push.append_array(PackedFloat32Array([b.x, b.y, b.z, b.w, _data.top, 0.0, 0.0, 0.0]).to_byte_array())
		rd.compute_list_set_push_constant(list, push, push.size())
		if mode == 1:
			rd.compute_list_dispatch(list, ceili((_data.skin + cloth) / 256.0), 1, 1)
		else:
			rd.compute_list_dispatch(list, ceili(BODY.x / 8.0), ceili(BODY.y / 8.0), ceili(BODY.z / 4.0))
		rd.compute_list_add_barrier(list)


## Every bone, rest to person, by rows; the strands' roots ask for them too.
func bone_table() -> RID:
	return _bones


func update(rd: RenderingDevice, now: PackedByteArray) -> void:
	rd.buffer_update(_bones, 0, now.size(), now)


## Render thread.
func free_all(rd: RenderingDevice) -> void:
	if _set.is_valid() and rd.uniform_set_is_valid(_set):
		rd.free_rid(_set)
	for id: RID in [_at, _points, _bones, _none, _sampler, picture]:
		if id.is_valid():
			rd.free_rid(id)
