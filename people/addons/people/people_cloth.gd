@warning_ignore_start("integer_division", "return_value_discarded")
class_name PeopleCloth
extends RefCounted
## One garment as cloth over a solid body, on the graphics card: what the composer worked out for it and its buffers. The person who wears it is a PeopleSolid, which moves all of theirs. The same as studio/src/cloth.js.

const WIDE: int = 128  # corners in a row of the pictures the mesh reads
const POINT: int = 112  # bytes a point takes
const MOST: int = 5  # places a point may touch at once
const PELVIS: int = 27


## Worked out once for a shape, on a worker thread.
class Data:
	var points: PackedByteArray
	var which: PackedByteArray
	var faces: PackedInt32Array  # eight for each point: the other two corners of each face around it
	var count: int
	var corners: int
	var over: bool = false  # a top: outside of what is worn beneath it


var place: Texture2DRD = Texture2DRD.new()
var outward: Texture2DRD = Texture2DRD.new()
var data: Data

var _alive: bool = true
# only touched on the render thread
var _set: RID
var _own: Array[RID] = []


## `use`: which points of the garment the mesh's corners are; `index`, `at` and `out`: the mesh itself.
static func work_out(store: PeopleStore, joints: PackedVector3Array, slot: String, name: String, w: Dictionary, use: PackedInt32Array, index: PackedInt32Array, at: PackedVector3Array, out: PackedVector3Array) -> Data:
	var g: PeopleStore.Garment = w["garment"]
	var bones: PackedInt32Array = w["bones"]
	var weights: PackedFloat32Array = w["weights"]
	var o: Data = Data.new()
	var of_same: Dictionary[int, int] = {}
	var which: PackedInt32Array = PackedInt32Array()
	var points: PackedInt32Array = PackedInt32Array()  # the corner that stands for each point
	for i: int in use.size():
		var s: int = g.same[use[i]]
		if not of_same.has(s):
			of_same[s] = points.size()
			points.append(i)
		which.append(of_same[s])
	var n: int = points.size()
	var on: Dictionary[int, PackedInt32Array] = {}  # what is sewn onto cloth is no cloth of its own: it goes with its face
	for r: int in range(0, g.sewn.size(), 4):
		var four: PackedInt32Array = PackedInt32Array()
		for k: int in 4:
			var there: int = g.same[g.sewn[r + k]]
			four.append(of_same[there] if of_same.has(there) else -1)
		if not four.has(-1):
			on[four[0]] = four.slice(1)
	o.count = n
	o.corners = use.size()
	o.which = which.to_byte_array()
	o.over = slot == "top"
	o.faces.resize(n * 8)
	o.faces.fill(-1)
	var near: Array[PackedInt32Array] = []
	near.resize(n)
	var many: PackedByteArray = PackedByteArray()
	many.resize(n)
	var edges: Dictionary[int, bool] = {}  # true: of one face alone, an open edge
	for i: int in range(0, index.size(), 3):
		var t: PackedInt32Array = PackedInt32Array([which[index[i]], which[index[i + 1]], which[index[i + 2]]])
		if t[0] == t[1] or t[1] == t[2] or t[2] == t[0]:
			continue
		if (at[index[i + 1]] - at[index[i]]).cross(at[index[i + 2]] - at[index[i]]).dot(out[index[i]]) < 0.0:
			t = PackedInt32Array([t[0], t[2], t[1]])
		for e: int in 3:
			var a: int = t[e]
			var b: int = t[(e + 1) % 3]
			var c: int = t[(e + 2) % 3]
			if many[a] < 8:
				o.faces[a * 8 + many[a]] = b | c << 16
				many[a] += 1
			var edge: int = mini(a, b) << 16 | maxi(a, b)
			edges[edge] = not edges.has(edge)
			if on.has(a):
				continue
			if not near[a].has(b):
				near[a].append(b)
			if not near[a].has(c):
				near[a].append(c)
	var rim: Array[PackedInt32Array] = []  # hems, cuffs, necklines: they bend along themselves, or they lie in steps
	rim.resize(n)
	for edge: int in edges:
		if edges[edge] and not on.has(edge >> 16) and not on.has(edge & 0xffff):
			rim[edge >> 16].append(edge & 0xffff)
			rim[edge & 0xffff].append(edge >> 16)
	for i: int in n:
		if rim[i].size() == 2:  # those come first
			for v: int in near[i]:
				if not rim[i].has(v):
					rim[i].append(v)
			near[i] = rim[i]
		else:
			rim[i].clear()
	var hangs: bool = name.begins_with("skirt") or name.begins_with("dress") or name == "coat"
	var stiff: float = 0.4 if name.begins_with("blazer") or name == "coat" or name.begins_with("denim") else 1.0
	var hip: float = joints[43].y
	var shoulder: float = joints[51].y
	o.points.resize(n * POINT)
	for i: int in n:
		var v: int = use[points[i]]
		var p: Vector3 = at[points[i]]
		var most: int = v * 4
		for k: int in range(v * 4 + 1, v * 4 + 4):
			if weights[k] > weights[most]:
				most = k
		var limb: int = store.part_of[bones[most]]
		var leg: bool = hangs and limb < 5
		var trunk: bool = o.over and not hangs  # a top hangs from the trunk: legs only push it
		var free: float = smoothstep(0.0, 0.16, hip + 0.06 - p.y) if leg else 0.8 * smoothstep(0.0, 0.12, hip + 0.09 - p.y) if slot == "top" else 0.0
		var kept: float = stiff * (smoothstep(0.0, 0.16, hip + 0.02 - p.y) if slot == "bottom" else smoothstep(0.0, 0.10, shoulder + 0.05 - p.y))
		var more: float = smoothstep(0.0, 0.20, hip + 0.02 - p.y) if leg else 0.0
		if slot == "top" and not leg:
			more = maxf(0.0, hip + 0.08 - p.y) * 1.5 / 0.9  # its hem lies on a lap: the further it hangs down, the further that is
		var held: float = 1.0 if on.has(i) or not g.layer.is_empty() and g.layer[v] > 0 else 0.0  # shirt and tie of a jacket lie closer, one over the other, and go with the body
		var told: PackedFloat32Array = PackedFloat32Array([p.x, p.y, p.z, free, kept, more, held, 0.0 if trunk and limb < 5 else float(limb)])
		var a: int = i * POINT
		for k: int in 8:
			o.points.encode_float(a + k * 4, told[k])
		for k: int in 4:
			var b: int = bones[v * 4 + k]
			o.points[a + 32 + k] = PELVIS if trunk and store.part_of[b] > 0 and store.part_of[b] < 5 else b
			o.points.encode_u16(a + 36 + k * 2, roundi(clampf(weights[v * 4 + k], 0.0, 1.0) * 65535.0))
		o.points.encode_u32(a + 44, mini(8, near[i].size()) | (0 if rim[i].is_empty() else 256) | (512 if on.has(i) else 0))
		for k: int in 8:
			if k < near[i].size():
				o.points.encode_u16(a + 48 + k * 4, near[i][k])
				o.points.encode_half(a + 50 + k * 4, p.distance_to(at[points[near[i][k]]]))
			o.points.encode_s32(a + 80 + k * 4, o.faces[i * 8 + k])
		if on.has(i):
			for k: int in 3:
				o.points.encode_u32(a + 48 + k * 4, on[i][k])
	return o


func _init(data_: Data) -> void:
	data = data_


func corners() -> int:
	return data.corners


## Render thread.
func create(rd: RenderingDevice, shader: RID) -> void:
	var state: PackedByteArray = PackedByteArray()
	state.resize(data.count * 16 * 8)
	var touch: PackedByteArray = PackedByteArray()
	touch.resize(data.count * MOST * 32)
	_own = [rd.storage_buffer_create(data.points.size(), data.points), rd.storage_buffer_create(state.size(), state), rd.storage_buffer_create(data.which.size(), data.which), rd.storage_buffer_create(touch.size(), touch)]
	var uniforms: Array[RDUniform] = []
	for i: int in 4:
		uniforms.append(PeopleHairSim._uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, i, _own[i]))
	for k: int in 2:
		var format: RDTextureFormat = RDTextureFormat.new()
		format.width = WIDE
		format.height = (data.corners + WIDE - 1) / WIDE
		format.format = RenderingDevice.DATA_FORMAT_R32G32B32A32_SFLOAT if k == 0 else RenderingDevice.DATA_FORMAT_R16G16B16A16_SFLOAT
		format.usage_bits = RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
		var picture: RID = rd.texture_create(format, RDTextureView.new())
		_own.append(picture)
		uniforms.append(PeopleHairSim._uniform(RenderingDevice.UNIFORM_TYPE_IMAGE, 4 + k, picture))
		(place if k == 0 else outward).texture_rd_rid = picture
	_set = rd.uniform_set_create(uniforms, shader, 0)


func ready(rd: RenderingDevice) -> bool:
	return _alive and _set.is_valid() and rd.uniform_set_is_valid(_set)


func bind(rd: RenderingDevice, list: int) -> void:
	rd.compute_list_bind_uniform_set(list, _set, 0)


func release() -> void:
	place.texture_rd_rid = RID()
	outward.texture_rd_rid = RID()


## Render thread.
func free_all(rd: RenderingDevice) -> void:
	_alive = false
	if _set.is_valid() and rd.uniform_set_is_valid(_set):
		rd.free_rid(_set)
	_set = RID()
	for r: RID in _own:
		if r.is_valid():
			rd.free_rid(r)
	_own.clear()
