@warning_ignore_start("integer_division", "return_value_discarded")
class_name PeopleCrowd
extends Node3D
## People at a distance: one draw for everybody with the same look, the movement read from pictures on the graphics card.

## Nobody has this look any more, and it was let go.
signal forgotten(key: String)

const FLOATS: int = 16
const KEPT: int = 256  # looks remembered, with somebody or without


class Group:
	var multimesh: MultiMesh
	var node: MultiMeshInstance3D
	var shade: MultiMesh  # what throws the shadow, when it is another mesh
	var buffer: PackedFloat32Array = PackedFloat32Array()
	var tickets: Array[Ticket] = []
	var changed: bool = false


## One person's place in a group.
class Ticket:
	var group: Group
	var index: int


var _groups: Dictionary[String, Group] = {}


func _ready() -> void:
	process_priority = 1000  # after everybody has been placed


func join(key: String, look: Array) -> Ticket:
	var g: Group = _groups.get(key)
	if g == null:
		g = Group.new()
		g.multimesh = MultiMesh.new()
		g.multimesh.transform_format = MultiMesh.TRANSFORM_3D
		g.multimesh.use_custom_data = true
		g.multimesh.mesh = look[0]
		g.node = MultiMeshInstance3D.new()
		g.node.multimesh = g.multimesh
		g.node.material_override = look[1]
		g.node.custom_aabb = AABB(Vector3(-20000.0, -2000.0, -20000.0), Vector3(40000.0, 4000.0, 40000.0))
		add_child(g.node)
		if look.size() > 2:
			g.shade = g.multimesh.duplicate()
			g.shade.mesh = look[2]
			var thrower: MultiMeshInstance3D = g.node.duplicate()
			thrower.multimesh = g.shade
			thrower.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_SHADOWS_ONLY
			g.node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			g.node.add_child(thrower)
		_groups[key] = g
	var t: Ticket = Ticket.new()
	t.group = g
	t.index = g.tickets.size()
	g.tickets.append(t)
	if g.buffer.size() < g.tickets.size() * FLOATS:
		g.buffer.resize(maxi(4, g.tickets.size() + g.tickets.size() / 2) * FLOATS)
	for i: int in FLOATS:
		g.buffer[t.index * FLOATS + i] = 0.0
	g.changed = true
	return t


func leave(t: Ticket) -> void:
	var g: Group = t.group
	var last: Ticket = g.tickets[g.tickets.size() - 1]
	if last != t:
		for i: int in FLOATS:
			g.buffer[t.index * FLOATS + i] = g.buffer[last.index * FLOATS + i]
		g.tickets[t.index] = last
		last.index = t.index
	g.tickets.pop_back()
	g.changed = true
	if g.tickets.is_empty() and _groups.size() > KEPT:
		var key: String = _groups.find_key(g)
		_groups.erase(key)
		g.node.queue_free()
		forgotten.emit(key)


func place(t: Ticket, at: Transform3D, row: float, next_row: float, blend: float, there: float) -> void:
	var g: Group = t.group
	var o: int = t.index * FLOATS
	var b: PackedFloat32Array = g.buffer
	g.buffer = PackedFloat32Array()  # so the write below copies nothing
	var x: Vector3 = at.basis.x
	var y: Vector3 = at.basis.y
	var z: Vector3 = at.basis.z
	b[o] = x.x
	b[o + 1] = y.x
	b[o + 2] = z.x
	b[o + 3] = at.origin.x
	b[o + 4] = x.y
	b[o + 5] = y.y
	b[o + 6] = z.y
	b[o + 7] = at.origin.y
	b[o + 8] = x.z
	b[o + 9] = y.z
	b[o + 10] = z.z
	b[o + 11] = at.origin.z
	b[o + 12] = row
	b[o + 13] = next_row
	b[o + 14] = blend
	b[o + 15] = there
	g.buffer = b
	g.changed = true


func _process(_delta: float) -> void:
	for key: String in _groups:
		var g: Group = _groups[key]
		if not g.changed:
			continue
		g.changed = false
		g.node.visible = not g.tickets.is_empty()
		for m: MultiMesh in [g.multimesh, g.shade]:
			if m == null:
				continue
			if m.instance_count * FLOATS != g.buffer.size():
				m.instance_count = g.buffer.size() / FLOATS
			m.visible_instance_count = g.tickets.size()
			if g.buffer.size() > 0:
				m.buffer = g.buffer


func draws() -> int:
	var n: int = 0
	for key: String in _groups:
		n += 1 if not _groups[key].tickets.is_empty() else 0
	return n


func triangles() -> int:
	var n: int = 0
	for key: String in _groups:
		var g: Group = _groups[key]
		if not g.tickets.is_empty():
			var mesh: ArrayMesh = g.multimesh.mesh
			n += mesh.surface_get_array_index_len(0) / 3 * g.tickets.size()
	return n


func people() -> int:
	var n: int = 0
	for key: String in _groups:
		n += _groups[key].tickets.size()
	return n
