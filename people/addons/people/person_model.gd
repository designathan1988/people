@warning_ignore_start("return_value_discarded")
class_name PersonModel
extends RefCounted
## What the composer worked out for one appearance, and the meshes made from it. People with the same shape share one.
## There are two kinds: for close and near (`close`), and the light one for medium and far.


class Hair:
	var rest: PackedFloat32Array = PackedFloat32Array()  # a guide's points at rest, and the length of the piece before each
	var room: PackedFloat32Array = PackedFloat32Array()  # how far from the skin each keeps; the guide's length
	var fits: PackedVector3Array = PackedVector3Array()
	var swings: bool = false  # whether any of it is long enough to
	var kin: PackedInt32Array = PackedInt32Array()  # the locks beside each lock
	var solid: PeopleWorn.Data  # what it lies on
	var picture: Image
	var plain: Image  # the cut without what was combed by hand, or nothing: the strands beside each guide were measured there
	var tags: Image
	var style: Dictionary = {}
	var cut: String = "hair"  # whose strands it wears
	var reach: float = 0.0  # centimetres: as long as the long hairs are
	var flip: float = 1.0  # -1: a measured cut seen in the mirror
	var tail_from: float = 0.0
	var middle: Vector3 = Vector3.ZERO  # of the head, at rest
	var root_moves: PackedVector3Array = PackedVector3Array()  # beards only: what each of the thirteen expressions does to each root
	var acted: PackedInt32Array = PackedInt32Array()  # beards only: the modes of acting that move it at all
	var act_moves: PackedVector3Array = PackedVector3Array()  # and what they do to each root

	## The same beard with moves of its own: beards of two people act apart.
	func apart() -> Hair:
		var h: Hair = Hair.new()
		for p: Dictionary in get_property_list():
			if PeoplePack.count_of(p["usage"]) & PROPERTY_USAGE_SCRIPT_VARIABLE:
				var name: String = p["name"]
				h.set(name, get(name))
		return h


var appearance: PersonAppearance
var key: String
var close: bool = true
var iris_wide: float = 1.0  # how much wider than on the ball it is painted
var modes: PackedInt32Array = PackedInt32Array([0, 0])  # shapes for acted faces after the thirteen of the game, at close and at near: from three metres off the small ones cannot be told
var ready: bool = false
var joints: PackedVector3Array
var scale: float
var leg_radii: PackedFloat32Array = PackedFloat32Array()  # hip to ankle in nine steps: what a skirt has to stay outside of
var laps: Dictionary[String, float] = {}  # for who wears a skirt, a dress or a coat: how far each of these garments keeps from the legs, metres
var face_pieces: Array[Array] = [[], []]
var body_pieces: Array[Array] = [[], []]
var crowd_pieces: Array[Array] = [[], []]
var far_cut: String = ""  # whose strands the hair shows from afar (library/hair_far.people), and whether as in a mirror
var far_flip: float = 1.0
var drapes: Array[Dictionary] = [{}, {}]  # at close and at near: what gives each garment its weight, by the name of its surface
var girth: PackedFloat32Array = PackedFloat32Array()  # how thick arms and legs are, five places on each of eight limbs
var atlas: Image
var hair: Hair
var beard: Hair
var crowd_meshes: Array[ArrayMesh] = [null, null]
var _held: Dictionary[int, WeakRef] = {}  # meshes now on the graphics card


## The mesh of a level, close or near. It lives on the graphics card as long as somebody shows it; the arrays stay here for the next time.
func mesh(level: int, face: bool) -> ArrayMesh:
	var id: int = level * 2 + (1 if face else 0)
	if _held.has(id):
		var known: ArrayMesh = _held[id].get_ref()
		if known != null:
			return known
	var made: ArrayMesh = _mesh(face_pieces[level] if face else body_pieces[level], face, modes[level])
	_held[id] = weakref(made)
	return made


## The small picture of the person: colours differ among people who share this shape.
func atlas_of(store: PeopleStore, a: PersonAppearance) -> Image:
	if a.to_text() == appearance.to_text():
		return atlas
	return PeoplePaint.new(store, a).person()


static func _mesh(pieces: Array, moves: bool, acts: int) -> ArrayMesh:
	var out: ArrayMesh = ArrayMesh.new()
	if moves:
		out.blend_shape_mode = Mesh.BLEND_SHAPE_MODE_NORMALIZED
		for name: String in PeopleComposer.FACE:
			out.add_blend_shape(name)
		for i: int in acts:
			out.add_blend_shape("act_%02d" % i)
	for piece: Dictionary in pieces:
		var arrays: Array = piece["arrays"]
		var shapes: Array[Array] = []
		shapes.assign(PeoplePack.list(piece["shapes"]))
		out.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays, shapes)
		var name: String = piece["name"]
		out.surface_set_name(out.get_surface_count() - 1, name)
	return out
