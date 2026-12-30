@warning_ignore_start("return_value_discarded")
class_name PeoplePack
extends RefCounted
## One .people file: a JSON head and typed arrays, as studio/generator/pack.py writes them.

var head: Dictionary = {}
var bytes: PackedByteArray = PackedByteArray()
var _base: int = 0
var _book: Dictionary = {}


static func open(path: String) -> PeoplePack:
	var file: PackedByteArray = FileAccess.get_file_as_bytes(path)
	if file.size() < 8:
		push_error("People: cannot read %s. An exported game needs *.people among its files (the plugin adds them)." % path)
		return null
	var pack: PeoplePack = PeoplePack.new()
	var size: int = file.decode_u32(0)
	pack.bytes = file
	pack.head = JSON.parse_string(file.slice(8, 8 + size).get_string_from_utf8())
	pack._base = 8 + size
	pack._book = pack.head["arrays"]
	return pack


## Values out of JSON have no kind of their own; these give them one.
static func list(v: Variant) -> Array:
	return v


static func map(v: Variant) -> Dictionary:
	return v


static func points(v: Variant) -> PackedVector3Array:
	return v


static func whole(v: Variant) -> PackedInt32Array:
	return v


static func number_of(v: Variant) -> float:
	return str(v).to_float()


static func count_of(v: Variant) -> int:
	return int(str(v).to_float())


func has(name: String) -> bool:
	return _book.has(name)


## Where an array starts, in bytes, for decode_s16 and its like.
func at(name: String) -> int:
	var entry: Dictionary = _book[name]
	return _base + int(str(entry["at"]).to_float())


func count(name: String) -> int:
	var entry: Dictionary = _book[name]
	return int(str(entry["count"]).to_float())


func raw(name: String) -> PackedByteArray:
	var entry: Dictionary = _book[name]
	var wide: int = str(entry["kind"]).right(1).to_int()
	var from: int = at(name)
	return bytes.slice(from, from + count(name) * wide)


func floats(name: String) -> PackedFloat32Array:
	return raw(name).to_float32_array()


func vectors(name: String) -> PackedVector3Array:
	return raw(name).to_vector3_array()


func ints(name: String) -> PackedInt32Array:
	return raw(name).to_int32_array()


## Whole numbers of 8 or 16 bits, widened.
func small(name: String) -> PackedInt32Array:
	var entry: Dictionary = _book[name]
	var kind: String = entry["kind"]
	var from: int = at(name)
	var n: int = count(name)
	var out: PackedInt32Array = PackedInt32Array()
	out.resize(n)
	match kind:
		"u1":
			for i: int in n:
				out[i] = bytes[from + i]
		"i1":
			for i: int in n:
				out[i] = bytes.decode_s8(from + i)
		"u2":
			for i: int in n:
				out[i] = bytes.decode_u16(from + i * 2)
		"i2":
			for i: int in n:
				out[i] = bytes.decode_s16(from + i * 2)
	return out


func number(name: String) -> float:
	return str(head[name]).to_float()


func numbers(name: String) -> PackedFloat32Array:
	var out: PackedFloat32Array = PackedFloat32Array()
	for v: Variant in PeoplePack.list(head[name]):
		out.append(PeoplePack.number_of(v))
	return out


func names(name: String) -> PackedStringArray:
	var out: PackedStringArray = PackedStringArray()
	for v: Variant in PeoplePack.list(head[name]):
		out.append(str(v))
	return out
