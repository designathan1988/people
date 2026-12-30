@warning_ignore_start("return_value_discarded")
class_name PeopleActing
extends RefCounted
## Faces of real actors for the game's movements: a few modes that add up to the whole face, blinks and glances with it, and how deep the skin folds.
## library/acting.people holds the curves; library/levels.people what each mode does to the points of a face.


## One moment of a face.
class Moment:
	var modes: PackedFloat32Array = PackedFloat32Array()  # -1 to 1 each
	var folds: PackedFloat32Array = PackedFloat32Array([0.0, 0.0, 0.0, 0.0, 0.0])  # smile, corner of the eye, forehead, between the brows, nose


## The face that belongs to a movement. `own`: it runs by itself, everybody at another place of it; otherwise it was recorded with the body and goes along with it.
class Part:
	var from: int
	var frames: int
	var own: bool


const FOLDS: int = 5
const ELSE: StringName = &"idle"  # the face of a movement that has none

var modes: int = 0
var _d: PeoplePack
var _rate: float = 30.0
var _by: PackedFloat32Array = PackedFloat32Array()  # what one step of each mode's curve is worth
var _lids: PackedFloat32Array = PackedFloat32Array()  # how far each mode closes the lids
var _men: Dictionary[StringName, Part] = {}
var _women: Dictionary[StringName, Part] = {}
var _curves: int
var _folds: int


func _init(pack: PeoplePack, reach: PackedFloat32Array) -> void:
	_d = pack
	modes = reach.size()
	_rate = pack.number("rate")
	var names: PackedStringArray = pack.names("names")
	var basis: PackedInt32Array = pack.small("basis")
	var left: int = names.find("eyeBlinkLeft")
	var right: int = names.find("eyeBlinkRight")
	var basis_step: float = pack.number("basis_step")
	var step: float = pack.number("curve_step")
	for i: int in modes:
		_by.append(step / reach[i])
		_lids.append((basis[i * names.size() + left] + basis[i * names.size() + right]) * 0.5 * basis_step * reach[i])
	var tracks: Dictionary[String, Dictionary] = {}
	for t: Dictionary in PeoplePack.list(pack.head["tracks"]):
		tracks[str(t["name"])] = t
	var clips: Dictionary = pack.head["clips"]
	for c: String in clips:
		var told: Dictionary = clips[c]
		var own: bool = told["own"]
		_men[StringName(c)] = _part(tracks[str(told["man"])], own)
		_women[StringName(c)] = _part(tracks[str(told["woman"])], own)
	_curves = pack.at("curves")
	_folds = pack.at("folds")


static func _part(track: Dictionary, own: bool) -> Part:
	var p: Part = Part.new()
	p.from = PeoplePack.count_of(track["start"])
	p.frames = PeoplePack.count_of(track["frames"])
	p.own = own
	return p


## What the face does at a moment of a movement, in `into`. `body_seconds`: where the body is in its clip, which goes round if `loops`;
## `seconds` and `phase`: the person's own time and place, for faces that run by themselves.
func sample(clip: StringName, woman: bool, body_seconds: float, loops: bool, seconds: float, phase: float, into: Moment) -> void:
	var book: Dictionary[StringName, Part] = _women if woman else _men
	var part: Part = book[clip] if book.has(clip) else book[ELSE]
	var round_: bool = loops or part.own
	var f: float = fposmod((seconds + phase) * _rate, part.frames) if part.own else clampf(body_seconds * _rate, 0.0, part.frames - (0.001 if loops else 1.0))
	var i0: int = mini(int(f), part.frames - 1)
	var i1: int = (i0 + 1) % part.frames if round_ else mini(i0 + 1, part.frames - 1)
	var a: int = part.from + i0
	var b: int = part.from + i1
	var k: float = f - floorf(f)
	var raw: PackedByteArray = _d.bytes
	var m: PackedFloat32Array = into.modes
	into.modes = PackedFloat32Array()  # so that writing copies nothing
	m.resize(modes)
	var oa: int = _curves + a * modes * 2
	var ob: int = _curves + b * modes * 2
	for i: int in modes:
		m[i] = lerpf(raw.decode_s16(oa + i * 2), raw.decode_s16(ob + i * 2), k) * _by[i]
	into.modes = m
	for i: int in FOLDS:
		into.folds[i] = lerpf(raw[_folds + a * FOLDS + i], raw[_folds + b * FOLDS + i], k) / 255.0 * 1.2


## `into` becomes the face between two moments.
static func mix(into: Moment, other: Moment, k: float) -> void:
	for i: int in into.modes.size():
		into.modes[i] = lerpf(into.modes[i], other.modes[i], k)
	for i: int in FOLDS:
		into.folds[i] = lerpf(into.folds[i], other.folds[i], k)


## How far the acted lids are closed, 0 to 1.
func blink(m: Moment) -> float:
	var s: float = 0.0
	for i: int in modes:
		s += m.modes[i] * _lids[i]
	return clampf(s, 0.0, 1.0)
