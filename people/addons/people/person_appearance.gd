@warning_ignore_start("return_value_discarded")
class_name PersonAppearance
extends RefCounted
## Body, face, skin, hair, clothes and colours of one person. It saves itself as text, the same text the studio copies and pastes.

const BLANK: Dictionary = {
	"id": "person", "seed": 1, "body": 0, "stature": 1.0,
	"shape": {"weight": 0.0, "muscle": 0.0, "age": 0.0, "origin": {"african": 0.0, "asian": 0.0, "caucasian": 0.0}},
	"face": {"base": "face_00", "traits": {}},
	"skin": {"melanin": 0.55, "blood": 0.85, "freckles": 0.0, "age": 0.1, "pores": 0.8, "oil": 0.35},
	"makeup": {"lips": 0.0, "lip_color": "#8a2f35", "gloss": 0.0, "blush": 0.0, "eyes": 0.0, "eye_color": "#4a332c", "mascara": 0.0},
	"eyes": {"dark": "#1c0e07", "light": "#5a3a22", "pupil": 0.36, "veins": 0.5},
	"brows": {"density": 0.8, "color": null},
	"beard": {"style": "none", "length": 1.0, "shadow": 0.0, "color": null},
	"hair": {"style": "none", "color": "#1a110c", "tip_color": "", "grey": 0.0, "length": 1.0, "volume": 1.0, "wave": 0.0, "curl": 0.0, "fringe": 0.0, "part": "", "shine": 1.0, "streaks": 0.0, "streak_color": "#a5763f"},
	"outfit": {"top": null, "bottom": null, "full": null, "shoes": null, "accessory": null},
}

## Everything, laid out as in BLANK. Change it with put() and read it with number(), text() and piece().
var data: Dictionary = BLANK.duplicate(true)

var body: int:
	get:
		return int(number("body"))
	set(value):
		data["body"] = value

var stature: float:
	get:
		return number("stature")
	set(value):
		data["stature"] = value


static func from_data(source: Dictionary) -> PersonAppearance:
	var a: PersonAppearance = PersonAppearance.new()
	_merge(a.data, source)
	return a


## Reads what to_text() or the studio wrote; null when the text is no appearance.
static func from_text(source_text: String) -> PersonAppearance:
	var parser: JSON = JSON.new()
	if parser.parse(source_text) != OK or not parser.data is Dictionary:
		return null
	var source: Dictionary = parser.data
	if not source.has("body"):
		return null
	var a: PersonAppearance = from_data(source)
	return a if a.body >= 0 and a.body <= 15 else null


func to_text() -> String:
	return JSON.stringify(data, "", true)


func duplicated() -> PersonAppearance:
	return from_data(data)


func value(path: String) -> Variant:
	var at: Variant = data
	for key: String in path.split("."):
		if not at is Dictionary:
			return null
		var level: Dictionary = at
		at = level.get(key)
	return at


func number(path: String) -> float:
	var v: Variant = value(path)
	return 0.0 if v == null else str(v).to_float()


func text(path: String) -> String:
	var v: Variant = value(path)
	return "" if v == null else str(v)


## A colour as light, ready for a shader's plain vec3.
func colour(path: String, fallback: String = "#000000") -> Color:
	var v: String = text(path)
	return Color.from_string(v if v != "" else fallback, Color.BLACK).srgb_to_linear()


## The hairs of the brows, linear: darker than the hair of the head where that is not black, warm grey where it is white. Same numbers in renderer.js and build_people.py.
func brow_colour() -> Color:
	var own: Color = colour("brows.color", text("hair.color"))
	var part: float = 0.60 if own.r > 0.01 else 0.75
	return Color(own.r * part, own.g * part, own.b * part).lerp(Color(0.370, 0.305, 0.275), minf(1.0, number("hair.grey") * 0.8))


## The garment worn at "top", "bottom", "full", "shoes" or "accessory"; empty when there is none.
func garment(slot: String) -> Dictionary:
	var v: Variant = value("outfit." + slot)
	return v if v is Dictionary else {}


func put(path: String, v: Variant) -> void:
	var keys: PackedStringArray = path.split(".")
	var at: Dictionary = data
	for i: int in keys.size() - 1:
		if not at.get(keys[i]) is Dictionary:
			at[keys[i]] = {}
		at = at[keys[i]]
	at[keys[keys.size() - 1]] = _plain(keys[keys.size() - 1], v)


## What decides the geometry; people who differ only in colour or stature share their meshes.
func shape_key() -> String:
	var worn: Dictionary = {}
	for slot: String in ["top", "bottom", "full", "shoes", "accessory"]:
		var g: Dictionary = garment(slot)
		worn[slot] = [g.get("name", ""), g.get("long", 1.0), g.get("sleeve", 1.0), g.get("wide", 1.0)]
	var cut: Dictionary = {}
	for part: String in ["style", "length", "volume", "fringe", "part", "cuts", "combed"]:
		cut[part] = value("hair." + part)
	return JSON.stringify([data["seed"], data["body"], data["shape"], data["face"], cut, text("beard.style"), number("beard.length"), worn], "", true)


static func _merge(into: Dictionary, source: Dictionary) -> void:
	for key: Variant in source:
		if source[key] is Dictionary and into.get(key) is Dictionary:
			var a: Dictionary = into[key]
			var b: Dictionary = source[key]
			_merge(a, b)
		elif source[key] is Dictionary:
			var c: Dictionary = source[key]
			into[key] = c.duplicate(true)
		else:
			into[key] = _plain(str(key), source[key])


# Text knows one kind of number; here only the seed and the body are whole, so that a person read back is the very same.
static func _plain(key: String, v: Variant) -> Variant:
	if v is int and key != "seed" and key != "body":
		return str(v).to_float()
	if v is float and (key == "seed" or key == "body"):
		return int(str(v).to_float())
	return v


## The same number always gives the same person, here and in the studio (variety.js draws in this very order).
static func from_seed(number_: int, variety: Dictionary, body_: int = -1) -> PersonAppearance:
	var dice: Dice = Dice.new(number_)
	var bodies: Array = variety["bodies"]
	var drawn: int = int(str(dice.pick(PeoplePack.list(variety["crowd_bodies"]))).to_float())
	var b: Dictionary = bodies[body_ if body_ >= 0 else drawn]
	var age: String = b["age"]
	var sex: String = b["sex"]
	var fit: String = b["fit"]
	var child: bool = age == "child"
	var a: PersonAppearance = PersonAppearance.new()
	var skin: Dictionary = a.data["skin"]
	var hair: Dictionary = a.data["hair"]
	var beard: Dictionary = a.data["beard"]
	var makeup: Dictionary = a.data["makeup"]
	a.data["id"] = "seed_%d" % number_
	a.data["seed"] = number_
	a.data["body"] = int(str(b["body"]).to_float())
	a.data["stature"] = dice.between(0.955, 1.045)
	a.put("shape.weight", dice.between(-0.3 if child else -0.7, 0.3 if child else 0.8))
	a.put("shape.muscle", dice.nothing() if child else dice.between(-0.6, 0.6))
	var alike: Array = []
	for other: Dictionary in bodies:
		if other["sex"] == sex and (other["age"] == "child") == child and (other["age"] == "elder") == (age == "elder"):
			alike.append(other)
	var like: Dictionary = dice.pick(alike)
	a.put("face.base", "face_%02d" % int(str(like["body"]).to_float()))
	for trait_: String in PeoplePack.list(variety["traits"]):
		a.put("face.traits." + trait_, dice.between(-0.55, 0.55))
	var tones: Array = variety["skin"]
	var melanin: float = str(dice.pick(tones)).to_float()
	skin["melanin"] = melanin
	skin["age"] = dice.between(0.65, 0.95) if age == "elder" else dice.nothing() if child else dice.between(0.0, 0.06) if age == "young" else dice.between(0.05, 0.35)
	skin["freckles"] = dice.between(0.3, 0.9) if dice.next() < 0.2 and melanin < 1.4 else dice.nothing()
	skin["pores"] = 0.4 if child else 0.8
	skin["oil"] = dice.between(0.2, 0.5)
	var deep: bool = melanin > 1.5
	a.put("shape.origin.african", dice.between(0.1, 0.6) if deep else dice.nothing())
	a.put("shape.origin.asian", dice.between(0.3, 0.8) if not deep and dice.next() < 0.2 else dice.nothing())
	var irises: Array = variety["eyes"]
	var iris: Array = dice.pick(irises.slice(0, 2) if deep else irises)
	a.put("eyes.dark", iris[0])
	a.put("eyes.light", iris[1])
	var cuts_by: Dictionary = variety["hair"]
	var cuts: Array = cuts_by[fit]
	var curly: Array = variety["curly"]
	var curls: Array = cuts.filter(func(cut: String) -> bool: return curly.has(cut))
	hair["style"] = dice.pick(curls if deep else cuts)
	var colours: Array = variety["hair_colour"]
	hair["color"] = dice.pick(colours.slice(0, 3) if deep else colours)
	hair["grey"] = dice.between(0.5, 1.0) if age == "elder" else dice.nothing()
	hair["length"] = dice.between(0.8, 1.1)
	hair["volume"] = dice.between(0.85, 1.3)
	hair["part"] = dice.pick(["", "left", "right"])
	hair["fringe"] = 1.0 if dice.between(0.0, 1.0) < 0.25 and sex == "f" else 0.0
	hair["curl"] = dice.between(0.3, 0.7) if deep and not ["afro", "buzz", "curls", "curly", "curly_top", "braids"].has(hair["style"]) else dice.nothing()
	var chin: String = dice.pick(["none", "none", "none", "short", "short", "full", "moustache", "goatee"])
	if sex == "m" and not child:
		beard["style"] = "none" if age == "young" else chin
		beard["length"] = dice.between(0.6, 1.1)
		beard["shadow"] = dice.between(0.1, 0.5)
	else:
		dice.skip(2)
	var lips: float = dice.next()
	if b["makeup"] == true and lips < 0.4:
		makeup["lips"] = dice.between(0.2, 0.6)
		makeup["lip_color"] = dice.pick(["#8a2f35", "#a4484a", "#7a2a3a"])
		makeup["eyes"] = dice.between(0.0, 0.4)
	else:
		dice.skip(3)
	var wardrobe: Dictionary = variety["wear"]
	var closet: Dictionary = wardrobe[fit]
	var w: Dictionary = closet.get(b["wear"], closet["casual"])
	var whole: Array = w["full"]
	if dice.next() < 0.3 and not whole.is_empty():
		a.put("outfit.full", _garment(dice, variety, whole))
	else:
		a.put("outfit.top", _garment(dice, variety, PeoplePack.list(w["top"])))
		a.put("outfit.bottom", _garment(dice, variety, PeoplePack.list(w["bottom"])))
	a.put("outfit.shoes", _garment(dice, variety, PeoplePack.list(w["shoes"])))
	return a


static func _garment(dice: Dice, variety: Dictionary, list: Array) -> Dictionary:
	var name: String = dice.pick(list)
	var kind: String = "cloth"
	for pair: Array in [["denims", "denim"], ["dark_bottoms", "dark"], ["leathers", "leather"], ["shoes", "shoe"]]:
		var members: Array = variety[pair[0]]
		if members.has(name):
			kind = pair[1]
			break
	var shade: String = dice.pick(PeoplePack.list(variety[kind]))
	var keeps: Array = variety["keeps"]
	return {"name": name} if keeps.has(name) else {"name": name, "colour": shade}


## mulberry32, bit for bit as in the studio.
class Dice:
	var _state: int = 0

	func _init(seed_: int) -> void:
		_state = seed_ & 0xFFFFFFFF

	func next() -> float:
		_state = (_state + 0x6D2B79F5) & 0xFFFFFFFF
		var t: int = _times(_state ^ (_state >> 15), 1 | _state)
		t = ((t + _times(t ^ (t >> 7), 61 | t)) & 0xFFFFFFFF) ^ t
		return float((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

	func between(a: float, b: float) -> float:
		return floorf((a + (b - a) * next()) * 1000.0 + 0.5) / 1000.0

	func pick(list: Array) -> Variant:
		return list[int(next() * list.size())]

	func nothing() -> float:
		next()
		return 0.0

	func skip(times: int) -> void:
		for i: int in times:
			next()

	func _times(a: int, b: int) -> int:
		return ((a & 0xFFFF) * b + ((((a >> 16) * b) & 0xFFFF) << 16)) & 0xFFFFFFFF
