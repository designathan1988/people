class_name PeoplePaint
extends RefCounted
## Paints one small picture for a whole person seen from afar: the lines of the skin, eye and cloth shaders, on the processor.

const PATTERNS: Dictionary[String, int] = {"none": 0, "stripes": 1, "pinstripe": 2, "plaid": 3, "dots": 4, "flowers": 5, "leaves": 6}

var _d: PeoplePack
var _store: PeopleStore
var iris_wide: float = 1.0
var _a: PersonAppearance


func _init(store: PeopleStore, appearance: PersonAppearance) -> void:
	_store = store
	_d = store.paint
	_a = appearance


## Everything the person wears and is, in one picture of 256 by 256.
func person() -> Image:
	var out: Image = Image.create_empty(256, 256, false, Image.FORMAT_RGBA8)
	for name: String in ["skin_face", "skin_body", "hair_cards", "eye"]:
		fill(out, name, _part(name))
	for slot: String in PeopleComposer.SLOTS:
		var g: Dictionary = _a.garment(slot)
		if g.has("name"):
			cloth(out, g, _part(PeopleComposer.CLOTH[slot]))
	out.generate_mipmaps()
	return out


static func _part(name: String) -> Rect2i:
	var r: Rect2 = PeopleComposer.ATLAS[name]
	return Rect2i(r.position / 4.0, r.size / 4.0)


func fill(out: Image, name: String, rect: Rect2i) -> void:
	match name:
		"skin_face":
			_skin(out, rect, true)
		"skin_body":
			_skin(out, rect, false)
		"eye":
			_eye(out, rect)
		"hair_cards":
			_lock(out, rect)


static func _step(a: float, b: float, x: float) -> float:
	return smoothstep(a, b, x) if a < b else 1.0 - smoothstep(b, a, x)


static func _times(c: Color, r: float, g: float, b: float) -> Color:
	return Color(c.r * r, c.g * g, c.b * b)


func _skin(out: Image, rect: Rect2i, face: bool) -> void:
	var part: String = "face" if face else "body"
	var raw: PackedByteArray = _d.bytes
	var young: int = _d.at(part + "_pigment_young")
	var old: int = _d.at(part + "_pigment_old")
	var photo: int = _d.at("photo_" + _a.text("face.base")) if face and _d.has("photo_" + _a.text("face.base")) else -1
	var shade_young: int = _d.at(part + "_shade_young")
	var shade_old: int = _d.at(part + "_shade_old")
	var marks: int = _d.at(part + "_marks")
	var tone: float = _a.number("skin.melanin")
	var red: float = _a.number("skin.blood")
	var age: float = _a.number("skin.age")
	var freckles: float = _a.number("skin.freckles")
	var hair: Color = _a.colour("hair.color")
	var grey: float = _a.number("hair.grey")
	var hair_seen: Color = hair.lerp(Color(0.33, 0.322, 0.308), grey)
	var style: String = _a.text("hair.style")
	var cap: float = 0.0 if style == "none" or style == "" else 2.7
	var beard: String = _a.text("beard.style")
	var beard_dense: float = 0.0 if beard == "none" or beard == "" else (0.86 if beard == "full" or beard == "long" else 0.74)
	var stubble: float = _a.number("beard.shadow")
	var beard_colour: Color = _times(hair, 0.8, 0.8, 0.8)
	var brow_colour: Color = _a.brow_colour()
	var beard_seen: Color = _times(_a.colour("beard.color", _a.text("hair.color")), 0.9, 0.9, 0.9).lerp(Color(0.33, 0.322, 0.308), minf(1.0, grey * 1.3))
	var lips: float = _a.number("makeup.lips")
	var lip_colour: Color = _a.colour("makeup.lip_color")
	var blush: float = _a.number("makeup.blush")
	var lids: float = _a.number("makeup.eyes")
	var lid_colour: Color = _a.colour("makeup.eye_color")
	var brows: float = 0.25 + 0.3 * _a.number("brows.density")  # the skin already shows a good part of them
	var fair: float = _step(1.6, 0.3, tone)
	for y: int in rect.size.y:
		for x: int in rect.size.x:
			var i: int = y * rect.size.x + x
			var melanin: float = tone * lerpf(raw[young + i * 3], raw[old + i * 3], age) / 127.5
			var blood: float = red * lerpf(raw[young + i * 3 + 1], raw[old + i * 3 + 1], age) / 85.0
			melanin += (lerpf(raw[young + i * 3], raw[old + i * 3], age) / 255.0 - 0.53) * 0.45 * fair
			blood += red * (lerpf(raw[young + i * 3 + 1], raw[old + i * 3 + 1], age) / 255.0 - 0.285) * 3.3 * fair
			var shade: float = lerpf(raw[shade_young + i], raw[shade_old + i], age) / 255.0
			var m0: float = raw[marks + i * 4] / 255.0
			var lip: float = m0 if face else 0.0
			if freckles > 0.001:
				melanin += _step(1.0 - freckles, 1.25 - freckles, raw[marks + i * 4 + 1] / 255.0 * 1.15) * (0.38 + 0.25 * tone)
			blood = lerpf(blood, red * (0.55 + lerpf(raw[young + i * 3 + 1], raw[old + i * 3 + 1], age) / 255.0 * 2.7) + 0.45, lip * 0.9)
			melanin = lerpf(melanin, tone * (0.62 + lerpf(raw[young + i * 3], raw[old + i * 3], age) / 255.0 * 0.62) + 0.17, lip)
			if photo >= 0:
				melanin += tone * (raw[photo + i * 3] / 255.0 - 0.50196) * 4.0
				blood += red * (raw[photo + i * 3 + 1] / 255.0 - 0.50196) * 4.0
			if not face:
				melanin = lerpf(melanin, 0.10 + tone * 0.22, m0)
			blood = maxf(blood, 0.0) / (1.0 + 0.45 * maxf(melanin - 0.4, 0.0))
			melanin = maxf(melanin, 0.0)
			var c: Color = Color(0.875 * exp(-melanin * 0.56 - blood * 0.045), 0.774 * exp(-melanin * 0.82 - blood * 0.42), 0.672 * exp(-melanin * 1.06 - blood * 0.34))
			if face:
				var u: float = absf((x + 0.5) / rect.size.x / 0.8 - 0.5)
				var v: float = (1.0 - (y + 0.5) / rect.size.y - 0.2) / 0.8
				if blush > 0.0:
					c = c.lerp(_times(c, 1.02, 0.66, 0.66), _spot(u, v, 0.215, 0.585, 0.085, 0.055) * blush)
				if lids > 0.0:
					c = c.lerp(lid_colour, _step(0.0, 0.35, _spot(u, v, 0.148, 0.742, 0.062, 0.024)) * lids * 0.65)
				c = c.lerp(_times(lip_colour, 0.55 + 0.5 * shade, 0.55 + 0.5 * shade, 0.55 + 0.5 * shade), lip * lips * 0.88)
				var chin: float = raw[marks + i * 4 + 2] / 255.0
				c = c.lerp(_times(c, 0.80, 0.82, 0.86).lerp(beard_colour, 0.35 + 0.5 * _step(0.5, 0.9, chin)), clampf(chin * stubble, 0.0, 1.0) * 0.75)
				if beard_dense > 0.0:  # far away the beard is part of the picture
					var here: float = clampf(chin * 3.1, 0.0, 1.0) * beard_dense
					if beard == "moustache" or beard == "goatee":
						here *= _step(0.150, 0.110, u)
					if beard == "moustache":
						here *= _step(0.455, 0.485, v)
					c = c.lerp(beard_seen, here)
				var top: float = clampf(raw[marks + i * 4 + 3] / 255.0 * cap, 0.0, 1.0)
				c = c.lerp(_times(c, 0.45, 0.45, 0.45).lerp(Color(hair_seen.r * 0.75 + c.r * 0.06, hair_seen.g * 0.75 + c.g * 0.06, hair_seen.b * 0.75 + c.b * 0.06), 0.9), top)
				c = c.lerp(brow_colour, (clampf(_spot(u, v, 0.150, 0.797, 0.050, 0.012) * 1.2, 0.0, 0.85) if photo < 0 else raw[photo + i * 3 + 2] / 255.0) * brows)
			var hollow: float = maxf(_step(-0.05, 0.5, shade), 0.74)  # from afar a nostril is no black stroke
			c = Color(maxf(c.r, 0.002) * hollow, maxf(c.g, 0.002) * hollow, maxf(c.b, 0.002) * hollow)
			out.set_pixel(rect.position.x + x, rect.position.y + y, c.linear_to_srgb())


static func _spot(u: float, v: float, x: float, y: float, w: float, h: float) -> float:
	return exp(-(pow((u - x) / w, 2.0) + pow((v - y) / h, 2.0)))


func _eye(out: Image, rect: Rect2i) -> void:
	var raw: PackedByteArray = _d.bytes
	var at: int = _d.at("eye")
	var dark: Color = _a.colour("eyes.dark")
	var light: Color = _a.colour("eyes.light")
	var pupil: float = _a.number("eyes.pupil")
	for y: int in rect.size.y:
		for x: int in rect.size.x:
			var e: Vector2 = Vector2((x + 0.5) / rect.size.x - 0.5, 0.5 - (y + 0.5) / rect.size.y) * 3.2
			var r: float = e.length()
			var q: float = r / (0.6 * iris_wide)
			var k: float = (0.33 + 0.67 * clampf((q - pupil) / (1.0 - pupil), 0.0, 1.0) if q < 1.0 else q) * 0.6 / 3.2 / maxf(r, 1e-4)
			var i: int = at + (clampi(int((0.5 - e.y * k) * 128.0), 0, 127) * 128 + clampi(int((e.x * k + 0.5) * 128.0), 0, 127)) * 3
			var fibre: float = raw[i] / 255.0
			var deep: float = raw[i + 1] / 255.0
			var c: Color = dark.lerp(light, fibre).lerp(_times(light, 1.15, 0.95, 0.75), _step(0.5, 1.0, deep) * 0.5)
			var s: float = (0.55 + 0.45 * _step(0.0, 0.5, deep)) * (1.0 - 0.82 * _step(0.74, 1.0, q)) * (_step(pupil - 0.025, pupil + 0.05, q) * 0.985 + 0.015)
			var w: float = _step(0.70, 1.35, r)
			var plain: float = c.r * 0.3 + c.g * 0.6 + c.b * 0.1
			c = Color(plain, plain, plain).lerp(c, 0.84)
			s *= 1.5  # from afar what the cornea gathers in is painted
			c = _times(c, s, s, s).lerp(Color(0.80 - 0.056 * w, 0.755 - 0.151 * w, 0.72 - 0.20 * w), _step(0.99, 1.17, q))
			var lid: float = ((1.0 - smoothstep(0.18, 0.95, e.y)) * 0.4 + 0.6) * 0.8
			out.set_pixel(rect.position.x + x, rect.position.y + y, _times(c, lid, lid, lid).linear_to_srgb())


# A lock of hair, its root at the top.
func _lock(out: Image, rect: Rect2i) -> void:
	var w: int = rect.size.x
	var h: int = rect.size.y
	# brighter than one strand: light goes from strand to strand
	var root: Color = _times(_a.colour("hair.color"), 1.25, 1.25, 1.25) + Color(0.004, 0.004, 0.004, 0.0)
	var tip: Color = _times(_a.colour("hair.tip_color"), 1.15, 1.15, 1.15) if _a.text("hair.tip_color") != "" else Color(root.r * 1.35 + 0.003, root.g * 1.35 + 0.003, root.b * 1.35 + 0.003)
	var grey: float = _a.number("hair.grey")
	var curl: float = (1.0 if ["curly", "afro", "curls", "curly_top"].has(_a.text("hair.style")) else 0.0) + _a.number("hair.curl") * 0.7
	var dice: RandomNumberGenerator = RandomNumberGenerator.new()
	dice.seed = 4
	for y: int in h:
		for x: int in w:
			var c: Color = root.lerp(tip, _step(0.10, 0.72, float(y) / h)).lerp(Color(0.24, 0.234, 0.224), clampf(grey * 1.4, 0.0, 1.0)).linear_to_srgb()  # what lies under white hair is not black
			out.set_pixel(rect.position.x + x, rect.position.y + y, Color(c.r, c.g, c.b, 1.0 if y < h * 0.70 else 0.0))
	for s: int in 110:
		var x0: float = w * (0.5 + 0.43 * clampf(dice.randfn(0.0, 0.55), -1.0, 1.0))
		var end: float = h * (1.0 - 0.45 * absf(x0 / w - 0.5) * 2.0 * dice.randf() - 0.10 * dice.randf())
		var turn: float = dice.randf() * TAU
		var bright: float = 0.62 + 0.6 * dice.randf()
		var white: bool = dice.randf() < grey * 2.0  # white hairs catch more light than the others
		for y: int in int(end):
			var f: float = float(y) / h
			var x: int = int(x0 + (w * 0.5 - x0) * 0.22 * f * f + (w * 0.018 + curl * w * 0.05) * sin(f * (6.0 + 22.0 * curl) + turn) * f)
			if x < 0 or x >= w:
				continue
			var c: Color = Color(0.33, 0.322, 0.308) if white else root.lerp(tip, _step(0.10, 0.72, f))
			out.set_pixel(rect.position.x + x, rect.position.y + y, _times(c, bright, bright, bright).linear_to_srgb())


## A garment's colours and values, as the cloth shader takes them.
static func tint(g: Dictionary, look: Dictionary, key: String) -> Color:
	var base: String = look.get("colour", "#808080")
	var v: Variant = g.get(key)
	if v == null and key != "colour" and g.get("colour") != null and (not look.has(key) or look[key] == base):
		v = g["colour"]
	if v == null:
		v = look.get(key, base)
	return Color.from_string(str(v), Color.GRAY).srgb_to_linear()


static func pattern_of(g: Dictionary, look: Dictionary) -> int:
	var name: Variant = g.get("pattern")
	return PATTERNS.get(str(look.get("pattern", "none") if name == null else name), 0)


func cloth(out: Image, g: Dictionary, rect: Rect2i) -> void:
	var name: String = g["name"]
	var d: PeopleStore.Garment = _store.garment(name)
	var raw: PackedByteArray = _d.bytes
	var at: int = _d.at("info_" + name)
	var one: Color = tint(g, d.look, "colour")
	var two: Color = tint(g, d.look, "tint2")
	var three: Color = tint(g, d.look, "tint3")
	var ink: Color = tint(g, d.look, "print_colour" if g.get("print_colour") != null else "tint2")
	var size: float = maxf(0.2, PeopleTailor.number(g, "print_size", 1.0))
	var pattern: int = pattern_of(g, d.look)
	var worn_: Variant = g.get("worn", d.look.get("worn", 0.0))
	var worn: float = str(worn_).to_float()
	var steel: Color = Color(0.62, 0.60, 0.56).lerp(two, 0.35)
	for y: int in rect.size.y:
		for x: int in rect.size.x:
			var i: int = at + (y * rect.size.x + x) * 4
			var shade: float = raw[i] / 255.0
			var z: float = raw[i + 2] / 127.5
			var c: Color = one
			if pattern > 0:
				c = c.lerp(ink, _printed(Vector2((x + 0.5) / rect.size.x, 1.0 - (y + 0.5) / rect.size.y) * d.metres / size, pattern) * (1.0 - _step(0.2, 0.6, z)))
			c = c.lerp(two, _step(0.25, 0.75, z) * (1.0 - _step(1.25, 1.75, z))).lerp(three, _step(1.25, 1.75, z))
			if worn > 0.0:
				var k: float = clampf(worn * (_step(-0.05, 0.22, shade - 0.8) * 0.45 + 0.09), 0.0, 0.8)
				c = c.lerp(Color(c.r * 1.7 + 0.045, c.g * 1.7 + 0.05, c.b * 1.7 + 0.055), k)
			var s: float = (0.72 + 0.34 * _step(0.45, 0.95, shade)) * (0.75 + 0.25 * (0.55 + 0.45 * _step(0.35, 0.85, shade)))
			c = _times(c, s, s, s).lerp(steel, _step(0.25, 0.6, raw[i + 3] / 255.0))
			out.set_pixel(rect.position.x + x, rect.position.y + y, c.clamp().linear_to_srgb())


# From afar a small print is its own average; stripes and squares still show.
static func _printed(m: Vector2, pattern: int) -> float:
	match pattern:
		1:
			return _step(-0.12, 0.12, sin(m.y * TAU / 0.030))
		2:
			return 0.05
		3:
			return clampf((_step(-0.1, 0.1, sin(m.x * TAU / 0.055)) + _step(-0.1, 0.1, sin(m.y * TAU / 0.055))) * 0.36, 0.0, 1.0)
		4:
			return 0.10
	return 0.24
