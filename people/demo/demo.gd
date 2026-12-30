@warning_ignore_start("return_value_discarded")
extends Node3D
## Sixteen people up close and two hundred down the street. Drag turns the camera, the wheel brings it nearer, the keys are written on the screen.

const Street: GDScript = preload("street.gd")
const CLIPS: Array[StringName] = [&"idle", &"walkN1", &"run", &"sitIdle", &"crouchIdle", &"phone", &"bikePedal", &"carDrive", &"dance", &"talk", &"wave", &"laugh"]
const FACES: PackedStringArray = ["", "joy", "sadness", "anger", "surprise"]
const FACES_SHOWN: PackedStringArray = ["natural", "alegria", "tristeza", "raiva", "surpresa"]
const TURN: float = 0.35  # seconds from one movement to the next
const LENS: float = 40.0  # degrees
const NEAREST: float = 2.2  # metres: whoever looks closer takes a longer lens, as in a portrait; from half a metre every face is all nose

@export var crowd: int = 200
## Different persons among the crowd.
@export var crowd_looks: int = 48

var _street: Street
var _people: Array[PersonView] = []
var _label: Label = Label.new()
var _camera: Camera3D = Camera3D.new()
var _clip: int = 0
var _before: int = 0
var _since: float = 9.0
var _seconds: float = 0.0
var _face: int = 0
var _windy: bool = false
var _first_seed: int = 0
var _look_at: Vector3 = Vector3(0.0, 1.05, 0.6)
var _yaw: float = 0.12
var _pitch: float = 0.08
var _far: float = 6.5  # how near it looks, metres at the usual lens


func _ready() -> void:
	get_viewport().msaa_3d = Viewport.MSAA_4X
	_street = Street.new()
	add_child(_street)
	_camera.near = 0.05
	_camera.far = 300.0
	add_child(_camera)
	for i: int in 16:
		var p: PersonView = PersonView.new()
		add_child(p)
		_people.append(p)
	_dress()
	_street.add_walkers(crowd, crowd_looks)
	_label.position = Vector2(18.0, 14.0)
	_label.add_theme_color_override("font_outline_color", Color(0.0, 0.0, 0.0, 0.7))
	_label.add_theme_constant_override("outline_size", 6)
	var layer: CanvasLayer = CanvasLayer.new()
	layer.add_child(_label)
	add_child(layer)
	_place_camera()


func _dress() -> void:
	for i: int in 16:
		_people[i].setup(_street.library, _street.library.cast()[i] if _first_seed == 0 else _street.library.person(_first_seed + i, i))


func _process(delta: float) -> void:
	_seconds += delta
	_since += delta
	_street.walk(delta)
	var lens: float = tan(deg_to_rad(_camera.fov * 0.5)) / tan(deg_to_rad(LENS * 0.5))
	_street.set_levels(_camera.position, 2, lens)
	_street.library.wind = Vector3(sin(_seconds * 0.7) * 3.0 + 5.0, 0.0, sin(_seconds * 1.3) * 3.0) if _windy else Vector3.ZERO
	var blend: float = clampf(_since / TURN, 0.0, 1.0)
	for i: int in 16:
		var at: Vector3 = _spot(i)
		var own: float = _seconds + i * 0.37
		var head: Vector3 = at + Vector3(0.0, 1.4, 0.0)
		_people[i].set_level(_street.library.level_for(_camera.position.distance_to(head) * (lens if _camera.is_position_in_frustum(head) else 1.0), _people[i].level))  # the lens brings near whom it shows, not their neighbours
		_people[i].face(_expression(i, own))
		_people[i].pose(Transform3D(Basis.IDENTITY, at), CLIPS[_before], own, CLIPS[_clip], own, blend)
	_label.text = "%d quadros/s · %s · rosto: %s\n[espaço] outro movimento   [E] outra expressão   [N] outras 16 pessoas   [V] vento: %s   [M] medir desempenho\narraste para girar · roda para aproximar · setas para andar%s" % [
		roundi(Engine.get_frames_per_second()), CLIPS[_clip], FACES_SHOWN[_face], "ligado" if _windy else "desligado", "" if _street.library.busy() == 0 else "\npreparando %d pessoas..." % _street.library.busy()]


@warning_ignore("integer_division")
func _spot(i: int) -> Vector3:
	return Vector3((i % 8 - 3.5) * 1.15 + (0.55 if i >= 8 else 0.0), 0.0, 1.6 if i < 8 else 0.0)


## The expression chosen, with blinks and a slowly moving gaze. When none is chosen the acted faces do all that by themselves.
func _expression(i: int, t: float) -> PackedFloat32Array:
	var w: PackedFloat32Array = PackedFloat32Array()
	w.resize(PeopleComposer.FACE.size())
	if _face == 0:
		return w
	var each: float = 3.1 + (i * 7 % 5) * 0.45
	var now: float = fmod(t + i * 1.7, each)
	w[PeopleComposer.FACE.find("blink")] = clampf(1.0 - absf(now - 0.09) / 0.09, 0.0, 1.0)
	var gaze: float = sin(t * 0.45 + i) * 0.35
	w[PeopleComposer.FACE.find("look_left")] = maxf(gaze, 0.0)
	w[PeopleComposer.FACE.find("look_right")] = maxf(-gaze, 0.0)
	w[PeopleComposer.FACE.find(FACES[_face])] = 0.85
	return w


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion:
		var moved: InputEventMouseMotion = event
		if moved.button_mask & MOUSE_BUTTON_MASK_LEFT:
			_yaw -= moved.relative.x * 0.006
			_pitch = clampf(_pitch + moved.relative.y * 0.005, -0.1, 1.2)
	elif event is InputEventMouseButton:
		var click: InputEventMouseButton = event
		if click.button_index == MOUSE_BUTTON_WHEEL_UP:
			_far = maxf(_far * 0.9, 0.45)
		elif click.button_index == MOUSE_BUTTON_WHEEL_DOWN:
			_far = minf(_far * 1.1, 40.0)
		_look_at.y = lerpf(1.58, 1.05, clampf((_far - 0.6) / 4.0, 0.0, 1.0))
	elif event is InputEventKey:
		var key: InputEventKey = event
		if key.pressed:
			_key(key.keycode, key.echo)
	_place_camera()


func _key(code: Key, held: bool) -> void:
	var right: Vector3 = Vector3(cos(_yaw), 0.0, -sin(_yaw))
	match code:
		KEY_LEFT:
			_look_at -= right * 0.12
		KEY_RIGHT:
			_look_at += right * 0.12
		KEY_UP:
			_look_at -= Vector3(sin(_yaw), 0.0, cos(_yaw)) * 0.12
		KEY_DOWN:
			_look_at += Vector3(sin(_yaw), 0.0, cos(_yaw)) * 0.12
	if held:
		return
	match code:
		KEY_SPACE:
			_before = _clip
			_clip = (_clip + 1) % CLIPS.size()
			_since = 0.0
		KEY_E:
			_face = (_face + 1) % FACES.size()
		KEY_N:
			_first_seed += 100
			_dress()
		KEY_V:
			_windy = not _windy
		KEY_M:
			var here: Script = get_script()
			get_tree().change_scene_to_file(here.resource_path.get_base_dir().path_join("measure.tscn"))


func _place_camera() -> void:
	var away: float = maxf(_far, NEAREST)
	_camera.fov = rad_to_deg(2.0 * atan(tan(deg_to_rad(LENS * 0.5)) * _far / away))
	var from: Vector3 = Vector3(sin(_yaw) * cos(_pitch), sin(_pitch), cos(_yaw) * cos(_pitch)) * away
	_camera.look_at_from_position(_look_at + from, _look_at)
