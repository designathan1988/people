@warning_ignore_start("return_value_discarded")
extends Control
## Measures on this machine what the people cost at 1920 x 1080: milliseconds of the graphics card, triangles, draws, memory.
## Prints the table, shows it, and keeps it in user://people_measure.txt.
## Without a graphics card, or with `-- quick` on the command line, it takes the fewest frames that count and tells no milliseconds: only what is drawn and kept.

const Street: GDScript = preload("street.gd")
const SIZE: Vector2i = Vector2i(1920, 1080)
const MB: float = 1048576.0

var _screen: SubViewport = SubViewport.new()
var _street: Street
var _camera: Camera3D = Camera3D.new()
var _text: Label = Label.new()
var _lines: PackedStringArray = PackedStringArray()
var _views: Array[PersonView] = []
var _spots: Array[Vector3] = []
var _seconds: float = 0.0
var _no_card: bool = false
var _quick: bool = OS.get_cmdline_user_args().has("quick")
var _frames: int = 240


class Cost:
	var gpu: float
	var hair: float
	var cpu: float
	var triangles: int
	var draws: int
	var textures: float
	var meshes: float
	var memory: float  # both
	var total: float  # all that Godot asked for, with the space it uses to send them


func _ready() -> void:
	_no_card = RenderingServer.get_video_adapter_type() == RenderingDevice.DEVICE_TYPE_CPU
	if _no_card or _quick:
		_frames = 2
	DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_DISABLED)
	set_anchors_preset(Control.PRESET_FULL_RECT)
	_screen.size = SIZE
	_screen.own_world_3d = true
	_screen.msaa_3d = Viewport.MSAA_4X
	_screen.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	add_child(_screen)
	var picture: TextureRect = TextureRect.new()
	picture.texture = _screen.get_texture()
	picture.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	picture.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	picture.set_anchors_preset(Control.PRESET_FULL_RECT)
	add_child(picture)
	_text.position = Vector2(18.0, 14.0)
	_text.add_theme_color_override("font_outline_color", Color(0.0, 0.0, 0.0, 0.8))
	_text.add_theme_constant_override("outline_size", 6)
	add_child(_text)
	_street = Street.new()
	_screen.add_child(_street)
	_camera.near = 0.05
	_camera.far = 300.0
	_screen.add_child(_camera)
	RenderingServer.viewport_set_measure_render_time(_screen.get_viewport_rid(), true)
	_run()


func _process(delta: float) -> void:
	if _screen.render_target_update_mode == SubViewport.UPDATE_DISABLED:
		return
	_seconds += delta
	_street.walk(delta)
	for i: int in _views.size():
		_views[i].pose(Transform3D(Basis.IDENTITY, _spots[i]), &"walkN1", _seconds + i * 0.3)


func _say(line: String) -> void:
	_lines.append(line)
	_text.text = "\n".join(_lines)
	print(line)


func _run() -> void:
	_say("%s · %s · Godot %s · %d x %d · MSAA 4x" % [RenderingServer.get_video_adapter_name(), OS.get_processor_name(), str(Engine.get_version_info()["string"]), SIZE.x, SIZE.y])
	if _no_card:
		_say("Sem placa de vídeo: só contagens, nenhum tempo.")
	# somebody else's pipelines and pictures must not count: everything is shown once before
	_look(Vector3(0.82, 1.62, 2.05), Vector3(0.0, 1.5, 0.0), 17.0)  # as portraits are taken: from two metres, through a long lens
	var empty_face: Cost = await _cost()
	await _person(0, 0, false)
	var face: Cost = await _cost()
	var one_strands: int = _strands()
	_look(Vector3(1.0, 1.4, 3.0), Vector3(0.0, 0.95, 0.0))
	var body: Cost = await _cost()
	var one_strands_far: int = _strands()
	_drop()
	var empty_body: Cost = await _cost()
	_say("1 pessoa de perto, cabelo solto, só o rosto na tela: %s" % _difference(face, empty_face, one_strands))
	_say("1 pessoa de perto, cabelo solto, corpo inteiro a 3 m: %s" % _difference(body, empty_body, one_strands_far))
	_say("   meta: até 1,5 ms")
	# the first person makes Godot set up its buffers for skin and edges; they are the picture's, not the people's
	_say("   (com a primeira pessoa o Godot reserva %.0f MB de telas de trabalho para %d x %d com MSAA 4x; não contam abaixo)" % [empty_body.memory - empty_face.memory, SIZE.x, SIZE.y])
	for i: int in 16:
		await _person(i, 0 if i < 2 else 1)
	_look(Vector3(0.0, 1.5, 6.5), Vector3(0.0, 1.0, 0.0))
	var sixteen: Cost = await _cost()
	_say("16 pessoas de perto (2 em close, 14 em near): %.0f MB = %.0f de texturas e %.0f de malhas" % [sixteen.memory - empty_body.memory, sixteen.textures - empty_body.textures, sixteen.meshes - empty_body.meshes])
	_say("   %s" % _difference(sixteen, empty_body, _strands()))
	_say("   meta: até 400 MB")
	_look(Vector3(0.0, 2.6, 9.0), Vector3(0.0, 0.6, -6.0))
	var before: Cost = await _cost()
	_street.add_walkers(200, 48)
	await _composed()
	_street.set_levels(_camera.position, 2)
	var crowd: Cost = await _cost()
	_say("200 pessoas na rua, média e longe: %s" % _difference(crowd, before, 0))
	_say("   %d pessoas de 48 aparências em %d desenhos de multidão, %d mil triângulos sem sombra" % [_street.library.crowd.people(), _street.library.crowd.draws(), roundi(_street.library.crowd.triangles() / 1000.0)])
	_say("   meta: até 1,5 ms")
	_say("Tudo junto: %.0f MB; %.0f MB no contador geral do Godot, que soma as telas de trabalho e o espaço de envio" % [crowd.memory - empty_body.memory, crowd.total])
	var file: FileAccess = FileAccess.open("user://people_measure.txt", FileAccess.WRITE)
	file.store_string("\n".join(_lines) + "\n")
	file.close()
	_say("Guardado em %s" % ProjectSettings.globalize_path("user://people_measure.txt"))
	if _quick or _no_card:
		get_tree().quit()


func _look(from: Vector3, to: Vector3, lens: float = 40.0) -> void:
	_camera.fov = lens
	_camera.look_at_from_position(from, to)


@warning_ignore("integer_division")
func _person(who: int, level: int, in_row: bool = true) -> void:
	var v: PersonView = PersonView.new()
	_street.add_child(v)
	v.setup(_street.library, _street.library.cast()[who])
	v.set_level(level)
	_spots.append(Vector3((who % 8 - 3.5) * 1.15, 0.0, 1.6 if who < 8 else 0.0) if in_row else Vector3.ZERO)
	_views.append(v)
	await _composed()


func _composed() -> void:
	if _no_card:  # nobody looks meanwhile: drawing on the processor would keep it from composing people
		_screen.render_target_update_mode = SubViewport.UPDATE_DISABLED
	await get_tree().process_frame
	while _street.library.busy() > 0:
		await get_tree().process_frame
	_screen.render_target_update_mode = SubViewport.UPDATE_ALWAYS


func _strands() -> int:
	var n: int = 0
	for v: PersonView in _views:
		n += v.count_strands()
	return n


func _drop() -> void:
	for v: PersonView in _views:
		v.queue_free()
	_views.clear()
	_spots.clear()


# The middle one of many frames, after some to warm up.
func _cost() -> Cost:
	var gpu: PackedFloat32Array = PackedFloat32Array()
	var hair: PackedFloat32Array = PackedFloat32Array()
	var cpu: PackedFloat32Array = PackedFloat32Array()
	var screen: RID = _screen.get_viewport_rid()
	for i: int in _frames + _frames / 2.0:
		await get_tree().process_frame
		if i < _frames / 2.0:
			continue
		gpu.append(RenderingServer.viewport_get_measured_render_time_gpu(screen))
		cpu.append(RenderingServer.viewport_get_measured_render_time_cpu(screen) + Performance.get_monitor(Performance.TIME_PROCESS) * 1000.0)
		hair.append(_street.library.hair_milliseconds())
	var c: Cost = Cost.new()
	c.gpu = _middle(gpu)
	c.hair = _middle(hair)
	c.cpu = _middle(cpu)
	for kind: RenderingServer.ViewportRenderInfoType in [RenderingServer.VIEWPORT_RENDER_INFO_TYPE_VISIBLE, RenderingServer.VIEWPORT_RENDER_INFO_TYPE_SHADOW]:
		c.triangles += RenderingServer.viewport_get_render_info(screen, kind, RenderingServer.VIEWPORT_RENDER_INFO_PRIMITIVES_IN_FRAME)
		c.draws += RenderingServer.viewport_get_render_info(screen, kind, RenderingServer.VIEWPORT_RENDER_INFO_DRAW_CALLS_IN_FRAME)
	c.textures = RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TEXTURE_MEM_USED) / MB
	c.meshes = RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_BUFFER_MEM_USED) / MB
	c.memory = c.textures + c.meshes
	c.total = RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_VIDEO_MEM_USED) / MB
	return c


static func _middle(values: PackedFloat32Array) -> float:
	values.sort()
	return values[int(values.size() / 2.0)]


func _difference(with: Cost, without: Cost, strands: int) -> String:
	var counts: String = "%.2f milhões de triângulos com sombras, %s%d desenhos, %.0f MB" % [(with.triangles - without.triangles) / 1e6, "%d mil fios, " % roundi(strands / 1000.0) if strands > 0 else "", with.draws - without.draws, with.memory - without.memory]
	if _no_card:
		return counts
	return "%.2f ms na placa (%.2f do movimento do cabelo), %.2f ms no processador, %s" % [with.gpu - without.gpu + with.hair, with.hair, with.cpu - without.cpu, counts]
