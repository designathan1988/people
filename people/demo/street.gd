@warning_ignore_start("return_value_discarded")
extends Node3D
## Light, ground and houses for the demo and the measurement, and the people who walk there.

const HOUSE: Shader = preload("house.gdshader")
const GROUND: Shader = preload("ground.gdshader")
const WALKS: Array[StringName] = [&"walk", &"walkN1", &"walkN2", &"walkN3", &"walkStroll", &"walkCool", &"walkFast", &"walkSlow"]
const HALF: float = 60.0  # half the street's length


## Somebody who goes from one end of the street to the other, for ever.
class Walker:
	var view: PersonView
	var clip: StringName
	var speed: float
	var seconds: float
	var at: Vector3
	var way: float

	func step(delta: float) -> void:
		seconds += delta
		at.x += way * speed * delta
		if absf(at.x) > HALF:
			at.x = -way * HALF
		view.pose(place(), clip, seconds)

	func place() -> Transform3D:
		return Transform3D(Basis(Vector3.UP, way * PI * 0.5), at)


var library: PeopleLibrary = PeopleLibrary.new()
var walkers: Array[Walker] = []
var sun: DirectionalLight3D = DirectionalLight3D.new()


func _init() -> void:
	add_child(library)
	_light()
	_ground()


func _light() -> void:
	var sky_look: ProceduralSkyMaterial = ProceduralSkyMaterial.new()
	sky_look.sky_top_color = Color(0.36, 0.47, 0.62)
	sky_look.sky_horizon_color = Color(0.82, 0.83, 0.84)
	sky_look.ground_horizon_color = Color(0.62, 0.62, 0.60)
	sky_look.ground_bottom_color = Color(0.30, 0.29, 0.27)
	var sky: Sky = Sky.new()
	sky.sky_material = sky_look
	var e: Environment = Environment.new()
	e.background_mode = Environment.BG_SKY
	e.sky = sky
	e.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	e.ambient_light_energy = 0.75
	e.tonemap_mode = Environment.TONE_MAPPER_AGX
	e.tonemap_exposure = 1.1
	e.adjustment_enabled = true
	e.adjustment_saturation = 1.14
	e.ssao_enabled = true
	e.ssao_radius = 0.35
	e.fog_enabled = true
	e.fog_light_color = Color(0.72, 0.78, 0.84)
	e.fog_density = 0.0025
	var world: WorldEnvironment = WorldEnvironment.new()
	world.environment = e
	add_child(world)
	sun.rotation_degrees = Vector3(-42.0, -32.0, 0.0)
	sun.light_color = Color(1.0, 0.93, 0.83)
	sun.light_energy = 1.9
	sun.shadow_enabled = true
	sun.shadow_blur = 0.5  # more of it also widens the gap that Godot leaves round what casts a shadow, and hair loses its own on the forehead
	sun.shadow_bias = 0.02
	sun.shadow_normal_bias = 1.0
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_4_SPLITS
	sun.directional_shadow_max_distance = 45.0
	sun.directional_shadow_split_1 = 0.07
	sun.directional_shadow_split_2 = 0.2
	sun.directional_shadow_split_3 = 0.5
	add_child(sun)


func _ground() -> void:
	# pavement in front (z -4 to 6), the street, the far pavement, the houses
	_box(Vector3(140.0, 0.2, 12.0), Vector3(0.0, -0.1, 0.0), GROUND, 0.0)
	_box(Vector3(140.0, 0.2, 8.0), Vector3(0.0, -0.22, -10.0), GROUND, 1.0)
	_box(Vector3(140.0, 0.2, 5.0), Vector3(0.0, -0.1, -16.5), GROUND, 0.0)
	var dice: RandomNumberGenerator = RandomNumberGenerator.new()
	dice.seed = 7
	var x: float = -70.0
	while x < 70.0:
		var wide: float = dice.randf_range(8.0, 14.0)
		var high: float = 3.2 * dice.randi_range(2, 5) + 0.6
		_box(Vector3(wide, high, 10.0), Vector3(x + wide * 0.5, high * 0.5, -24.0), HOUSE, dice.randf())
		x += wide


func _box(size: Vector3, at: Vector3, shader: Shader, kind: float) -> void:
	var mesh: BoxMesh = BoxMesh.new()
	mesh.size = size
	var look: ShaderMaterial = ShaderMaterial.new()
	look.shader = shader
	look.set_shader_parameter("kind", kind)
	look.set_shader_parameter("size", size)
	var node: MeshInstance3D = MeshInstance3D.new()
	node.mesh = mesh
	node.position = at
	node.material_override = look
	add_child(node)


## People walking along both pavements. `looks` different persons are drawn from the seeds after the sixteen of the cast.
func add_walkers(count: int, looks: int) -> void:
	var dice: RandomNumberGenerator = RandomNumberGenerator.new()
	dice.seed = 11
	for i: int in count:
		var w: Walker = Walker.new()
		var who: int = i % looks
		var a: PersonAppearance = library.cast()[who] if who < 16 else library.person(who * 37)
		w.view = PersonView.new()
		add_child(w.view)
		w.view.setup(library, a)
		w.view.set_level(3)
		w.clip = WALKS[dice.randi_range(0, WALKS.size() - 1)]
		w.speed = library.clip_speed(a, w.clip).z
		w.seconds = dice.randf_range(0.0, 10.0)
		w.way = 1.0 if dice.randf() < 0.5 else -1.0
		var lane: float = dice.randf_range(-18.4, -14.6) if dice.randf() < 0.35 else dice.randf_range(-5.6, -1.6)
		w.at = Vector3(dice.randf_range(-HALF, HALF), 0.0, lane)
		w.step(0.0)
		walkers.append(w)


## Each walker at the level its distance deserves; medium at best, or as good as it gets. A long lens makes the distance shorter: `lens` times.
func set_levels(eye: Vector3, best: int, lens: float = 1.0) -> void:
	for w: Walker in walkers:
		w.view.set_level(maxi(best, library.level_for(eye.distance_to(w.at + Vector3(0.0, 1.0, 0.0)) * lens, w.view.level)))


func walk(delta: float) -> void:
	for w: Walker in walkers:
		w.step(delta)
