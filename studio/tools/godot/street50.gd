@warning_ignore_start("unsafe_call_argument", "unsafe_cast", "unsafe_method_access", "unsafe_property_access")
extends SceneTree
# Fifty people of the street, each at the level its distance deserves, in one large picture.
func _initialize() -> void:
	var street = load("res://people/demo/street.gd").new(); root.add_child(street); root.msaa_3d = Viewport.MSAA_4X
	var c := Camera3D.new(); c.fov = 38.0; c.near = 0.05; c.far = 300.0; root.add_child(c); c.look_at_from_position(Vector3(1.5, 1.85, 9.0), Vector3(-0.5, 0.95, -3.0)); c.current = true
	root.size = Vector2i(64, 36); await process_frame; RenderingServer.render_loop_enabled = false
	street.add_walkers(50, 50)
	var dice := RandomNumberGenerator.new(); dice.seed = 5; var i := 0
	for w in street.walkers:
		var lane: int = i / 10; var z: float = 2.6 - lane * 1.75; var reach: float = (9.0 - z) * 0.60
		w.at = Vector3(((i % 10 + 0.5 + 0.5 * (lane % 2) - 0.25) / 10.0 * 2.0 - 1.0) * reach + dice.randf_range(-0.15, 0.15), 0.0, z + dice.randf_range(-0.3, 0.3)); w.step(0.0); i += 1
	street.set_levels(c.position, 0)
	for k: int in 45: await process_frame
	var waited := 0
	while street.library.busy() > 0 or street.walkers.any(func(w) -> bool: return not w.view.is_composed()):
		OS.delay_msec(60); waited += 1
		if waited % 40 == 0: RenderingServer.force_draw(false)
		await process_frame
	for k: int in 30: await process_frame
	var n := [0, 0, 0, 0]
	for w in street.walkers: n[w.view.level] += 1
	root.size = Vector2i(2560, 1440); RenderingServer.render_loop_enabled = true
	for k: int in 3: await process_frame
	await RenderingServer.frame_post_draw
	print("levels close/near/medium/far ", n, " composed, triangles ", RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_PRIMITIVES_IN_FRAME))
	root.get_texture().get_image().save_png(OS.get_environment("PEOPLE_OUT") + "/street_50.png"); quit()
