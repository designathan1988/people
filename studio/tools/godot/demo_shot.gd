@warning_ignore_start("unsafe_call_argument", "unsafe_cast", "unsafe_method_access", "unsafe_property_access")
extends SceneTree
func _initialize() -> void:
	var d: Node3D = (load("res://people/demo/demo.tscn") as PackedScene).instantiate(); root.add_child(d)
	await process_frame
	root.size = Vector2i(64, 36); RenderingServer.render_loop_enabled = false
	await ready_(d)
	print("composed")
	await calm_(40)
	var shots := {"wide": [6.5, Vector3(0, 1.05, .6), 0], "portrait": [.55, Vector3(-.575, 1.56, 1.6), 0], "talk": [.75, Vector3(-.575, 1.50, 1.6), 9], "crowd": [16.0, Vector3(0, 1.0, -4.0), 1]}
	for k: String in shots:
		RenderingServer.render_loop_enabled = false; root.size = Vector2i(64, 36); d._far = shots[k][0]; d._look_at = shots[k][1]; d._before = shots[k][2]; d._clip = shots[k][2]; d._place_camera()
		await calm_(30)
		await ready_(d)
		root.size = Vector2i(1280, 720); RenderingServer.render_loop_enabled = true
		for i: int in 3: await process_frame
		await RenderingServer.frame_post_draw
		root.get_texture().get_image().save_png(OS.get_environment("PEOPLE_OUT") + "/demo_%s.png" % k); print(Time.get_ticks_msec(), " ms"); print(k, " fov ", d._camera.fov, " levels ", d._people.map(func(p: PersonView) -> int: return p.level))
	quit()


# while files are read nothing is drawn, and the physics that still runs is kept to few steps
func ready_(d: Node3D) -> void:
	var t := Time.get_ticks_msec(); var n := 0
	while d._street.library.busy() > 0 or d._people.any(func(p: PersonView) -> bool: return not p.is_composed()):
		OS.delay_msec(60); n += 1
		if n % 40 == 0: RenderingServer.force_draw(false)
		await process_frame
	print("ready after ms ", Time.get_ticks_msec() - t, " frames ", n)


# hair and cloth come to rest undrawn; every few steps what was asked of the graphics card is carried out
func calm_(n: int) -> void:
	for i: int in n:
		if i % 10 == 0: RenderingServer.force_draw(false)
		await process_frame
