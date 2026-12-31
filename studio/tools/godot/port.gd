@warning_ignore_start("unsafe_call_argument", "unsafe_cast", "integer_division", "unsafe_method_access", "unsafe_property_access", "narrowing_conversion")
extends SceneTree
# port.gd -- dir=out frames=8 shot=name,who,clip,t,yaw,pitch,view,zoom,level[,acting:0][,face:v...] ...   the page's studio light and its cameras (VIEWS in studio.js)
const VIEWS := {"hands": [9, Vector3(0.03, -0.07, 0.03), 1.2, 15.1], "face": [11, Vector3(0, .040, .05), 1.9, 10.05], "bust": [11, Vector3(0, -.02, .02), 2.4, 14.65], "eyes": [11, Vector3(.031, .036, .10), .55, 8.1], "mouth": [11, Vector3(0, -.028, .10), .70, 9.5], "hair": [11, Vector3(0, -.01, 0), 2.4, 15.65], "feet": [-1, Vector3.ZERO, 3.1, 12.0], "three": [-1, Vector3.ZERO, 3.1, 36.0], "chest": [-1, Vector3.ZERO, 3.1, 17.0], "nine": [-1, Vector3.ZERO, 9.0, 40.0], "body": [-1, Vector3.ZERO, 5.6, 20.55]}
const SKY := """shader_type sky;
vec3 box(vec3 d, vec3 at, vec3 c, vec2 s) { vec3 n = normalize(at); vec3 t = normalize(cross(vec3(0.0, 1.0, 0.0), n)); vec3 u = cross(n, t); float z = dot(d, n); vec2 p = vec2(dot(d, t), dot(d, u)) / max(z, 0.02); vec2 g = 1.0 - smoothstep(s - 0.05, s + 0.05, abs(p)); return c * g.x * g.y * smoothstep(-0.1, 0.25, z); }
void sky() { vec3 d = EYEDIR; float m = smoothstep(-0.05, 0.05, d.y + 0.02); vec3 hor = vec3(0.26, 0.26, 0.27); vec3 gr = vec3(0.125, 0.115, 0.108); vec3 a = mix(hor, vec3(0.29, 0.30, 0.325), pow(clamp(d.y, 0.0, 1.0), 0.55)); vec3 b = mix(hor * 0.55 + gr * 0.45, gr, clamp(-d.y * 3.0, 0.0, 1.0));
COLOR = mix(b, a, m) + box(d, vec3(-0.62, 0.42, 0.72), vec3(7.5, 7.1, 6.6), vec2(0.46, 0.62)) + box(d, vec3(0.92, 0.15, 0.25), vec3(1.5, 1.65, 1.9), vec2(0.28, 0.85)) + box(d, vec3(0.25, 0.95, 0.30), vec3(1.9, 1.9, 2.0), vec2(0.7, 0.5)); }"""
func _initialize() -> void:
	main()
func main() -> void:
	var opt: Dictionary[String, String] = {}
	var shots: Array[PackedStringArray] = []
	for a: String in OS.get_cmdline_user_args():
		if a.begins_with("shot="): shots.append(a.substr(5).split(","))
		else: opt[a.get_slice("=", 0)] = a.get_slice("=", 1)
	var world := Node3D.new(); root.add_child(world); root.msaa_3d = Viewport.MSAA_4X
	var env := WorldEnvironment.new(); var e := Environment.new(); var sky := Sky.new(); var sm := ShaderMaterial.new(); var sh := Shader.new(); sh.code = SKY; sm.shader = sh; sky.sky_material = sm; sky.process_mode = Sky.PROCESS_MODE_QUALITY; e.sky = sky
	e.background_mode = Environment.BG_COLOR; e.background_color = Color(0.30, 0.32, 0.35); e.ambient_light_source = Environment.AMBIENT_SOURCE_SKY; e.ambient_light_color = Color.BLACK; e.ambient_light_sky_contribution = float(opt.get("ambient", "0.28")); e.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	e.tonemap_mode = Environment.TONE_MAPPER_AGX; e.tonemap_exposure = float(opt.get("exposure", "1.1")); e.adjustment_enabled = true; e.adjustment_saturation = 1.14; e.ssao_enabled = true; e.ssao_radius = 0.12; env.environment = e; world.add_child(env)
	for l: Array in [[Vector3(-.50, .46, .80), Color(3.9, 3.7, 3.45), true], [Vector3(.80, .30, -.62), Color(1.5, 1.6, 1.9), false]]:
		var sun := DirectionalLight3D.new(); var c: Color = l[1]; var k: float = maxf(c.r, maxf(c.g, c.b)); sun.light_color = Color(c.r / k, c.g / k, c.b / k).linear_to_srgb(); sun.light_energy = k / PI; sun.shadow_enabled = l[2]; sun.light_angular_distance = 4.0; sun.shadow_normal_bias = float(opt.get("nbias", "2")); sun.shadow_bias = float(opt.get("bias", "0.1")); sun.light_angular_distance = float(opt.get("angle", "0")); sun.shadow_blur = float(opt.get("blur", "3")); sun.directional_shadow_max_distance = float(opt.get("reach", "6.0")); sun.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL; world.add_child(sun); sun.look_at_from_position(l[0], Vector3.ZERO)
	var floor_ := MeshInstance3D.new(); var pm := PlaneMesh.new(); pm.size = Vector2(12, 12); floor_.mesh = pm; var fm := StandardMaterial3D.new(); fm.albedo_color = Color(0.33, 0.34, 0.36); fm.roughness = 0.9; floor_.material_override = fm; world.add_child(floor_)
	var cam := Camera3D.new(); world.add_child(cam)
	RenderingServer.directional_soft_shadow_filter_set_quality(int(opt.get("filter", "5")) as RenderingServer.ShadowQuality)
	var lib := PeopleLibrary.new(); world.add_child(lib); lib.simulate_hair = opt.get("sim", "1") == "1"
	var last_at := Vector3(0, 1.6, 0); var p: PersonView = null; var now := -1; var n: int = int(opt.get("frames", "6"))
	for s: PackedStringArray in shots:
		var who := int(s[1]); var level := int(s[8])
		if who != now:
			if p != null: p.release(); p.queue_free()
			p = PersonView.new(); world.add_child(p); p.setup(lib, dressed(lib.cast()[who], opt.get("top", ""))); p.set_hair_share(float(opt.get("hair", "1"))); now = who
		var t0 := Time.get_ticks_msec(); p.set_level(level)
		var quiet: bool = opt.get("quiet", "1") == "1"; if quiet: RenderingServer.render_loop_enabled = false
		while not p.is_composed(): await process_frame
		var took := Time.get_ticks_msec() - t0
		var w := PackedFloat32Array(); w.resize(13); p.acting = 1.0
		for i: int in range(9, s.size()):
			if s[i].begins_with("acting"): p.acting = float(s[i].get_slice(":", 1))
			else: w[PeopleComposer.FACE.find(s[i].get_slice(":", 0))] = float(s[i].get_slice(":", 1))
		if opt.has("off") and p._face != null:
			var none := ShaderMaterial.new(); none.shader = Shader.new(); none.shader.code = "shader_type spatial; void fragment(){ discard; }"
			for i: int in p._face.mesh.get_surface_count():
				if (p._face.mesh as ArrayMesh).surface_get_name(i) in opt["off"].split("+"): p._face.set_surface_override_material(i, none)
		var v: Array = VIEWS[s[6]]; cam.fov = float(v[3]); cam.near = 0.1 if not s[6] in ["body", "nine", "feet", "three", "chest"] else 0.3
		var full: Vector2i = root.size; var calm := int(opt.get("settle", "45"))
		if level < 2 and calm > 0:  # the hair comes to rest, in a tiny window with few strands
			root.size = Vector2i(64, 76); p.set_hair_share(0.02)
			for i: int in calm:
				p.pose(Transform3D.IDENTITY, StringName(s[2]), float(s[3]) - (calm + n - i) / 60.0); await process_frame
				if quiet and i % 20 == 19 and opt.get("flush", "0") == "1": RenderingServer.force_draw(false)
			root.size = full; p.set_hair_share(float(opt.get("hair", "1")))
		var t1 := Time.get_ticks_msec(); 
		for i: int in n:
			p.face(w); p.pose(Transform3D.IDENTITY, StringName(s[2]), float(s[3]) - (n - 1 - i) / 60.0)
			var at := Vector3(0, 0.95, 0); var far: float = float(v[2]) * float(s[7]) * (p._model.scale / 0.009122789 if p._model != null and not s[6] in ["body", "nine", "feet", "three", "chest"] else 1.0)
			if s[6] == "feet": at = Vector3(0, 0.12, 0)
			if s[6] == "chest": at = Vector3(0, p._skeleton.get_bone_global_pose(11).origin.y - 0.22, 0.0)
			if p._skeleton == null and int(v[0]) >= 0: at = last_at
			if p._skeleton != null and int(v[0]) >= 0:
				at = p._skeleton.get_bone_global_pose(int(v[0])) * (Vector3(v[1]) * p._model.scale / 0.009122789)
				last_at = at
			var y := deg_to_rad(float(s[4])); var q := deg_to_rad(float(s[5])); cam.look_at_from_position(at + Vector3(sin(y) * cos(q), sin(q), cos(y) * cos(q)) * far, at)
			if quiet and i >= n - 1 - int(opt.get("warm", "2")): RenderingServer.render_loop_enabled = true
			await process_frame
		await RenderingServer.frame_post_draw
		root.get_texture().get_image().save_png(opt["dir"] + "/" + s[0] + ".png")
		print("TIMES compose ", took, " settle ", t1 - t0 - took, " picture ", Time.get_ticks_msec() - t1)
		print(s[0], " composed ms ", took, " triangles ", p.count_triangles(), " MB textures ", snappedf(RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TEXTURE_MEM_USED) / 1048576.0, 0.1), " buffers ", snappedf(RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_BUFFER_MEM_USED) / 1048576.0, 0.1), " all ", snappedf(RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_VIDEO_MEM_USED) / 1048576.0, 0.1))
	p.release(); p.queue_free(); await process_frame
	quit()


func dressed(a: PersonAppearance, top: String) -> PersonAppearance:
	if top != "":
		a = PersonAppearance.from_data(a.data.duplicate(true)); a.put("outfit.top", {"name": top})
	return a
