@warning_ignore_start("unsafe_call_argument", "unsafe_cast", "integer_division", "unsafe_method_access", "unsafe_property_access", "narrowing_conversion", "return_value_discarded")
extends SceneTree
# cloth_frames.gd -- dir=out who=8,4 clips=run@.3,sitIdle@1 : where the clothes lie in Godot, read back from the graphics card, in the form of studio/tools/cloth_frames.cjs, so that the same judge (cloth_faults.py) sees both
func _initialize() -> void:
	main()


func main() -> void:
	var opt: Dictionary[String, String] = {}
	for a: String in OS.get_cmdline_user_args():
		opt[a.get_slice("=", 0)] = a.substr(a.find("=") + 1)
	DirAccess.make_dir_recursive_absolute(opt["dir"])
	RenderingServer.render_loop_enabled = false
	var lib := PeopleLibrary.new(); root.add_child(lib); lib.simulate_hair = false
	for who: String in opt["who"].split(","):
		var p := PersonView.new(); root.add_child(p); p.setup(lib, lib.cast()[int(who)]); p.set_level(int(opt.get("level", "0")))
		while not p.is_composed(): await process_frame
		for c: String in opt["clips"].split(","):
			var clip := StringName(c.get_slice("@", 0)); var t := float(c.get_slice("@", 1)); var calm := int(opt.get("calm", "20"))
			if p._solid != null: p._solid.restart()
			for i: int in calm + 1:
				p.pose(Transform3D.IDENTITY, clip, t - (calm - i) / 60.0); await process_frame
			var got: Array = []; RenderingServer.call_on_render_thread(_read.bind(p._solid, got)); RenderingServer.force_sync()
			_write(p, opt["dir"].path_join("%s__%s" % [who, clip]), clip, t, got); print(who, " ", clip)
		p.release(); p.queue_free(); await process_frame
	quit()


func _read(s: PeopleSolid, into: Array) -> void:
	var rd := RenderingServer.get_rendering_device()
	for c: PeopleCloth in s.cloths: into.append(rd.buffer_get_data(c._own[1]).to_float32_array())
	into.append(rd.buffer_get_data(s._own[4]).to_float32_array())


func _write(p: PersonView, name_: String, clip: String, t: float, got: Array) -> void:
	var store: PeopleStore = p._library._store; var m: PersonModel = p._model; var n: int = store.body_points; var out := PackedByteArray(); var tri := PackedInt32Array()
	for v: int in store.solid_faces: tri.append(store.solid[v])
	var drawn := PackedInt32Array(); drawn.resize(tri.size() / 3); drawn.fill(1); var bare := PackedFloat32Array(); bare.resize(n * 3)
	for i: int in store.solid.size():
		for e: int in 3: bare[store.solid[i] * 3 + e] = m.solid.decode_float(i * PeopleSolid.SKIN + e * 4)
	out.append_array(tri.to_byte_array()); out.append_array(drawn.to_byte_array()); out.append_array(bare.to_byte_array()); var head := {"who": p.appearance.body, "clip": clip, "points": n, "skin": tri.size(), "drawn": drawn.size(), "bare": n * 3, "garments": [], "frames": [t]}
	var moved: Array[PackedByteArray] = []; var k := 0
	for c: PeopleCloth in p._solid.cloths:
		var index := PackedInt32Array(); var rest := PackedFloat32Array(); var limb := PackedFloat32Array(); var kept := PackedFloat32Array()
		for i: int in c.data.count:
			for f: int in 8:
				var q: int = c.data.faces[i * 8 + f]
				if q != -1 and (q & 0xffff) > i and (q >> 16 & 0xffff) > i: index.append_array([i, q & 0xffff, q >> 16 & 0xffff])
			for e: int in 3: rest.append(c.data.points.decode_float(i * PeopleCloth.POINT + e * 4)); kept.append(got[k][i * 4 + e])
			limb.append(c.data.points.decode_float(i * PeopleCloth.POINT + 28) - 1.0)
		head["garments"].append({"name": str(m.cloths[0].find_key(c.data)), "slot": "top" if c.data.over else "bottom", "points": c.data.count, "index": index.size(), "rest": rest.size(), "limb": limb.size()})
		out.append_array(index.to_byte_array()); out.append_array(rest.to_byte_array()); out.append_array(limb.to_byte_array()); moved.append(kept.to_byte_array()); k += 1
		var last := (got[k - 1] as PackedFloat32Array).slice(c.data.count * 7 * 4, c.data.count * 7 * 4 + 16); print("   ", head["garments"][-1]["name"], " kept ", last)
	var skin := PackedFloat32Array(); skin.resize(n * 3)
	for i: int in store.solid.size():
		for e: int in 3: skin[store.solid[i] * 3 + e] = got[-1][i * 4 + e]
	out.append_array(skin.to_byte_array())
	for b: PackedByteArray in moved: out.append_array(b)
	FileAccess.open(name_ + ".json", FileAccess.WRITE).store_string(JSON.stringify(head)); FileAccess.open(name_ + ".bin", FileAccess.WRITE).store_buffer(out)
