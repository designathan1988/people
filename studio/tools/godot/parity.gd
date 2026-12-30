@warning_ignore_start("unsafe_method_access", "unsafe_call_argument", "unsafe_cast", "integer_division")
extends SceneTree
## What the game works out for people, as numbers, for studio/tools/parity.py: points at rest by surface, and all bones in every movement. Nothing is drawn: run it --headless.
## -- out=FILE who=0,1,2 times=0,0.37,0.71

func _initialize() -> void:
	main()


func main() -> void:
	var opt: Dictionary[String, String] = {}
	for a: String in OS.get_cmdline_user_args():
		opt[a.get_slice("=", 0)] = a.get_slice("=", 1)
	var lib: PeopleLibrary = PeopleLibrary.new()
	root.add_child(lib)
	await process_frame
	var cast: Array[PersonAppearance] = lib.cast()
	var bin: FileAccess = FileAccess.open(opt["out"] + ".bin", FileAccess.WRITE)
	var book: Array[Dictionary] = []
	for w: String in opt.get("who", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15").split(","):
		var a: PersonAppearance = cast[int(w)]
		var view: PersonView = PersonView.new()
		root.add_child(view)
		view.setup(lib, a)
		view.set_level(0)
		while not view.is_composed():
			await process_frame
		var parts: Array[Dictionary] = []
		for piece: Dictionary in view._model.face_pieces[0] + view._model.body_pieces[0]:
			var at: PackedVector3Array = piece["arrays"][Mesh.ARRAY_VERTEX]
			parts.append({"name": piece["name"], "at": bin.get_position(), "count": at.size()})
			bin.store_buffer(at.to_byte_array())
		var poses: Array[Dictionary] = []
		for clip: String in lib.clip_names():
			for share: String in opt.get("times", "0,0.37,0.71").split(","):
				var seconds: float = float(share) * lib.clip_seconds(a.body, clip)
				view.pose(Transform3D.IDENTITY, clip, seconds)
				var out: PackedFloat32Array = PackedFloat32Array()
				for b: int in PeopleMotion.BONES:
					var t: Transform3D = view.transform * view._skeleton.get_bone_global_pose(b)
					out.append_array([t.basis.x.x, t.basis.x.y, t.basis.x.z, t.basis.y.x, t.basis.y.y, t.basis.y.z, t.basis.z.x, t.basis.z.y, t.basis.z.z, t.origin.x, t.origin.y, t.origin.z])
				poses.append({"clip": clip, "seconds": seconds, "at": bin.get_position()})
				bin.store_buffer(out.to_byte_array())
		book.append({"who": int(w), "stature": a.stature, "parts": parts, "poses": poses})
		view.release()
		view.queue_free()
	bin.close()
	FileAccess.open(opt["out"] + ".json", FileAccess.WRITE).store_string(JSON.stringify(book))
	quit()
