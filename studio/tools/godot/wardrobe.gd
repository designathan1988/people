@warning_ignore_start("return_value_discarded")
extends SceneTree
## Looks written to be wrong, as a save or another program might: a child in every garment that is not for children, with beard and makeup; people with nothing over the trunk. Each has to come out of the library dressed as it may be.
## And 4,000 people by number: nobody bare, no child from an adult's wardrobe. Prints "wardrobe: N looks, 0 faults".


func _initialize() -> void:
	var library: PeopleLibrary = PeopleLibrary.new()
	var variety: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(PeopleLibrary.home().path_join("library/variety.json")))
	var garments: PackedStringArray = PackedStringArray()
	for f: String in DirAccess.get_files_at(PeopleLibrary.home().path_join("outfits")):
		if f.ends_with(".people"):
			garments.append(f.get_basename())
	var faults: int = 0
	var looks: int = 0
	for a: PersonAppearance in library.cast():
		for name: String in garments:
			for slot: String in ["top", "bottom", "full", "shoes", "accessory"]:
				var w: PersonAppearance = PersonAppearance.from_text(a.to_text())
				w.put("outfit." + slot, {"name": name, "color": "#808080"})
				if library.is_child(w.body):
					w.put("beard.style", "full")
					w.put("makeup.lips", 1.0)
				faults += _wrong(library, variety, library.dressed(w))
				looks += 1
		var bare: PersonAppearance = PersonAppearance.from_text(a.to_text())
		for slot: String in ["top", "bottom", "full", "shoes"]:
			bare.put("outfit." + slot, null)
		faults += _wrong(library, variety, library.dressed(bare))
		var same: PersonAppearance = library.dressed(a)
		if same.to_text() != a.to_text():
			print("FAULT the look of body ", a.body, " of the cast itself was changed")
			faults += 1
	for n: int in 4000:
		faults += _wrong(library, variety, library.dressed(library.person(n)))
		looks += 1
	print("wardrobe: ", looks, " looks, ", faults, " faults")
	library.free()
	quit(0 if faults == 0 else 1)


func _wrong(library: PeopleLibrary, variety: Dictionary, a: PersonAppearance) -> int:
	var bad: String = ""
	var worn: Array[String] = []
	for slot: String in ["top", "bottom", "full", "shoes", "accessory"]:
		worn.append(str(a.garment(slot).get("name", "")))
	if worn[2] == "" and (worn[0] == "" or worn[1] == ""):
		bad = "bare"
	if library.is_child(a.body):
		var lists: Dictionary = variety["children"]
		var may: Array = lists["g" if library.is_woman(a.body) else "b"]
		for g: String in worn:
			if g != "" and not may.has(g):
				bad = "a child in " + g
		if a.text("beard.style") != "none" or a.number("makeup.lips") > 0.0:
			bad = "a child with beard or makeup"
	if bad != "":
		print("FAULT body ", a.body, ": ", bad)
		return 1
	return 0
