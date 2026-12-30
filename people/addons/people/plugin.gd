@tool
@warning_ignore_start("return_value_discarded")
extends EditorPlugin
## Only needed to export: it adds the .people and .json files the library reads. The addon itself works without it.

var _exporter: Exporter = Exporter.new()


func _enter_tree() -> void:
	add_export_plugin(_exporter)


func _exit_tree() -> void:
	remove_export_plugin(_exporter)


class Exporter:
	extends EditorExportPlugin

	func _get_name() -> String:
		return "People"

	func _export_begin(_features: PackedStringArray, _is_debug: bool, _path: String, _flags: int) -> void:
		_add(PeopleLibrary.home())

	func _add(folder: String) -> void:
		for sub: String in DirAccess.get_directories_at(folder):
			if not sub.begins_with(".") and sub != "addons" and sub != "demo":
				_add(folder.path_join(sub))
		for file: String in DirAccess.get_files_at(folder):
			if file.ends_with(".people") or file.ends_with(".json"):
				var path: String = folder.path_join(file)
				add_file(path, FileAccess.get_file_as_bytes(path), false)
