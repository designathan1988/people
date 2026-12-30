"""as_in_game.py : the add-on in a project set up as the game that takes it in (urbs-001, project/project.godot of 30 December 2026). There every warning of GDScript stops the script, D3D12 and Forward+ draw, and nothing is imported by many threads.
1. Every script compiles under those settings, each finding told once. 2. godot/wardrobe.gd: whatever a look says, nobody is bare and no child wears an adult's clothes. Needs no pictures imported: half a minute at most."""
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "../..")); WORK = os.environ.get("PEOPLE_WORK", "/home/user/cache/check"); GODOT = os.environ.get("GODOT", "/home/user/dl/x/godot/Godot_v4.7.2-stable_linux.x86_64"); P = os.path.join(WORK, "as_in_game")
WARNINGS = """untyped_declaration unsafe_property_access unsafe_method_access unsafe_cast unsafe_call_argument unassigned_variable unused_variable unused_local_constant unused_private_class_variable unused_parameter unused_signal shadowed_variable
shadowed_variable_base_class shadowed_global_identifier unreachable_code unreachable_pattern standalone_expression incompatible_ternary static_called_on_instance redundant_await assert_always_true assert_always_false integer_division narrowing_conversion
int_as_enum_without_cast int_as_enum_without_match enum_variable_without_default confusable_identifier confusable_local_declaration return_value_discarded""".split()
SETTINGS = """config_version=5

[application]

config/name="as in the game"
config/features=PackedStringArray("4.7", "Forward Plus")

[editor]

import/use_multiple_threads=false

[rendering]

rendering_device/driver.windows="d3d12"
textures/default_filters/anisotropic_filtering_level=4
textures/light_projectors/filter=1
limits/global_shader_variables/buffer_size=262144
limits/cluster_builder/max_clustered_elements=1024

[debug]

""" + "\n".join("gdscript/warnings/%s=2" % w for w in WARNINGS) + "\n"


def godot(*a, seconds=90):
    r = subprocess.run([GODOT, "--headless", "--path", P, *a], capture_output=True, text=True, timeout=seconds); return r.returncode, re.sub(r"\x1b\[[0-9;]*m", "", r.stdout + r.stderr)


def main():
    shutil.rmtree(P, ignore_errors=True); os.makedirs(P + "/people"); open(P + "/project.godot", "w").write(SETTINGS)
    for d in ("addons", "demo"):
        os.symlink(os.path.join(ROOT, "people", d), f"{P}/people/{d}")
    shutil.copy(HERE + "/godot/wardrobe.gd", P); godot("--import")  # makes the list of classes; there is no picture yet
    scripts = ["res://wardrobe.gd"] + ["res://" + os.path.relpath(os.path.join(d, f), P) for top in ("addons", "demo") for d, _, l in os.walk(f"{P}/people/{top}") for f in l if f.endswith(".gd")]; found = set()
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for s, (code, text) in zip(scripts, pool.map(lambda s: godot("--check-only", "--script", s), scripts)):
            found |= {(m[2], m[1]) for m in re.finditer(r"SCRIPT ERROR: (.*?)\n\s*at: \S+ \((res://[^)]*)\)", text)}
            if code and not found:
                found.add((s, text.strip()[-300:]))
    for at, what in sorted(found):
        print("FAULT", at, what)
    for d in sorted(os.listdir(ROOT + "/people")):
        if not os.path.exists(f"{P}/people/{d}"):
            os.symlink(os.path.join(ROOT, "people", d), f"{P}/people/{d}")
    code, text = godot("--script", "res://wardrobe.gd"); print("\n".join(l for l in text.splitlines() if l.startswith(("FAULT", "wardrobe", "ERROR", "WARNING", "SCRIPT")))[:3000]); n = len(found) + (code != 0 or ", 0 faults" not in text)
    print("%d scripts under the game's settings, %d faults" % (len(scripts), n)); return bool(n)


if __name__ == "__main__":
    sys.exit(main())
