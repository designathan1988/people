"""python3 check.py [clean] [names...] : runs the checks whose files changed since they last passed, the quickest first.

Every check remembers a fingerprint of the files it depends on, written only when it passes. Nothing changed: it is not run again.
"clean" is for a delivery, once: every check, and Godot imports into an empty project with no caches.
Settings: GODOT (the program), PEOPLE_WORK (where the test project and the pictures go), CHECK_DELIVERY (the order's own check), GAME (a clone of the game that takes this in, only read).
"""
import filecmp, glob, hashlib, json, os, re, shutil, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")); TOOLS = os.path.join(ROOT, "studio/tools"); WORK = os.environ.get("PEOPLE_WORK", "/home/user/cache/check"); EMPTY = os.path.join(WORK, "empty"); BOOK = os.path.join(WORK, "passed.json")
GODOT = os.environ.get("GODOT", "/home/user/dl/x/godot/Godot_v4.7.2-stable_linux.x86_64"); DELIVERY = os.environ.get("CHECK_DELIVERY", "/home/user/kit/kit-pessoas/check_delivery.py")
THEGAME = os.environ.get("GAME", "/home/user/urbs-001")  # a clone of the game that takes this in; only read
PAGE = ["studio/src/*", "studio/index.html", "studio/studio.css"]; GAME = ["people/**"]


def shell(command, seconds, **env):
    r = subprocess.run(command, shell=True, cwd=env.pop("cwd", ROOT), timeout=seconds, capture_output=True, text=True, env={**os.environ, "PEOPLE_OUT": WORK, **env}); return r.returncode, r.stdout + r.stderr


def page(tool, good, seconds=900):
    def run(clean):
        code, text = shell(f"node {TOOLS}/{tool}", seconds); return code == 0 and re.search(good, text) is not None, text
    return run


def python(command, good):
    def run(clean):
        code, text = shell(command, 600); return code == 0 and re.search(good, text) is not None, text
    return run


def copied(clean):
    """The game's folder in an otherwise empty project; without `clean` only files that differ are copied and imported again."""
    if clean:
        shutil.rmtree(EMPTY, ignore_errors=True); shutil.rmtree(os.path.expanduser("~/.local/share/godot/app_userdata/empty"), ignore_errors=True)
    os.makedirs(EMPTY, exist_ok=True)
    if not os.path.exists(EMPTY + "/project.godot"):
        open(EMPTY + "/project.godot", "w").write('config_version=5\n\n[application]\n\nconfig/name="empty"\nconfig/features=PackedStringArray("4.7", "Forward Plus")\n')
    a, b = ROOT + "/people", EMPTY + "/people"; have = {os.path.relpath(os.path.join(d, f), a) for d, _, l in os.walk(a) for f in l}; stale = os.path.exists(EMPTY + "/.stale")
    for f in have:
        if f.endswith((".import", ".uid")) and os.path.exists(f"{b}/{f}"):
            continue
        if not os.path.exists(f"{b}/{f}") or not filecmp.cmp(f"{a}/{f}", f"{b}/{f}", shallow=False):
            os.makedirs(os.path.dirname(f"{b}/{f}"), exist_ok=True); shutil.copy2(f"{a}/{f}", f"{b}/{f}"); stale = stale or f + ".import" in have
    for d, _, l in os.walk(b):
        for f in l:
            r = os.path.relpath(os.path.join(d, f), b)
            if r not in have and not r.endswith((".import", ".uid")):
                os.remove(os.path.join(d, f))
    if stale and not clean:  # else pictures and compute shaders of before would run, and nothing would say so
        open(EMPTY + "/.stale", "w").close(); code, text = shell(f"cd {EMPTY} && {GODOT} --headless --import", 600)
        if code == 0:
            os.remove(EMPTY + "/.stale")


def godot(arguments, window=True, copy=False):
    def run(clean):
        if copy:
            copied(clean)
        code, text = shell(f"{'xvfb-run -a ' if window else ''}{GODOT} --audio-driver Dummy --path . {arguments}", 1700, cwd=EMPTY); return code == 0 and not re.search(r"\b(ERROR|WARNING)\b", text), text
    return run


CHECKS = [  # name, what it depends on, how it is run
    ("delivery", GAME, python(f"python3 {DELIVERY} people", "no fault")),
    ("shaders", ["people/addons/people/shaders/*.glsl"], python("for f in people/addons/people/shaders/*.glsl; do sed 's/^#\\[compute\\]//' $f > /tmp/x.comp; glslangValidator -V --target-env vulkan1.1 -o /dev/null /tmp/x.comp || exit 1; done; echo compiled", "compiled")),
    ("numbers", [*GAME, *PAGE, "studio/generator/compose.py", "studio/tools/same_numbers.py"], python(f"python3 {TOOLS}/same_numbers.py", r"\b0 faults")),
    ("as in game", ["people/addons/**", "people/demo/**", "people/library/*.json", "studio/tools/as_in_game.py", "studio/tools/godot/wardrobe.gd"], python(f"python3 {TOOLS}/as_in_game.py", r"settings, 0 faults")),
    ("fits game", [*GAME, "studio/tools/fits_game.py"], python(f"[ -d '{THEGAME}' ] || {{ echo 'no clone of the game: 0 faults'; exit; }}; python3 {TOOLS}/fits_game.py '{THEGAME}'", r"\b0 faults")),
    ("feet", ["people/library/*motion*", "studio/generator/footing.py", "studio/tools/check_feet.py"], python(f"python3 {TOOLS}/check_feet.py", r"\b0 faults")),
    ("strands", ["people/hair/*", "studio/tools/check_strands.py"], python(f"python3 {TOOLS}/check_strands.py", r"\b0 faults|no fault")),
    ("levels", GAME, python(f"python3 {TOOLS}/check_levels.py", r"\b0 faults")),
    ("movements", [*PAGE, "people/library/*", "studio/tools/try_moves.cjs"], page("try_moves.cjs", "faults 0")),
    ("import", GAME, godot("--headless --import", False, True)),
    ("parity", [*GAME, *PAGE, "studio/generator/compose.py", "studio/tools/parity.*", "studio/tools/godot/parity.gd"], python(f"python3 {TOOLS}/parity.py", r"\b0 faults")),
    ("clothes", ["studio/src/{}.js".format(n) for n in ("cloth", "solid", "outfit", "person", "tailor")] + ["people/addons/people/*cloth*", "people/addons/people/people_solid.gd", "people/addons/people/shaders/people_cloth.glsl", "people/outfits/*.people", "people/library/*.people", "studio/tools/cloth_*"], python(f"python3 {TOOLS}/cloth_proof.py", r"\b0 faults")),
    ("page", [*PAGE, "people/library/*", "people/outfits/*.json", "people/hair/*.json", "studio/tools/try_page.cjs"], page("try_page.cjs " + WORK, r"without effect \[\][\s\S]*errors \[\]", 1200)),
    ("live hair", ["studio/src/*", "people/hair/*", "studio/tools/try_live.cjs"], page("try_live.cjs", "faults 0", 1500)),
    ("demo", [*GAME, "studio/tools/godot/demo_shot.gd"], godot(f"-s {TOOLS}/godot/demo_shot.gd")),
    ("street", [*GAME, "studio/tools/godot/street50.gd"], godot(f"-s {TOOLS}/godot/street50.gd")),
    ("measure", GAME, godot("res://people/demo/measure.tscn -- quick")),
]


def fingerprint(patterns):
    h = hashlib.sha256()
    for f in sorted({f for p in patterns for f in glob.glob(os.path.join(ROOT, p), recursive=True) if os.path.isfile(f) and "__pycache__" not in f}):
        h.update(os.path.relpath(f, ROOT).encode()); h.update(hashlib.sha256(open(f, "rb").read()).digest())
    return h.hexdigest()


def main():
    words = sys.argv[1:]; clean = "clean" in words; names = [w for w in words if w != "clean"]; os.makedirs(WORK, exist_ok=True); book = json.load(open(BOOK)) if os.path.exists(BOOK) else {}; failed = []; whole = time.time()
    for name, needs, run in CHECKS:
        mark = fingerprint(needs)
        if names and name not in names:
            continue
        if not clean and not names and book.get(name) == mark:
            print(f"  same   {name}"); continue
        t = time.time()
        try:
            good, text = run(clean)
        except subprocess.TimeoutExpired as e:
            good, text = False, f"no answer in {e.timeout} s"
        open(f"{WORK}/{name.replace(' ', '_')}.txt", "w").write(text); print(f"{'  passed' if good else '  FAILED'} {name} {time.time() - t:.0f} s", flush=True)
        if good:
            book[name] = mark; json.dump(book, open(BOOK, "w"))
        else:
            failed.append(name); book.pop(name, None); print("\n".join(text.strip().splitlines()[-12:]))
    print(f"{len(failed)} failed, {time.time() - whole:.0f} s; what each said is in {WORK}"); sys.exit(bool(failed))


if __name__ == "__main__":
    main()
