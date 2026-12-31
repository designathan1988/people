"""Everything that is made from something else, and what it is made from. Run in studio/:  doit -n 4        (only what has changed, by content)
  doit list                what there is          doit levels:tee people:8     only these
  doit info people:8       why it would run again doit -n 3 test               the checks that no longer hold
Needs `pip install doit` (https://pydoit.org, MIT). The state is kept outside of the project (PEOPLE_WORK).

Bodies, faces, movements, haircuts and garments themselves are made by hand-started scripts (docs/HOW_TO_ADD.md): they need the downloads. What follows from them is here."""
import glob
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); P = os.path.join(ROOT, "people"); GEN = os.path.join(HERE, "generator"); TOOLS = os.path.join(HERE, "tools"); sys.path[:0] = [GEN, TOOLS]
import check  # noqa: E402
import pack  # noqa: E402
from doit.tools import config_changed  # noqa: E402

os.makedirs(check.WORK, exist_ok=True)
DOIT_CONFIG = dict(default_tasks=["solid", "trims", "outside", "covers", "veil", "levels", "tie", "faces", "body_levels", "crowd", "hair_far", "people", "book", "imports", "delivery"], dep_file=os.path.join(check.WORK, "doit.db"), verbosity=1, continue_=True)
os.environ.update(OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
names = lambda folder: sorted(os.path.basename(f)[:-7] for f in glob.glob(os.path.join(P, folder, "*.people")))
code = lambda *n: [os.path.join(GEN, f + ".py") for f in n]
data = lambda *n: [os.path.join(P, f) for f in n]
SHOES = {"boot", "flats", "hightop", "loafer", "oxford", "runner", "sneaker"}; FIT = dict(f=0, m=8, g=6, b=14)
run = lambda script, *a: f"cd '{GEN}' && {sys.executable} {script}.py {' '.join(map(str, a))}"


def arrays(path, leave=()):
    """The mark of a pack without the arrays named: what a step writes into its own source does not count as a change of it."""
    h, a = pack.read(path); s = hashlib.sha1()
    for k in sorted(a):
        if not k.startswith(tuple(leave) or ("\0",)):
            s.update(k.encode()); s.update(memoryview(a[k]).tobytes())
    s.update(json.dumps({k: v for k, v in h.items() if k not in ("arrays", "tied", "outside", "pressed")}, sort_keys=True).encode()); return s.hexdigest()


LEVELS = ("index_1", "index_2", "index_3", "hides", "veil", "layer", "stands")


def task_solid():
    """the body as clothes feel it"""
    return dict(actions=[run("solid")], file_dep=code("solid"), uptodate=[config_changed(arrays(*data("library/core.people"), ("solid", "groove")))])


def task_trims():
    """buttons, washed denim, and the zones carried on round each piece, in the garments' pictures"""
    for n in names("outfits"):
        if n not in SHOES:
            yield dict(name=n, actions=[run("trims", n)] + ([run("zones", n)] if n in ("blazer", "blazer_fitted", "coat") else []) + ([run("margins", n)] if WORN[n] != "accessory" else []), file_dep=data(f"outfits/{n}_fold.png", f"outfits/{n}_info.png") + code("trims", "zones", "margins"), uptodate=[config_changed(arrays(*data(f"outfits/{n}.people"), LEVELS))])


WORN = {n: pack.read(os.path.join(P, "outfits", n + ".people"))[0]["slot"] for n in names("outfits")}; TOPS = [n for n in WORN if WORN[n] in ("top", "full")]; ALL = data(*("library/shapes/shape_%02d.people" % i for i in range(16)))


def task_outside():
    """no point of a garment lies in the body of anyone who may wear it: cloth starts outside of the skin"""
    for n in WORN:
        if WORN[n] in ("top", "bottom", "full"):
            yield dict(name=n, actions=[run("outside", n)], file_dep=ALL + code("outside"), uptodate=[config_changed(arrays(*data(f"outfits/{n}.people"), LEVELS))], task_dep=["trims:" + n])


def task_covers():
    """what each top and dress hides of the skin: by looking from the skin outwards, so it follows every change of their cloth"""
    for n in TOPS:
        yield dict(name=n, actions=[run("covers", n)], file_dep=data(*("library/shapes/shape_%02d.people" % i for i in (0, 1, 2, 3, 5, 6, 8, 9, 10, 11, 13, 14))) + code("covers"), uptodate=[config_changed(arrays(*data(f"outfits/{n}.people"), LEVELS))], task_dep=["outside:" + n])


def task_veil():
    """how far the skin steps back behind each garment in the order of drawing"""
    for n in WORN:
        if WORN[n] != "accessory":
            before = f"covers:{n}" if n in TOPS else f"outside:{n}" if n not in SHOES else None
            yield dict(name=n, actions=[run("veil", n)], file_dep=ALL + code("veil"), uptodate=[config_changed(arrays(*data(f"outfits/{n}.people"), LEVELS))], task_dep=[before] if before else [])  # one after the other: they write into the same file


def task_levels():
    """the lighter versions of each garment (near, medium, far)"""
    for n in names("outfits"):
        f, = data(f"outfits/{n}.people"); fit = next(k for k in "fmgb" if "fit_" + k in pack.read(f)[1]); own = arrays(f, LEVELS) if n != "blazer" else hashlib.sha1(pack.read(f)[1]["index"].tobytes() + pack.read(f)[1]["fit_m"][:int(pack.read(f)[1]["index"].max()) + 1].tobytes()).hexdigest()
        yield dict(name=n, actions=[run("build_levels", n)] + ([run("tie")] if n == "blazer" else []), file_dep=data("library/shapes/shape_%02d.people" % FIT[fit]) + code("build_levels", "coarse", "tidy", "within", "tie", "fastened"), uptodate=[config_changed(own)], task_dep=(["trims:" + n] if n not in SHOES else []) + (["veil:" + n] if WORN[n] != "accessory" else []))


def task_tie():
    """(with levels:blazer)"""
    return dict(actions=None, task_dep=["levels:blazer"])


def task_faces():
    """the sixteen faces and their sliders"""
    return dict(actions=[run("build_faces")], file_dep=data("library/core.people") + [os.path.join(GEN, "people.json")] + code("build_faces", "sculpt", "lips", "ict"), targets=data("faces/faces.people"))


def task_body_levels():
    """the lighter versions of body and head, and the acted faces as moves"""
    return dict(actions=[run("build_levels", "body")], file_dep=data("library/core.people", "library/acting.people", "library/shapes/shape_00.people") + code("build_levels", "coarse"), targets=data("library/levels.people"))


def task_crowd():
    """what the game reads for everybody: movements from afar, strands, small pictures"""
    hair = data(*(f"hair/{n}.people" for n in names("hair"))); cuts = config_changed({n: arrays(f, ("strands_game",)) for n, f in zip(names("hair"), hair)})
    yield dict(name="motion", actions=[run("build_crowd", "motion")], file_dep=data("library/core.people", *("library/motion_%s.people" % w for w in ("man", "woman", "boy", "girl"))) + code("build_crowd", "footing", "retarget"), targets=data("library/crowd_motion.people"))
    yield dict(name="strands", actions=[run("build_crowd", "strands", "same_strands")], file_dep=code("build_crowd"), uptodate=[cuts], targets=data("library/strands.people"))
    yield dict(name="paint", actions=[run("build_crowd", "paint")], file_dep=data("skins/face_marks.png", "skins/body_marks.png", *(f"outfits/{n}_info.png" for n in names("outfits"))) + code("build_crowd"), targets=data("library/paint.people"), task_dep=["trims"])


def task_hair_far():
    """the hair as it looks from beyond nine metres, out of the real strands"""
    return dict(actions=[run("build_hair_far")], file_dep=data(*(f"hair/{n}.people" for n in names("hair")), "library/core.people", "faces/faces.people") + code("build_hair_far"), targets=data("library/hair_far.people"), task_dep=["crowd:strands", "faces"])


def task_people():
    """the ready bodies of the cast: four .glb and a picture each"""
    cast = json.load(open(os.path.join(P, "library", "cast.json")))["cast"]
    for i, c in enumerate(cast):
        a = c["appearance"]; name = "%s_%s_%s" % (c["sex"], c["age"], c["wear"]); worn = [g["name"] for g in a["outfit"].values() if g and g.get("name")]; hair = a["hair"]["style"]; pictures = [f for n in worn for f in (f"outfits/{n}_info.png", f"outfits/{n}_fold.png")]
        yield dict(name=str(i), actions=[run("build_people", i)], file_dep=data("library/core.people", "library/levels.people", "library/hair_far.people", "library/shapes/shape_%02d.people" % a["body"], "faces/faces.people", "faces/%s_skin.jpg" % a["face"]["base"], "skins/face_marks.png", "skins/body_marks.png", *(f"outfits/{n}.people" for n in worn), *pictures, *([f"hair/{hair}.people"] if os.path.exists(os.path.join(P, "hair", hair + ".people")) else [])) + code("build_people", "compose", "raster"), uptodate=[config_changed(json.dumps(a, sort_keys=True))], targets=data(f"bodies/{name}/body.json"), task_dep=["hair_far", "body_levels", *("levels:" + n for n in worn)])


def task_book():
    """people.json and outfits.json"""
    return dict(actions=[run("build_book")], file_dep=code("build_book") + data("hair/hair.json", "hair/beard.json", *(f"outfits/{n}.people" for n in names("outfits")), *(os.path.relpath(f, P) for f in sorted(glob.glob(os.path.join(P, "bodies", "*", "body.json"))))), targets=data("people.json"), task_dep=["people"])


def task_imports():
    """how the engine imports each picture and body"""
    found = sorted(os.path.relpath(f, P) for f in glob.glob(os.path.join(P, "**", "*"), recursive=True) if f.endswith((".png", ".jpg", ".glb")))
    return dict(actions=[run("build_imports")], file_dep=code("build_imports"), uptodate=[config_changed(json.dumps(found))], task_dep=["people"])


def task_delivery():
    """the order's own check, and whether anything seen from afar is out of date"""
    return dict(actions=[f"{sys.executable} '{check.DELIVERY}' '{P}'", f"{sys.executable} '{TOOLS}/check_levels.py'", f"{sys.executable} '{TOOLS}/check_strands.py'"], task_dep=["book", "imports", "crowd"], verbosity=2)


def task_test():
    """every check whose files have changed since it last passed (tools/check.py)"""
    return dict(actions=[f"{sys.executable} '{TOOLS}/check.py'"], task_dep=["delivery"], verbosity=2)
