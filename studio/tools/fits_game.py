"""fits_game.py <clone of the game> : does this delivery still fit the game that takes it in (urbs-001)? The game's core reads the .people files as they are and keeps its data by the names in them, so what it already has under
references/people is the contract: no file, array, kind, order of names or shared list of points may go; new ones may come. Also: what the game plays (project/data/render/people_draw.json) is here, a garment has one topology for all its
cuts and levels, every index is in range, and nobody can dress a child from an adult's wardrobe. The clone is only read, by git; it needs no files checked out."""
import glob
import json
import os
import struct
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "../.."); sys.path.insert(0, os.path.join(HERE, "../generator"))
import pack  # noqa: E402

GAME = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GAME", ""); AT = "references/people/"; faults = []; notes = []
git = lambda *a: subprocess.run(["git", "-C", GAME, *a], capture_output=True, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
fault = lambda *a: faults.append(" ".join(map(str, a)))


INSTEAD = {"people/addons/people/" + a: "people/addons/people/" + b for a, b in (("people_drape.gd", "people_cloth.gd"), ("people_drape.gd.uid", "people_cloth.gd.uid"), ("shaders/people_drape.glsl", "shaders/people_cloth.glsl"), ("shaders/people_drape.glsl.import", "shaders/people_cloth.glsl.import"))}  # written anew under another name; told in HOW_TO_ADD.md

def head(blob):
    n = struct.unpack_from("<I", blob)[0]; return json.loads(blob[8:8 + n])


def theirs():
    """The heads of the game's own copies: only the first part of each file is asked of git."""
    out = {}
    for l in git("ls-tree", "-r", "HEAD", "--", AT + "people").stdout.decode().splitlines():
        meta, path = l.split("\t"); out[path[len(AT):]] = meta.split()[2]
    return out


def names(h):
    """Every list of words in a head: orders the game's data hold on to."""
    return {k: v for k, v in h.items() if isinstance(v, list) and v and all(isinstance(x, str) for x in v)}


def main():
    was = theirs(); assert was, "no package in the clone given"
    gone = [p for p in was if not os.path.exists(os.path.join(ROOT, INSTEAD.get(p, p)))]; [fault("missing here, the game's copy has it:", p) for p in gone]
    new = [os.path.relpath(f, ROOT) for f in glob.glob(os.path.join(ROOT, "people/**/*"), recursive=True) if os.path.isfile(f)]; notes.append("%d files in the game's copy, %d here, %d new" % (len(was), len(new), len(set(new) - set(was))))
    checked = 0
    for p, blob in sorted(was.items()):
        if not p.endswith(".people") or p in gone:
            continue
        r = subprocess.Popen(["git", "-C", GAME, "cat-file", "blob", blob], stdout=subprocess.PIPE); b = r.stdout.read(8); n = struct.unpack("<I", b[:4])[0]; b += r.stdout.read(n); r.kill(); old = head(b); now, a = pack.read(os.path.join(ROOT, p)); checked += 1
        oa, na = old["arrays"], now["arrays"]; oa, na = [({x["name"]: x for x in y} if isinstance(y, list) else y) for y in (oa, na)]
        for k, x in oa.items():
            if k not in na:
                fault(p, "has lost the array", k); continue
            y = na[k]; sx, sy = list(x["shape"]), list(y["shape"])
            if x["kind"] != y["kind"]:
                fault(p, k, "was", x["kind"], "is", y["kind"])
            if len(sx) != len(sy) or sx[1:] != sy[1:] and not k.startswith("moves") or (k == "moves" and sx[1:] != sy[1:]):
                fault(p, k, "was shaped", sx, "is", sy)
        for k in old:
            if k not in now:
                fault(p, "its head has lost", k)
        for k, v in names(old).items():
            w = now.get(k)
            if isinstance(w, list) and w[:len(v)] != v and k != "beards_of":  # these are marks of what it was made from, not names
                fault(p, "the order of", k, "has changed")
        if "/shapes/" in p and oa["points"]["shape"] != na["points"]["shape"]:
            fault(p, "another number of points")
        if p.endswith("core.people"):
            for k in ("point", "index", "bones", "own"):
                if oa[k]["shape"] != na[k]["shape"]:
                    fault("core.people", k, "another length: every garment and shape is tied to it")
    notes.append("%d .people files: arrays, kinds, shapes and orders of names held against the game's" % checked)
    core, c = pack.read(os.path.join(ROOT, "people/library/core.people")); points = len(c["bones"])
    if len(core["bone_names"]) != 53:
        fault("bones:", len(core["bone_names"]))
    for f in sorted(glob.glob(os.path.join(ROOT, "people/outfits/*.people"))):
        h, a = pack.read(f); n = len(a["uv"]); g = os.path.basename(f)[:-7]
        for k, v in a.items():
            if k.startswith("index") and v.size and int(v.max()) >= n:
                fault(g, k, "points outside its list")
            if k.startswith("fit_") and len(v) != n:
                fault(g, k, "has", len(v), "points and not", n)
            if k in ("tie", "tied", "skin", "anchor") and v.dtype.kind in "ui" and v.size and int(v.max()) >= points:
                fault(g, k, "is tied to a point the body does not have")
        for l in (1, 2, 3):
            if "index_%d" % l not in a:
                fault(g, "lacks level", l)
    clips = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "people/library/motion_*.people"))) + [os.path.join(ROOT, "people/library/crowd_motion.people")]:
        h, _ = pack.read(f); q = h.get("clips") or h.get("clip_names") or {}; clips[os.path.basename(f)] = set(q if isinstance(q, dict) else [x["name"] if isinstance(x, dict) else x for x in q])
    d = json.loads(git("show", "HEAD:project/data/render/people_draw.json").stdout); asked = set()

    def words(x, key=""):
        if isinstance(x, dict):
            [words(v, k) for k, v in x.items()]
        elif isinstance(x, list):
            [words(v, key) for v in x]
        elif isinstance(x, str) and x and key in ("clip", "stopped", "shuffle", "slow", "fast", "run", "rest", "elder_walk", "step_round_left", "step_round_right", "set_off_clip", "halt_clip", "down", "stay", "up"):
            asked.add(x)
    words(d); full = set.union(*clips.values())
    for f, have in clips.items():
        lost = asked - have
        if lost:
            fault(f, "lacks what the game plays:", sorted(lost))
    notes.append("%d movements asked by the game, all of %s looked through; %d movements here" % (len(asked), ", ".join(clips), len(full)))
    cast = json.load(open(os.path.join(ROOT, "people/library/cast.json")))["cast"]; want = [(x["sex"], x["age"], x["wear"]) for x in d["cast"]]
    if [(x["sex"], x["age"], x["wear"]) for x in cast] != want:
        fault("the cast is in another order than the game's")
    print("\n".join(notes)); print("\n".join("FAULT " + x for x in faults)); print("%d faults" % len(faults)); return bool(faults)


if __name__ == "__main__":
    sys.exit(main())
