"""python3 check_levels.py [person ...] : are the ready bodies as new as what they show?

Every body.json keeps the mark of each file its .glb were made from (build_people.py, made_from). Fails if one of them has changed since,
if the hair from afar (library/hair_far.people) is older than a cut, if a garment lacks its lighter versions or they are too heavy, or if a level holds more triangles than it may."""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "generator")); sys.dont_write_bytecode = True
import build_hair_far  # noqa: E402
import build_levels  # noqa: E402
import build_people  # noqa: E402
import compose  # noqa: E402
import pack  # noqa: E402
import paths  # noqa: E402

MOST = dict(close=80000, near=25000, medium=6000, far=1500)


def main(who):
    bad = 0; P = paths.PEOPLE

    def fault(*say):
        nonlocal bad; bad += 1; print("FAULT", *say)
    if not os.path.exists(build_hair_far.FILE):
        fault("library/hair_far.people is missing: python3 build_hair_far.py")
    else:
        h = pack.read(build_hair_far.FILE)[0]; old = [k for k, v in h["cuts"].items() if not os.path.exists(f := os.path.join(P, "hair", k + ".people")) or build_hair_far.mark(f) != v.get("of")]
        if old:
            fault("library/hair_far.people is older than these cuts:", " ".join(old), "- python3 build_hair_far.py", " ".join(old))
        if h.get("beards_of") != [build_hair_far.mark(os.path.join(P, f)) for f in build_hair_far.MORE]:
            fault("its beards, brows and lids are older than", ", ".join(build_hair_far.MORE), "- python3 build_hair_far.py", next(iter(h["cuts"])))
    for f in sorted(glob.glob(os.path.join(P, "outfits", "*.people"))):
        h, a = pack.read(f); many = [len(a["index_%d" % l]) if "index_%d" % l in a else None for l in (1, 2, 3)]
        if any(n is None or n > 1.25 * w for n, w in zip(many, build_levels.CLOTH[h["slot"]][1:])):
            fault(os.path.basename(f), "near, medium, far:", many, "- python3 build_levels.py", os.path.basename(f)[:-7])
    for i in who:
        c = compose.cast()[i]; name = "%s_%s_%s" % (c["sex"], c["age"], c["wear"]); f = os.path.join(P, "bodies", name, "body.json")
        if not os.path.exists(f):
            fault(i, name, "was never built"); continue
        b = json.load(open(f)); then = b.get("made_from"); now = build_people.made_from(compose.Body(c["appearance"]).a)
        if not then:
            fault(i, name, "does not say what it was made from: python3 build_people.py", i)
        elif then != now:
            fault(i, name, "is older than", ", ".join(sorted(k for k in {*then, *now} if then.get(k) != now.get(k))), "- python3 build_people.py", i)
        for l, most in MOST.items():
            if b["counts"][l]["triangles"] > most:
                fault(i, name, l, b["counts"][l]["triangles"], "triangles,", most, "at most")
            if not os.path.exists(os.path.join(P, "bodies", name, l + ".glb")):
                fault(i, name, l + ".glb is missing")
    print(len(who), "people,", bad, "faults"); return bad > 0


if __name__ == "__main__":
    sys.exit(main([int(a) for a in sys.argv[1:]] or list(range(16))))
