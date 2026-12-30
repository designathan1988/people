"""same_numbers.py : numbers that stand in the page, in the game and in the generator must be the same everywhere. Looks each up in the source, a second in all; parity.py measures what comes out of them."""
import glob
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."); PLACES = ["studio/src/*.js", "people/addons/people/*.gd", "people/addons/people/shaders/*.gl*", "people/addons/people/shaders/*.gd*", "studio/generator/compose.py"]
NAMES = {"FELT": 3, "BORNE": 2, "AIR": 2, "INERTIA": 2, "FRICTION": 2, "FAST": 2, "WHIRL": 2, "BAND": 2, "KIN": 2}  # in how many files each is expected, at the least
TABLES = ["LOFT"]  # a table by name of garment

def main():
    text = {os.path.relpath(f, ROOT): open(f).read() for p in PLACES for f in sorted(glob.glob(os.path.join(ROOT, p)))}; bad = 0
    for name, least in NAMES.items():
        found = {}
        for f, s in text.items():
            for m in re.finditer(r"(?:const|,|^|\s)\s*(?:float |int )?%s(?:\s*:\s*\w+)?\s*=\s*(-?[\d.]+)" % name, s, re.M):
                found.setdefault(float(m[1]), set()).add(f)
        ok = len(found) == 1 and len(next(iter(found.values()))) >= least; bad += not ok; print("%-9s %s %s" % (name, "ok   " if ok else "FAULT", found if not ok else next(iter(found))))
    for name in TABLES:
        rows = {}
        for f, s in text.items():
            for m in re.finditer(r"\b%s\b[^={\n]*=\s*\{([^}]*)\}" % name, s):
                rows[f] = {k: float(v) for k, v in re.findall(r"[\"']?(\w+)[\"']?\s*:\s*([\d.]+)", m[1])}
        same = len(rows) >= 2 and all(r == next(iter(rows.values())) for r in rows.values()); bad += not same; print("%-9s %s %s" % (name, "ok   " if same else "FAULT", rows if not same else "%d garments in %d files" % (len(next(iter(rows.values()))), len(rows))))
    print(bad, "faults"); return bad

if __name__ == "__main__":
    sys.exit(min(main(), 100))
