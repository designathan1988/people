"""parity.py [who ...] : do page, game and generator work out the same people? Numbers, no pictures.

The same sums stand in studio/src/*.js, people/addons/people/*.gd and studio/generator/compose.py. This runs all three on the sixteen people and compares every point of body and clothes
at rest, and every bone in all 61 movements at three moments. Limits: a tenth of a millimetre for bones, two tenths for points. Settings: GODOT, PEOPLE_WORK (its project must be imported once: check.py import)."""
import json
import os
import subprocess
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, os.path.join(ROOT, "studio", "generator")); sys.path.insert(0, HERE)
import check  # noqa: E402
import compose  # noqa: E402
import pack  # noqa: E402

BONE, POINT = .0001, .0002


def load(f):
    raw = open(f + ".bin", "rb").read(); return json.load(open(f + ".json")), lambda at, n: np.frombuffer(raw, "f4", n * 3, at).reshape(-1, 3)


def main(who, part=None):
    t0 = time.time(); os.makedirs(check.WORK, exist_ok=True); bad = 0
    if part is None:  # three at once: each engine keeps one processor busy
        check.copied(False); runs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "part=%d" % i, *map(str, w)]) for i, w in enumerate(np.array_split(who, min(3, len(who))))]
        bad = sum(r.wait() for r in runs); print("%d faults, %.0f s" % (bad, time.time() - t0)); return bad
    out = os.path.join(check.WORK, "parity%d" % part)
    r = subprocess.run([check.GODOT, "--headless", "--path", ".", "-s", os.path.join(HERE, "godot", "parity.gd"), "--", "out=" + out + "_game", "who=" + ",".join(map(str, who))], cwd=check.EMPTY, capture_output=True, text=True)
    if r.returncode or "ERROR" in r.stdout + r.stderr:
        print((r.stdout + r.stderr)[-2000:]); return 1
    game, g = load(out + "_game"); json.dump([dict(who=b["who"], poses=[[p["clip"], p["seconds"]] for p in b["poses"]]) for b in game], open(out + "_poses.json", "w"))
    subprocess.run(["node", os.path.join(HERE, "parity.mjs"), out + "_page", out + "_poses.json"], check=True); page, w = load(out + "_page"); bones = pack.read(os.path.join(ROOT, "people/library/core.people"))[0]["bone_names"]
    for a, b in zip(game, page):
        s = a["stature"]; off = np.zeros((len(a["poses"]), 53))
        for i, (p, q) in enumerate(zip(a["poses"], b["poses"])):
            x, y = g(p["at"], 212).reshape(53, 12) / np.r_[np.ones(9) * s, np.ones(3) * s], w(q, 212).reshape(53, 12); off[i] = np.maximum(np.linalg.norm(x[:, 9:] - y[:, 9:], axis=1), np.abs(x[:, :9] - y[:, :9]).max(1) * .1)
        i, k = np.unravel_index(off.argmax(), off.shape); say = ["bones %.3f mm" % (off.max() * 1000)]
        if off.max() > BONE:
            bad += 1; say[0] += " at %s, %s %.2f s (%d of %d poses)" % (bones[k], a["poses"][i]["clip"], a["poses"][i]["seconds"], (off.max(1) > BONE).sum(), len(off))
        body = compose.Body(compose.cast()[a["who"]]["appearance"])
        mine = {n["name"]: w(n["at"], n["count"]) for n in b["parts"]}; tree = {n: cKDTree(v) for n, v in mine.items()}; far = {}
        for n in a["parts"]:
            x = g(n["at"], n["count"]); d = min((t.query(x)[0] for t in tree.values()), key=lambda d: np.percentile(d, 90)); far[n["name"]] = (d.max(), np.percentile(d, 99))
        gen = np.linalg.norm(np.asarray(body.p)[:len(mine["body"])] - mine["body"], axis=1).max(); say.append("generator against page %.3f mm" % (gen * 1000)); bad += gen > POINT
        for n, (m, h) in far.items():
            if m > POINT:
                bad += 1; say.append("%s %.2f mm (99 of 100: %.2f)" % (n, m * 1000, h * 1000))
        print("%2d  %s" % (a["who"], "; ".join(say)), flush=True)
    return bad


if __name__ == "__main__":
    part = [int(a[5:]) for a in sys.argv[1:] if a.startswith("part=")]; who = [int(x) for x in sys.argv[1:] if x.isdigit()] or list(range(16)); sys.exit(min(int(main(who, *part)), 100))
