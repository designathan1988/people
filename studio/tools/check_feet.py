"""check_feet.py [movement ...] : how far a foot that stands slides over the ground, in millimetres, for each movement on women, men, girls and boys, played as the game plays it: walking at the clip's own speed, standing still otherwise.
Of every stretch in which a point of the sole carries: how far it goes from the middle of it. The longest of a movement is told. More than 20 mm: a fault, but for those in which the body turns or sets off and halts."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../generator"))
import footing  # noqa: E402
import pack  # noqa: E402
import paths  # noqa: E402
import retarget as r  # noqa: E402

WHO = dict(f=(0, "woman"), m=(8, "man"), g=(6, "girl"), b=(14, "boy")); RATE = 60; LIB = os.path.join(paths.PEOPLE, "library"); TURNS = {"start", "stop", "turnLeft", "turnRight", "turnLeft180", "turnRight180", "dance"}; SEATS = ("car", "cab", "chair", "moto", "bike", "sit")


def played(h, m, c, ref):
    J = r.joints(ref); s = slice(c["start"], c["start"] + c["frames"]); t = m["time"][s]; q = m["rotation"][s] / 32767.0; q = q / np.linalg.norm(q, axis=-1, keepdims=True); p = m["pelvis"][s].astype(float); n = int(c["seconds"] * RATE) + 1; x = np.linspace(0, c["seconds"], n); i = np.clip(np.searchsorted(t, x, "right") - 1, 0, max(len(t) - 2, 0)); j = np.minimum(i + 1, len(t) - 1); f = np.clip((x - t[i]) / np.maximum(t[j] - t[i], 1e-6), 0, 1)[:, None]
    a, d = q[i], q[j]; d = np.where((a * d).sum(-1, keepdims=True) < 0, -d, d); q = a * (1 - f[..., None]) + d * f[..., None]; q /= np.linalg.norm(q, axis=-1, keepdims=True); hip = p[i] * (1 - f) + p[j] * f - h["pelvis_rest"] + J[r.I["pelvis"]]; R = r.globals_(q); return R, r.places(R, J, hip)


def main(only):
    book = pack.read(os.path.join(LIB, "crowd_motion.people"))[0]; worst = {}
    for g, (ref, who) in WHO.items():
        h, m = pack.read(os.path.join(LIB, "motion_%s.people" % who)); speed = {c["name"]: c for c in book["clips" if g == "m" else "clips_" + g]}
        for c in h["clips"]:
            name = c["name"]
            if only and name not in only or name.startswith(("car", "cab", "chair", "moto", "bike")):
                continue
            R, P = played(h, m, c, ref); U = footing.under(R[:, footing.FEET], R[:, footing.TOES], P[:, footing.FEET], ref); most = footing.slides(U, (speed[name]["side"], speed[name]["speed"]), RATE) * 1000
            worst.setdefault(name, {})[g] = most
    bad = 0
    for name, w in sorted(worst.items(), key=lambda x: -max(x[1].values())):
        far = max(w.values()) > 20 and name not in TURNS and not name.startswith(SEATS); bad += far
        if far or only or max(w.values()) > 12:
            print("%-14s %s%s" % (name, "  ".join("%s %3.0f" % x for x in w.items()), "   FAULT" if far else ""))
    print("%d movements, %d faults" % (len(worst), bad)); return bool(bad)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
