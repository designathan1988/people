"""clear.py [garment ...] : room round wrists and upper arms. A cuff that lies half a millimetre over the skin is cut by it as soon as the wrist bends, for skin and cloth both have flat faces between their points.
Every sleeve keeps `ROOM` from the arm of whoever wears that cut, over its last hand's breadth; what lies beside a point that has to go outwards goes along, inner layers too. May run again."""
import glob
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

import compose
import hems
import pack
import paths

ROOM, NEAR = .0055, .022; WEARERS = dict(f=(0, 1, 2, 3, 5), m=(8, 9, 10, 11, 13), g=(6, 7), b=(14, 15)); ARM = [9, 10, 18, 19, 51, 52]
BODIES = {}


def body(w):
    if w not in BODIES:
        BODIES[w] = compose.Body(compose.cast()[w]["appearance"])
    return BODIES[w]


def main(name):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f)
    if h["slot"] not in ("top", "full"):
        return
    a = dict(a); T = a["index"].astype(int); used = np.zeros(len(a["uv"]), bool); used[T] = True; W = a["shares"] / a["shares"].sum(1, keepdims=True); arm = np.where(np.isin(a["bones"], ARM), W, 0).sum(1); share = a["tie_share"] / 65535.; off, most = {}, 0
    for fit, who in WEARERS.items():
        if "fit_" + fit not in a:
            continue
        go = np.zeros((len(arm), 3))
        for w in who:
            b = body(w); P = np.asarray(compose.garment_points(a, h, fit, b)); J = b.joints; n = b.normals(b.p); out = (n[a["tie"].astype(int)] * share[..., None]).sum(1); out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9); skin = (b.p[a["tie"].astype(int)] * share[..., None]).sum(1); gap = ((P - skin) * out).sum(1)
            s = np.where(P[:, 0] > 0, 0, 1); U, Q = J[[51, 52]][s], J[[9, 10]][s]; along = ((P - U) * (Q - U)).sum(1) / ((Q - U) ** 2).sum(1); long = np.linalg.norm(Q - U, axis=1); need = np.zeros(len(P))
            for g in (0, 1):
                m = used & (arm > .85) & (s == g)
                if m.any():
                    end = along[m].max(); k = m & (gap > -.003) & (gap < ROOM); need[k] = np.maximum(need[k], (ROOM - gap[k]) * compose.step(.12, .05, (end - along[k]) * long[k]))
            i = np.flatnonzero(need > 2e-4)
            if not len(i):
                continue
            d, j = cKDTree(P[i]).query(P, 12, distance_upper_bound=NEAR); k = np.where(np.isfinite(d), need[i[np.minimum(j, len(i) - 1)]] * (1 - (np.where(np.isfinite(d), d, 0) / NEAR) ** 2), 0); push = k.max(1) * (arm > .5); v = out * push[:, None]; go = np.where((push > np.linalg.norm(go, axis=1))[:, None], v, go)
        _, one = hems.welded(np.asarray(compose.garment_points(a, h, fit, body(who[0])))); s = np.zeros((one.max() + 1, 3)); c = np.zeros(one.max() + 1); np.add.at(s, one, go); np.add.at(c, one, 1); go = (s / c[:, None])[one]  # what is sewn stays together
        off[fit] = a["fit_" + fit] * h["step"] + go; most = max(most, float(np.linalg.norm(go, axis=1).max()))
    h["step"] = max(h["step"], float(max(np.abs(v).max() for v in off.values()) / 32700))
    for k, v in off.items():
        a["fit_" + k] = np.round(v / h["step"]).astype("i2")
    h.pop("arrays"); pack.write(f, a, **h); print("%-15s by %.1f mm at most" % (name, most * 1000))


if __name__ == "__main__":
    for name in sys.argv[1:] or [os.path.basename(f)[:-7] for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "outfits", "*.people")))]:
        main(name)
