"""clear.py [garment ...] : every top, dress and sleeve lies outside of whoever wears that cut, measured against the real skin and not against the points it is tied to. On the trunk by some millimetres; more round a wrist,
where a cuff half a millimetre over the skin is cut by it as soon as the hand bends, and along an armhole without a sleeve, where chest and armpit round themselves when the arm hangs. What lies beside a point that has to go
outwards goes along, inner layers too. May run again. clear.py look [garment ...] only tells how many points lie less than a millimetre over the skin of each wearer, or in it."""
import glob
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

import compose
import hems
import pack
import paths

TRUNK, WRIST, HOLE, NEAR = .0035, .0055, .0075, .024; WEARERS = dict(f=(0, 1, 2, 3, 5), m=(8, 9, 10, 11, 13), g=(6, 7), b=(14, 15)); ARM = [9, 10, 18, 19, 51, 52]
BODIES = {}


def body(w):
    """A person of the cast and their skin as a cloud of places, each with its way out."""
    if w not in BODIES:
        b = compose.Body(compose.cast()[w]["appearance"]); T = b.c["skin_triangles"].astype(int).reshape(-1, 3); T = T[(T < b.b).all(1)]; n = b.normals(b.p); k = 4; W = np.array([(i / k, j / k, 1 - (i + j) / k) for i in range(k + 1) for j in range(k + 1 - i)])
        S = np.einsum("wk,tkd->twd", W, b.p[T]).reshape(-1, 3); N = np.einsum("wk,tkd->twd", W, n[T]).reshape(-1, 3); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9); BODIES[w] = b, cKDTree(S), S, N
    return BODIES[w]


def gap(P, w):
    b, tree, S, N = body(w); _, i = tree.query(P); return ((P - S[i]) * N[i]).sum(1), N[i]


def main(name, look):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f)
    if h["slot"] not in ("top", "full"):
        return
    a = dict(a); T = a["index"].astype(int); used = np.zeros(len(a["uv"]), bool); used[T] = True; W = a["shares"] / a["shares"].sum(1, keepdims=True); arm = np.where(np.isin(a["bones"], ARM), W, 0).sum(1); most, told = 0, []
    bare = (used & (arm > .9)).sum() < 60; off = {k: a["fit_" + k] * h["step"] for k in WEARERS if "fit_" + k in a}
    for turn in range(1 if look else 4):
        for fit in off:
            go = np.zeros((len(arm), 3))
            for w in WEARERS[fit]:
                b = body(w)[0]; P = np.asarray(compose.garment_points({**a, "fit_" + fit: off[fit] / h["step"]}, h, fit, b)); J = b.joints; g, out = gap(P, w); told.append("%d: %d" % (w, (used & (g < .001) & (g > -.045)).sum())); room = np.zeros(len(P))
                if look:
                    continue
                if name not in ("blazer", "blazer_fitted", "coat"):  # these have a shirt front and a lining of their own
                    room[used] = TRUNK
                s = np.where(P[:, 0] > 0, 0, 1); U, Q = J[[51, 52]][s], J[[9, 10]][s]; along = ((P - U) * (Q - U)).sum(1) / ((Q - U) ** 2).sum(1); long = np.linalg.norm(Q - U, axis=1)
                for side in (0, 1):
                    m = used & (arm > .85) & (s == side)
                    if m.any() and not bare:
                        room[m] = np.maximum(room[m], WRIST * compose.step(.12, .05, (along[m].max() - along[m]) * long[m]))
                if bare:
                    first, one = hems.welded(P); r, _ = hems.rows(one[T]); runs = [x for x in hems.loops(r) if .06 < abs(P[first[x]][:, 0].mean()) and np.abs(P[first[x]][:, 0]).max() < J[51, 0] + .05 and P[first[x]][:, 1].mean() > J[51, 1] - .25]
                    if runs:
                        room = np.maximum(room, used * HOLE * compose.step(.075, .025, cKDTree(np.concatenate([P[first[x]] for x in runs])).query(P)[0]))
                need = np.where((g > -.045) & used, np.maximum(room - g, 0), 0); i = np.flatnonzero(need > 3e-4)
                if not len(i):
                    continue
                d, j = cKDTree(P[i]).query(P, 16, distance_upper_bound=NEAR); far = ~np.isfinite(d); push = np.where(far, 0, need[i[np.minimum(j, len(i) - 1)]] * (1 - (np.where(far, 0, d) / NEAR) ** 2)).max(1); v = out * push[:, None]; go = np.where((push > np.linalg.norm(go, axis=1))[:, None], v, go)
            _, one = hems.welded(np.asarray(compose.garment_points(a, h, fit, body(WEARERS[fit][0])[0]))); s = np.zeros((one.max() + 1, 3)); c = np.zeros(one.max() + 1); np.add.at(s, one, go); np.add.at(c, one, 1); go = (s / c[:, None])[one]  # what is sewn stays together
            off[fit] = off[fit] + go; most = max(most, float(np.linalg.norm(go, axis=1).max()))
    if look:
        print("%-15s points in or on the skin, by person: %s" % (name, ", ".join(told))); return
    h["step"] = max(h["step"], float(max(np.abs(v).max() for v in off.values()) / 32700))
    for k, v in off.items():
        a["fit_" + k] = np.round(v / h["step"]).astype("i2")
    h.pop("arrays"); pack.write(f, a, **h); print("%-15s outwards by %.1f mm at most in one turn" % (name, most * 1000))


if __name__ == "__main__":
    for name in [x for x in sys.argv[1:] if x != "look"] or [os.path.basename(f)[:-7] for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "outfits", "*.people")))]:
        main(name, "look" in sys.argv[1:])
