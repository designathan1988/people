"""closed.py [look] [garment ...] : closes small holes in a garment's cloth. An open edge that runs round fewer than MOST points and is less than WIDE across is no hem, cuff or neckline: faces are missing there, taken out with needles. New faces use the
points that are there. Scraps go: a piece of fewer than SCRAP faces hangs on nothing and floats away from its hem as soon as somebody moves. Buttons are pieces of their own and stay as they are. May run again: what is whole stays."""
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

import compose
import outside
import pack
import paths

MOST, WIDE, BUTTON, SCRAP = 12, .045, 60, 10


def edges(P, T):
    """after[a] = (b, corner of a) for each open edge as its face runs along it; only where the edge is simple."""
    one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); t = one[T]; n = one.max() + 1; ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2]); t, c = t[ok], T[ok]
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); v = np.concatenate([c[:, 0], c[:, 1], c[:, 2]]); free = ~np.isin(e[:, 0] * n + e[:, 1], e[:, 1] * n + e[:, 0]); piece = connected_components(sp.coo_matrix((np.ones(len(e)), e.T), (n, n)), False)[1]; big = np.bincount(piece)[piece] > BUTTON
    e, v = e[free], v[free]; simple = (np.bincount(e[:, 0], minlength=n) == 1) & (np.bincount(e[:, 1], minlength=n) == 1) & big; return {a: (b, x) for (a, b), x in zip(e.tolist(), v.tolist()) if simple[a] and simple[b]}


def scraps(P, T):
    """for each face: whether it belongs to a scrap"""
    one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); t = one[T]; n = one.max() + 1; piece = connected_components(sp.coo_matrix((np.ones(2 * len(t)), np.concatenate([t[:, :2], t[:, 1:]]).T), (n, n)), False)[1][t[:, 0]]; return np.bincount(piece)[piece] < SCRAP


def main(name, look):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a); T = a["index"].astype(int); fit = next(k for k in "mfgb" if "fit_" + k in a); P = np.asarray(compose.garment_points(a, h, fit, outside.body(outside.WEARERS[fit][0])[0]), float); bits = scraps(P, T); T = T[~bits]; after = edges(P, T); new, holes, done = [], 0, set()
    for start in after:
        loop, at = [], start
        while at in after and at not in done and len(loop) <= MOST:
            done.add(at); loop.append(at); at = after[at][0]
        c = [after[k][1] for k in loop][::-1]
        if at != start or not 3 <= len(c) <= MOST or np.ptp(P[c], axis=0).max() > WIDE:
            continue
        holes += 1
        while len(c) > 3:  # the shortest way across first
            n = len(c); i = min(range(n), key=lambda i: np.linalg.norm(P[c[i - 1]] - P[c[(i + 1) % n]])); new.append((c[i - 1], c[i], c[(i + 1) % n])); c.pop(i)
        new.append(tuple(c))
    print(f"{name:14} {holes} small holes, {len(new)} faces; {int(bits.sum())} faces of scraps", flush=True)
    if (new or bits.any()) and not look:
        a["index"] = np.concatenate([T, np.array(new, int).reshape(-1, 3)]).astype(a["index"].dtype); h.pop("arrays"); pack.write(f, a, **h)


if __name__ == "__main__":
    look = "look" in sys.argv
    for name in [x for x in sys.argv[1:] if x != "look"] or [n[:-7] for n in sorted(os.listdir(os.path.join(paths.PEOPLE, "outfits"))) if n.endswith(".people")]:
        if pack.read(os.path.join(paths.PEOPLE, "outfits", name + ".people"))[0]["slot"] in ("top", "bottom", "full"):
            main(name, look)
