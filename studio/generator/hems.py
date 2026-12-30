"""hems.py [garment ...] : takes away the narrow strip under a hem, a cuff, the end of a leg or a neckline that was left with a few long pieces. It looks down and in, so nobody sees it; but its points are the
points of the cloth above it, and its long narrow faces bent the light on them: a row of small dark teeth along every hem. Where the strip is as fine as the cloth (jackets, collars) it stays, for there it is the thickness one sees.
What is gone is gone, so it may run again. Without writing: hems.py look [garment ...]"""
import glob
import os
import sys

import numpy as np

import compose
import pack
import paths

WHO = dict(f=0, m=8, g=6, b=14)


def rows(T):
    """Edges that only one face has, each with that face: (from, to, the face's third point)."""
    e = np.stack([T, np.roll(T, -1, 1)], 2).reshape(-1, 2); third = np.roll(T, 1, 1).reshape(-1); _, inv, n = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True); m = n[inv.reshape(-1)] == 1
    return np.concatenate([e[m], third[m][:, None]], 1), np.flatnonzero(m) // 3


def welded(P):
    _, first, one = np.unique(np.round(P, 5), axis=0, return_index=True, return_inverse=True); return first, one.reshape(-1)


def teeth(P, T):
    """The angle, in degrees, between each face at an edge and the cloth it hangs from."""
    first, one = welded(P); t = one[T]; rim, _ = rows(t); on = np.zeros(len(first), bool); on[rim[:, :2]] = True; touch = on[t].any(1); n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); size = np.linalg.norm(n, axis=1)
    above = np.zeros((len(first), 3)); np.add.at(above, t[~touch].reshape(-1), np.repeat(n[~touch], 3, 0)); s = np.linalg.norm(above, axis=1, keepdims=True); above = np.where(s > 0, above / np.maximum(s, 1e-12), 0)
    want = np.where(on[t][..., None], 0, above[t]).sum(1); k = np.linalg.norm(want, axis=1); ok = touch & (k > 0) & (size > 1e-9); angle = np.zeros(len(T)); angle[ok] = np.degrees(np.arccos(np.clip((n[ok] / size[ok][:, None] * want[ok] / k[ok][:, None]).sum(1), -1, 1))); return angle


def coarse(P, T, more=1.2):
    """The faces of the strips to take away: a strip is one run of edge pieces with the faces that touch it. Coarse is one whose row above has `more` times as many points as its edge."""
    first, one = welded(P); t = one[T]; Q = P[first]; n = len(first); r, _ = rows(t); on = np.zeros(n, bool); on[r[:, :2]] = True; own = np.arange(n)
    def head(i):
        while own[i] != i:
            own[i] = own[own[i]]; i = own[i]
        return i
    for i, j in r[:, :2]:
        own[head(i)] = head(j)
    label = np.array([head(i) if on[i] else -1 for i in range(n)]); touch = np.flatnonzero(on[t].any(1)); mine = label[t[touch]].max(1); off = teeth(P, T); gone = np.zeros(len(T), bool); told = []
    for g in np.unique(mine):
        k = touch[mine == g]; v = np.unique(t[k]); below = np.count_nonzero(on[v]); above = np.count_nonzero(~on[v]); turned = (off[k] > 25).mean(); high = np.linalg.norm(Q[t[k]] - np.roll(Q[t[k]], 1, 1), axis=2).min(1)
        if above > more * below and turned > .7 and np.median(high) < .014:
            gone[k] = True; told.append((below, above, float(np.median(Q[v][:, 1]))))
    return gone, told


def main(name, look):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f)
    if h.get("slot") == "shoes":
        return
    fit = next(k for k in WHO if "fit_" + k in a); P = np.asarray(compose.garment_points(a, h, fit, compose.Body(compose.cast()[WHO[fit]]["appearance"]))); T = a["index"].astype(int); gone, told = coarse(P, T)
    print("%-15s %5d faces, %4d under hems taken away: %s" % (name, len(T), gone.sum(), ", ".join("%d under %d at %.2f m" % x for x in told)))
    if gone.any() and not look:
        a = dict(a); a["index"] = a["index"][~gone]; h.pop("arrays"); pack.write(f, a, **h)


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a != "look"] or [os.path.basename(f)[:-7] for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "outfits", "*.people")))]
    for name in names:
        main(name, "look" in sys.argv[1:])
