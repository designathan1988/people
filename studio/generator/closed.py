"""closed.py [look] [garment ...] : closes small holes in a garment's cloth. An open edge that runs round fewer than MOST points and is less than WIDE across is no hem, cuff or neckline: faces are missing there, taken out with needles. New faces use the
points that are there. Scraps go: a piece of fewer than SCRAP faces hangs on nothing and floats away from its hem as soon as somebody moves. So do ears: faces that hang by one side and end in a sharp point, left over where an edge was sewn (not in FOLDED garments, whose collars end in points). Buttons are pieces of their own and stay as they are. May run again: what is whole stays."""
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

import compose
import outside
import pack
import paths
from pressed import FOLDED

MOST, WIDE, BUTTON, SCRAP, SHARP = 12, .045, 60, 10, 60


def edges(P, T):
    """after[a] = (b, corner of a) for each open edge as its face runs along it; only where the edge is simple."""
    one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); t = one[T]; n = one.max() + 1; ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2]); t, c = t[ok], T[ok]
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); v = np.concatenate([c[:, 0], c[:, 1], c[:, 2]]); free = ~np.isin(e[:, 0] * n + e[:, 1], e[:, 1] * n + e[:, 0]); piece = connected_components(sp.coo_matrix((np.ones(len(e)), e.T), (n, n)), False)[1]; big = np.bincount(piece)[piece] > BUTTON
    e, v = e[free], v[free]; simple = (np.bincount(e[:, 0], minlength=n) == 1) & (np.bincount(e[:, 1], minlength=n) == 1) & big; return {a: (b, x) for (a, b), x in zip(e.tolist(), v.tolist()) if simple[a] and simple[b]}


def small(P, T):
    """for each face: whether it belongs to a button"""
    one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); t = one[T]; n = one.max() + 1; piece = connected_components(sp.coo_matrix((np.ones(2 * len(t)), np.concatenate([t[:, :2], t[:, 1:]]).T), (n, n)), False)[1][t[:, 0]]; return np.bincount(piece)[piece] < BUTTON


def scraps(P, T):
    """for each face: whether it belongs to a scrap"""
    one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); t = one[T]; n = one.max() + 1; piece = connected_components(sp.coo_matrix((np.ones(2 * len(t)), np.concatenate([t[:, :2], t[:, 1:]]).T), (n, n)), False)[1][t[:, 0]]; return np.bincount(piece)[piece] < SCRAP


def ears(P, T):
    """for each face: whether it is an ear: it hangs by one side only (or by a corner) and ends in a point sharper than SHARP. At an edge it stands out as a tooth, and folds over as soon as somebody moves."""
    out = np.zeros(len(T), bool); one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); n = one.max() + 1; Q = np.zeros((n, 3)); Q[one] = P
    for _ in range(6):
        i = np.flatnonzero(~out); t = one[T[i]]; e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); _, inv, many = np.unique(e[:, 0] * n + e[:, 1], return_inverse=True, return_counts=True); free = (many[inv.reshape(-1)] == 1).reshape(3, -1).T; k = free.sum(1); a, b, c = Q[t[:, 0]], Q[t[:, 1]], Q[t[:, 2]]
        bend = lambda x, y, z: np.degrees(np.arccos(np.clip(((x - y) * (z - y)).sum(1) / np.maximum(np.linalg.norm(x - y, axis=1) * np.linalg.norm(z - y, axis=1), 1e-12), -1, 1))); tip = np.where(~free[:, 0], bend(b, c, a), np.where(~free[:, 1], bend(c, a, b), bend(a, b, c))); bad = (k == 3) | (k == 2) & (tip < SHARP)
        if not bad.any():
            break
        out[i[bad]] = True
    return out


def back(P, T):
    """for each face: whether it looks the other way than the cloth it hangs in"""
    one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); t = one[T]; n = one.max() + 1; N = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); V = np.zeros((n, 3)); np.add.at(V, t.reshape(-1), np.repeat(N, 3, 0)); W = V[t].sum(1) - 3 * N; return (N * W).sum(1) < -.2 * np.linalg.norm(N, axis=1) * np.linalg.norm(W, axis=1)


def rim(P, T):
    """for each face: whether one of its sides is free"""
    one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); t = one[T]; n = one.max() + 1; e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); _, inv, many = np.unique(e[:, 0] * n + e[:, 1], return_inverse=True, return_counts=True); return (many[inv.reshape(-1)] == 1).reshape(3, -1).any(0)


def turned(name, a, h, T):
    """Faces folded back over the edge of a neckline, an armhole or a hem, on most who wear it: they go, and what they leave is even."""
    G = [np.asarray(compose.garment_points(a, h, k, outside.body(outside.WEARERS[k][0])[0]), float) for k in "mfgb" if "fit_" + k in a]; gone = np.zeros(len(T), bool)
    for _ in range(6):
        i = np.flatnonzero(~gone); t = T[i]; bad = (sum(back(P, t).astype(int) for P in G) * 2 >= len(G)) & rim(G[0], t) & ~small(G[0], t)
        if not bad.any():
            break
        gone[i[bad]] = True
    return gone


def main(name, look):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a); T = a["index"].astype(int); fit = next(k for k in "mfgb" if "fit_" + k in a); P = np.asarray(compose.garment_points(a, h, fit, outside.body(outside.WEARERS[fit][0])[0]), float); bits = scraps(P, T); ear = np.zeros(len(T), bool) if name in FOLDED else ears(P, T) & ~small(P, T); ear |= False if name in FOLDED else turned(name, a, h, T); bits |= ear; T = T[~bits]; after = edges(P, T); new, holes, done = [], 0, set()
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
    print(f"{name:14} {holes} small holes, {len(new)} faces; {int(bits.sum())} faces of scraps and {int(ear.sum())} ears or faces turned back", flush=True)
    if (new or bits.any()) and not look:
        a["index"] = np.concatenate([T, np.array(new, int).reshape(-1, 3)]).astype(a["index"].dtype); h.pop("arrays"); pack.write(f, a, **h)


if __name__ == "__main__":
    look = "look" in sys.argv
    for name in [x for x in sys.argv[1:] if x != "look"] or [n[:-7] for n in sorted(os.listdir(os.path.join(paths.PEOPLE, "outfits"))) if n.endswith(".people")]:
        if pack.read(os.path.join(paths.PEOPLE, "outfits", name + ".people"))[0]["slot"] in ("top", "bottom", "full"):
            main(name, look)
