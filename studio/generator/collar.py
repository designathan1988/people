"""collar.py [look] [garment ...] : the collar of a jacket falls in one clean line and lies on its back and shoulders, on everyone who wears that cut. Its outer edge had come out in waves, and in places had sunk into the cloth beneath.
A collar is two layers and the narrow band between them (756 faces each and 244 in a jacket, some 1,350 and 208 in a shirt, whose foot is sewn on where it belongs). What stands round the neck is left as it is; only the half that falls moves, most at its edge. Once per garment (flag "collar"). look : only tells."""
import os
import sys

import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

import clear
import compose
import hems
import pack
import paths

SHIRTS = ("shirt", "shirt_fitted", "shirt_short", "polo", "denim_jacket"); ROOM = .0045; G = np.linspace(0, 1, 5); SPOT = np.array([(i, j, 1 - i - j) for i in G for j in G if i + j <= 1.001]); BINS = 61


def cloud(P, T):
    N = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); S = np.einsum("wk,tkd->twd", SPOT, P[T]).reshape(-1, 3); return cKDTree(S), S, np.repeat(N, len(SPOT), 0)


def outer(P, uv, T):
    """The outer edge of one layer and its foot round the neck, each from corner to corner: their points in order. The sides of the outline between its four sharpest turns in the picture; of the two long ones that which hangs lower."""
    r, _ = hems.rows(T); L = max(hems.loops(r), key=len); q = uv[L]; n = len(L); turn = np.zeros(n)
    for i in range(n):
        a, b = q[i] - q[i - 2], q[(i + 2) % n] - q[i]; turn[i] = abs(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))
    c = []
    for i in np.argsort(-turn):
        if all(min(abs(i - j), n - abs(i - j)) > 4 for j in c):
            c.append(i)
        if len(c) == 4:
            break
    c = sorted(c); sides = [np.array([L[k % n] for k in range(a, (b if b > a else b + n) + 1)]) for a, b in zip(c, c[1:] + c[:1])]; sides.sort(key=lambda s: -np.linalg.norm(np.diff(uv[s], axis=0), axis=1).sum()); two = sorted(sides[:2], key=lambda s: P[s][:, 1].mean()); return [s if P[s[0], 0] < P[s[-1], 0] else s[::-1] for s in two]


def main(name, look):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a); T = a["index"].astype(int); uv = a["uv"] / 65535 * h["metres"]; off = {k: a["fit_" + k] * h["step"] for k in clear.WEARERS if "fit_" + k in a}
    import scipy.sparse as sp
    import scipy.sparse.csgraph as cg
    part = cg.connected_components(sp.csr_matrix((np.ones(T.size), (T.ravel(), np.roll(T, 1, 1).ravel())), (len(uv), len(uv))), False)[1][T[:, 0]]; ids, size = np.unique(part, return_counts=True); shirt = name in SHIRTS; layers = [k for k, s in zip(ids, size) if (1200 < s < 1500 if shirt else s == 756)]; band = [k for k, s in zip(ids, size) if (59 < s < 261 if shirt else s == 244)]; layers = sorted(layers, key=lambda k: np.ptp(uv[T[part == k]].reshape(-1, 2), axis=0).min())[:2]; assert len(layers) == 2, name  # the two of them are the narrowest pieces of that size
    if h.get("collar") and not look:
        return print(name, "has been done")
    points = lambda fit, w: np.asarray(compose.garment_points({**a, "fit_" + fit: off[fit] / h["step"]}, h, fit, clear.body(w)[0])); most = 0
    for fit in off:
        P = points(fit, clear.WEARERS[fit][0]); all_ = []; one = hems.welded(P)[1][T]; whole = cg.connected_components(sp.csr_matrix((np.ones(T.size), (one.ravel(), np.roll(one, 1, 1).ravel())), (one.max() + 1,) * 2), False)[1][one[:, 0]]; body = np.bincount(whole).argmax(); jacket = whole == body; _, tr, _, N = clear.body(clear.WEARERS[fit][0]); n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); out = jacket & ((n * N[tr.query(P[T].mean(1))[1]]).sum(1) > 0)  # the pieces of the jacket itself, sewn together, and of them what looks outwards
        for k in layers:
            v = np.unique(T[part == k]); s, neck = outer(P, uv, T[part == k]); along = lambda s: (lambda l: l / l[-1])(np.r_[0, np.cumsum(np.linalg.norm(np.diff(uv[s], axis=0), axis=1))]); l = along(s); fine = np.linspace(0, 1, 400); line = np.stack([np.interp(fine, l, uv[s][:, i]) for i in (0, 1)], 1); d, i = cKDTree(line).query(uv[v]); wide = d.max(); all_.append(dict(v=v, s=s, l=l, neck=neck, nl=along(neck), at=fine[i], fall=np.clip(1 - d / (.52 * wide), 0, 1), mid=d / wide))
        for c in all_:  # the edge in one line
            c["fall"] = c["fall"] ** 2 * (3 - 2 * c["fall"]); E = P[c["s"]]; w = np.ones(len(E)); w[[0, -1]] = 60; w[[1, -2]] = 6; new = np.stack([UnivariateSpline(c["l"], E[:, i], w=w, k=3, s=len(E) * .0032 ** 2)(c["l"]) for i in range(3)], 1); c["go"] = np.stack([np.interp(c["at"], c["l"], (new - E)[:, i]) for i in range(3)], 1) * c["fall"][:, None]
            if look:
                print("%-14s %s edge off its line by %.1f mm at most" % (name, fit, np.linalg.norm(new - E, axis=1).max() * 1000))
        if look:
            continue
        def carry():
            go = np.zeros((len(uv), 3)); v = np.concatenate([c["v"] for c in all_]); go[v] = np.concatenate([c["go"] for c in all_]); b = np.unique(T[np.isin(part, band)]); b = b[cKDTree(P[v]).query(P[b])[0] < .012]; go[b] = go[v[cKDTree(P[v]).query(P[b])[1]]]; off[fit] = off[fit] + go; return np.linalg.norm(go, axis=1).max()
        most = max(most, carry()); u = np.linspace(0, 1, BINS); smooth = lambda x, k: gaussian_filter1d(x, k, axis=0, mode="nearest")
        def spread(move, whole_=False):
            for c in all_:
                c["go"] = np.stack([np.interp(c["at"], u, move[:, i]) for i in range(3)], 1) * (1 if whole_ else c["fall"][:, None])
            return carry()
        def filled(x, many):
            have = many > 0; x[have] /= many[have, None]; return np.stack([np.interp(u, u[have], x[have, i]) for i in range(3)], 1)
        rim = np.unique(hems.rows(one[jacket])[0][:, :2]); first = hems.welded(P)[0]
        part_ = np.ones((BINS, 1)); room = ROOM + .0012 * shirt
        for turn in range(0 if shirt else 3):  # behind the neck the foot of the collar comes to where the jacket ends; in front it meets the lapels and stays
            pull = np.zeros((BINS, 3)); many = np.zeros(BINS); back = np.zeros((BINS, 3))
            for w in clear.WEARERS[fit]:
                P_ = points(fit, w); J = clear.body(w)[0].joints; r = P_[first[rim]]; r = r[(r[:, 1] > J[26, 1] - .07) & (np.abs(r[:, 0]) < .11)]; tree, S, N = cloud(P_, T[out])
                for c in all_:
                    q = P_[c["neck"]]; to = r[cKDTree(r).query(q)[1]]; b = np.round(c["nl"] * (BINS - 1)).astype(int); np.add.at(pull, b, to + N[tree.query(to)[1]] * .003 - q); np.add.at(many, b, 1); np.add.at(back, b, compose.step(.055, .015, q[:, 2:3] - J[26, 2]))
            pull = filled(pull, many.copy()); back = filled(back, many.copy()); part_ = compose.step(.15, .6, back); most = max(most, spread(smooth(pull * back, 3) * .8, True))
        for turn in range(5):  # the edge comes to rest on the cloth, seen over all of them
            pull = np.zeros((BINS, 3)); many = np.zeros(BINS)
            for w in clear.WEARERS[fit]:
                P_ = points(fit, w); tree, S, N = cloud(P_, T[out]); near = cKDTree(P_[first[rim]])
                for c in all_:
                    q = P_[c["s"]]; d, i = tree.query(q); g = ((q - S[i]) * N[i]).sum(1); ok = near.query(S[i])[0] > .009; b = np.round(c["l"] * (BINS - 1)).astype(int)[ok]; np.add.at(pull, b, (N[i] * np.clip(room - g, -.015, .015)[:, None])[ok]); np.add.at(many, b, 1)
            most = max(most, spread(smooth(filled(pull, many) * part_, 3) * .7))
        lie = [((q - S[i]) * N[i]).sum(1) for w in clear.WEARERS[fit] for P_ in [points(fit, w)] for tree, S, N in [cloud(P_, T[out])] for c in all_ for q in [P_[c["s"]]] for i in [tree.query(q)[1]]]; print("   %s %s: the edge lies %.1f to %.1f mm over the cloth" % (name, fit, min(x.min() for x in lie) * 1000, max(x.max() for x in lie) * 1000))
    if look:
        return
    h["step"] = max(h["step"], float(max(np.abs(v).max() for v in off.values()) / 32700)); h["collar"] = True
    for k, v in off.items():
        a["fit_" + k] = np.round(v / h["step"]).astype("i2")
    h.pop("arrays"); pack.write(f, a, **h); print("%-14s collar in one line, moved by %.1f mm at most in one turn" % (name, most * 1000))


if __name__ == "__main__":
    for name in [x for x in sys.argv[1:] if x != "look"] or ["blazer", "blazer_fitted", "coat", *SHIRTS]:
        main(name, "look" in sys.argv[1:])
