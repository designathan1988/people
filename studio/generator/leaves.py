"""leaves.py [garment ...] : collars, lapels and ties are leaves of two layers and a narrow band round them.
1. Some bands were sewn inside out, and drew a black line round the leaf: they are turned.
2. The collar of a jacket stood off the shoulders: its outer edge comes down on to them, turning about its fold.
3. The shirt's rolled edge came through the back of the jacket, and the jacket's own neckline showed beside its fold: those faces go.
Works on each file once and marks it."""
import glob
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import compose
import pack
import paths

WHO = dict(f=2, m=8, g=6, b=14)
JACKETS = ("blazer", "blazer_fitted", "coat")


def pieces(P, T):
    _, one = np.unique(np.round(P, 5), axis=0, return_inverse=True); one = one.reshape(-1); t = one[T]; m = one.max() + 1
    c = connected_components(coo_matrix((np.ones(3 * len(t)), (t.ravel(), np.roll(t, -1, 1).ravel())), (m, m)), directed=False)[1]; return c[t[:, 0]], one


def faces(P, T):
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); s = np.linalg.norm(n, axis=1); return P[T].mean(1), n / np.maximum(s, 1e-12)[:, None], s / 2


def bands(P, T):
    """The faces of bands that look inwards."""
    c, _ = pieces(P, T); C, N, S = faces(P, T); shell = np.bincount(c).argmax(); edge = np.sort(np.linalg.norm(P[T] - P[np.roll(T, 1, 1)], axis=2), 1)[:, 0]; turn = np.zeros(len(T), bool)
    for k in np.unique(c):
        s = c == k
        if k == shell or s.sum() < 8 or np.median(edge[s]) > .0045 or s.sum() > 700:  # bands are narrow: their faces have one short side
            continue
        o = ~s & (c != shell); near = cKDTree(C[o]).query_ball_point(C[s], .02); d = np.array([x - C[o][n].mean(0) if len(n) else np.zeros(3) for x, n in zip(C[s], near)]); say = ((N[s] * d).sum(1) * S[s])
        if say.sum() < 0:
            turn |= s
    return turn


def top(P, T, box, step=.002):
    """Height of the jacket's shell over a grid of the ground, and how level it is there."""
    x0, x1, z0, z1 = box; nx, nz = int((x1 - x0) / step) + 1, int((z1 - z0) / step) + 1; H = np.full((nx, nz), -9.0); U = np.zeros((nx, nz)); _, N, _ = faces(P, T)
    for f, n in zip(T[N[:, 1] > .05], N[N[:, 1] > .05]):
        A, B, C = P[f]; a0, a1 = int(max(0, (min(A[0], B[0], C[0]) - x0) / step)), int(min(nx - 1, (max(A[0], B[0], C[0]) - x0) / step + 1)); b0, b1 = int(max(0, (min(A[2], B[2], C[2]) - z0) / step)), int(min(nz - 1, (max(A[2], B[2], C[2]) - z0) / step + 1))
        if a1 <= a0 or b1 <= b0:
            continue
        X, Z = np.meshgrid(x0 + np.arange(a0, a1 + 1) * step, z0 + np.arange(b0, b1 + 1) * step, indexing="ij"); D = (B[0] - A[0]) * (C[2] - A[2]) - (C[0] - A[0]) * (B[2] - A[2])
        if abs(D) < 1e-12:
            continue
        u = ((B[0] - X) * (C[2] - Z) - (C[0] - X) * (B[2] - Z)) / D; v = ((C[0] - X) * (A[2] - Z) - (A[0] - X) * (C[2] - Z)) / D; w = 1 - u - v; Y = u * A[1] + v * B[1] + w * C[1]; S = (slice(a0, a1 + 1), slice(b0, b1 + 1)); ok = (u >= -.01) & (v >= -.01) & (w >= -.01) & (Y > H[S]); H[S][ok] = Y[ok]; U[S][ok] = n[1]
    def at(p):
        i, j = np.clip(((p[:, 0] - x0) / step + .5).astype(int), 0, nx - 1), np.clip(((p[:, 2] - z0) / step + .5).astype(int), 0, nz - 1); return H[i, j], U[i, j]
    return at


ease = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


def jacket(P, T, white, neck):
    """How far each point moves for the collar to lie. white: faces that are shirt."""
    c, one = pieces(P, T); shell = np.bincount(c).argmax(); C, N, _ = faces(P, T); X = P.copy(); lie = np.zeros(len(P), bool)
    # the collar: pieces of the jacket's cloth that go round the neck
    leaf = [k for k in np.unique(c) if k != shell and (c == k).sum() > 150 and not white[c == k].mean() > .4 and np.ptp(P[T[c == k]].reshape(-1, 3)[:, 0]) > .2 and P[T[c == k]].reshape(-1, 3)[:, 1].min() > neck[1] - .16]
    sheet = [np.unique(T[c == k]) for k in leaf]; S = T[c == shell]; at = top(P, S, (-.24, .24, neck[2] - .2, neck[2] + .2))
    if len(sheet):
        v = np.concatenate(sheet); q = P[v] - [0, 0, neck[2] + .01]; r = np.hypot(q[:, 0], q[:, 2]); a = ((np.arctan2(q[:, 0], -q[:, 2]) + np.pi) / (2 * np.pi) * 90).astype(int) % 90; far = np.zeros(90); fold = np.zeros(90); drop = np.full(90, np.nan)
        for k in range(90):
            i = np.flatnonzero((np.abs((a - k + 45) % 90 - 45) <= 1))
            if len(i) < 6:
                continue
            far[k] = r[i].max(); fold[k] = r[i][P[v[i], 1].argmax()]; j = i[r[i] > far[k] - .008]; h, u = at(P[v[j]]); ok = h > 0
            if ok.sum() and far[k] - fold[k] > .015:
                gap = np.median((P[v[j], 1] - h)[ok]); up = np.median(u[ok]); drop[k] = np.clip(gap - .0035 / max(up, .3), 0, .03) * ease((up - .35) / .3)
        d = gaussian_filter1d(np.nan_to_num(drop), 2.5, mode="wrap"); w = ease((r - fold[a]) / np.maximum(far[a] - fold[a], .01)); w *= 1 - ease((q[:, 2] - .015) / .04); X[v, 1] -= w * d[a]; lie[v] = True
        for s in sheet:  # neither layer goes through the shoulder
            h, u = at(X[s]); low = (h > 0) & (u > .5) & (X[s, 1] < P[s, 1]) & (X[s, 1] < h + .0015) & (X[s, 1] > h - .02) & (P[s, 1] >= h - .001); X[s[low], 1] = h[low] + .0015
        print("   collar comes down by up to", round(float(d.max()) * 1000, 1), "mm")
    return X - P


def spare(P, T, white, neck):
    """Faces nobody should see: the shirt's rolled edge behind the shoulders, and the jacket's own neckline where a fold of its collar or lapel is in front of it."""
    c, one = pieces(P, T); shell = np.bincount(c).argmax(); C, N, S = faces(P, T); shirt = [k for k in np.unique(c) if k != shell and white[c == k].mean() > .4 and P[T[c == k]].reshape(-1, 3)[:, 1].min() < neck[1] - .15]
    gone = np.isin(c, shirt) & (C[:, 2] < neck[2] - .012) & (C[:, 1] < neck[1] + .012); leaf = [k for k in np.unique(c) if k != shell and (c == k).sum() > 25 and not white[c == k].mean() > .4 and P[T[c == k]].reshape(-1, 3)[:, 1].max() > neck[1] - .09]
    t = one[T[c == shell]]; e = np.sort(np.stack([t, np.roll(t, -1, 1)], 2).reshape(-1, 2), 1); _, inv, n = np.unique(e, axis=0, return_inverse=True, return_counts=True); f = np.flatnonzero(c == shell); Q = C[np.isin(c, leaf)]
    if len(Q):
        # the fold: from the neck outwards the leaf begins there; the shell may not reach further in than it does
        near = cKDTree(Q).query(P[T[f]].reshape(-1, 3))[0].reshape(-1, 3).max(1) < .022; hole = np.isin(t, np.unique(e[n[inv.reshape(-1)] == 1])).any(1); up = (C[f, 1] > neck[1] - .15) & (C[f, 2] > neck[2] + .03) & (np.abs(C[f, 0]) < .13); gone[f[near & hole & up]] = True
    return gone


def even(a, h, body, fits, use):
    """Single points of a hem that stand a centimetre off the line of their neighbours, as teeth, return to it. A hem's folded band runs level across the picture: that gives their order."""
    P = np.asarray(compose.garment_points(a, h, use, body[use].p)); T = a["index"].astype(int); _, one = np.unique(np.round(P, 5), axis=0, return_inverse=True); one = one.reshape(-1); used = np.zeros(len(P), bool); used[np.unique(T)] = True; uv = a["uv"] / 65535 * h["metres"]; low = used & (P[:, 1] < body[use].joints[43, 1] + .06) & (np.abs(P[:, 0]) < .28); rows = np.round(uv[:, 1] * 1000).astype(int); told = 0
    move = {k: np.zeros((one.max() + 1, 3)) for k in fits}
    for r in np.unique(rows[low]):
        i = np.flatnonzero(low & (rows == r)); i = i[np.argsort(uv[i, 0])]
        for run in np.split(i, np.flatnonzero(np.diff(uv[i, 0]) > .03) + 1):
            if len(run) < 9:
                continue
            for k in fits:
                X = np.asarray(compose.garment_points(a, h, k, body[k].p))[run]; n = len(X); m = np.array([np.median(np.delete(X[max(0, j - 3):j + 4], min(j, 3), 0)[:, 1]) for j in range(n)]); off = X[:, 1] - m; bad = np.abs(off) > .006; bad[[0, 1, -2, -1]] = False
                if not bad.any() or bad.mean() > .3:
                    continue
                g = np.flatnonzero(~bad); new = np.stack([np.interp(np.arange(n), g, X[g, c]) for c in range(3)], 1); move[k][one[run[bad]]] = (new - X)[bad]; told += int(bad.sum())
                if k == use:  # and the picture on the cloth above them
                    flat = np.array(a["uv"], float); near = [[v for v in np.flatnonzero((one == one[j]) & used) if np.abs(uv[v, 1] - uv[j, 1]) > .004] for j in run]
                    for j in np.flatnonzero(bad):
                        for v in near[j]:
                            l, r_ = (next((x for x in side if not bad[x] and near[x]), None) for side in (range(j - 1, -1, -1), range(j + 1, n)))
                            if l is not None and r_ is not None:
                                f = (j - l) / (r_ - l); p_, q_ = (flat[min(near[x], key=lambda w: np.abs(uv[w] - uv[v]).sum())] for x in (l, r_)); flat[v] = p_ * (1 - f) + q_ * f
                    a["uv"] = np.clip(np.round(flat), 0, 65535).astype(a["uv"].dtype)
    for k in fits:
        a["fit_" + k] = np.clip(a["fit_" + k].astype(int) + np.round(move[k][one] / h["step"]).astype(int), -32767, 32767).astype("i2")
    return told


def tongue(f):
    """The tongue of a high shoe lies crumpled in the closed shaft, where nobody sees it, and came through its rim: it goes."""
    h, a = pack.read(f)
    if h.get("tongue"):
        return
    a = dict(a); b = compose.Body(compose.cast()[WHO["m"]]["appearance"]); P = np.asarray(compose.garment_points(a, h, "m", b.p)); T = a["index"].astype(int); c, _ = pieces(P, T); info = np.array(Image.open(f[:-7] + "_info.png"))[..., 2].astype(int); n = len(info); uv = a["uv"] / 65535; zone = info[np.clip(((1 - uv[:, 1]) * n).astype(int), 0, n - 1), np.clip((uv[:, 0] * n).astype(int), 0, n - 1)]; gone = np.zeros(len(P), bool)
    for k in np.unique(c):  # a piece of the shoe's own cloth that lies high and reaches neither toe nor sole
        v = np.unique(T[c == k])
        if (c == k).sum() < 400 and np.median(zone[v]) <= 64 and P[v, 1].max() > .13 and P[v, 1].min() > .06:
            gone[v] = True
    told = []
    for k in [k for k in a if k.startswith("index")]:
        g = gone[a[k].astype(int)].all(1); a[k] = a[k][~g]; told.append(int(g.sum()))
    h.pop("arrays"); pack.write(f, a, tongue=True, **h); print(h["garment"], "faces of the tongue taken away, by level:", told)


def leaves(f):
    h, a = pack.read(f); name = h["garment"]
    if name in JACKETS + ("denim_jacket",) and not h.get("even"):
        a = dict(a); fits = [k[4:] for k in a if k.startswith("fit_")]; body = {k: compose.Body(compose.cast()[WHO[k]]["appearance"]) for k in fits}; n = even(a, h, body, fits, "m" if name in ("blazer", "coat") else "f"); print(name, "points of the hem put in line:", n); h.pop("arrays"); pack.write(f, a, even=True, **h); h, a = pack.read(f)
    if h.get("leaves") or h["slot"] == "shoes":
        return
    a = dict(a); fits = [k[4:] for k in a if k.startswith("fit_")]; use = "f" if "f" in fits else fits[0]; body = {k: compose.Body(compose.cast()[WHO[k]]["appearance"]) for k in fits}; P = np.asarray(compose.garment_points(a, h, use, body[use].p)); told = []
    for k in [k for k in a if k.startswith("index")]:
        t = a[k].copy(); turn = bands(P, t.astype(int)); t[turn] = t[turn][:, ::-1]; a[k] = t; told.append(int(turn.sum()))
    if name in JACKETS:
        info = np.array(Image.open(f[:-7] + "_info.png"))[..., 2].astype(int); s = len(info); T = a["index"].astype(int); uv = a["uv"] / 65535; zone = info[np.clip(((1 - uv[:, 1]) * s).astype(int), 0, s - 1), np.clip((uv[:, 0] * s).astype(int), 0, s - 1)]; c, _ = pieces(P, T); white = np.zeros(len(T), bool)
        for k in np.unique(c):
            white[c == k] = (zone[T[c == k]] > 64).mean() > .4
        move = {k: jacket(np.asarray(compose.garment_points(a, h, k, body[k].p)), T, white, body[k].joints[26]) for k in fits}
        for k in [k for k in a if k.startswith("index")][:2]:
            t = a[k].astype(int); c, _ = pieces(P, t); w = np.zeros(len(t), bool)
            for q in np.unique(c):
                w[c == q] = (zone[t[c == q]] > 64).mean() > .4 or (c == q).sum() > 900 and q != np.bincount(c).argmax()
            g = spare(P, t, w, body[use].joints[26]); a[k] = a[k][~g]; print("  ", k, "spare faces:", int(g.sum()))
        for k in fits:
            a["fit_" + k] = np.clip(a["fit_" + k].astype(int) + np.round(move[k] / h["step"]).astype(int), -32767, 32767).astype("i2")
    if any(told) or name in JACKETS:
        h.pop("arrays"); pack.write(f, a, leaves=True, **h)
    print(name, "faces of bands turned, by level:", told)


if __name__ == "__main__":
    for n in ("hightop", "boot"):
        tongue(os.path.join(paths.PEOPLE, "outfits", n + ".people"))
    for f in [os.path.join(paths.PEOPLE, "outfits", n + ".people") for n in sys.argv[1:]] or sorted(glob.glob(os.path.join(paths.PEOPLE, "outfits", "*.people"))):
        leaves(f)
