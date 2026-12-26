"""unlined.py [garment ...] : takes away the strip of a hem that is turned in. Simplifying left it a few long stiff faces, and wherever the cloth outside moved they came through it as tears.
The fold itself, which is what one sees, keeps all its points; those near it that stood off the cloth round them, as dents and tents, return to it. Works on each file once and marks it."""
import glob
import os
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import compose
import pack
import paths

WHO = dict(f=(2, "f"), m=(8, "m"))


def unlined(f):
    h, a = pack.read(f); name = h["garment"]
    if h.get("unlined") or h["slot"] == "shoes":
        return
    who, fit = WHO["m" if "fit_m" in a else "f"]; b = compose.Body(compose.cast()[who]["appearance"]); a = dict(a); P = np.asarray(compose.garment_points(a, h, fit, b.p)); share = a["tie_share"] / 65535.0
    zone = np.array(Image.open(f[:-7] + "_info.png"))[..., 2].astype(int); n_ = len(zone); shirted = name in ("blazer", "blazer_fitted", "coat")
    def plain(T):
        uv = a["uv"][T].mean(1) / 65535; return np.full(len(T), not shirted) | (zone[np.clip(((1 - uv[:, 1]) * n_).astype(int), 0, n_ - 1), np.clip((uv[:, 0] * n_).astype(int), 0, n_ - 1)] <= 64)
    out = (b.normals(b.p)[a["tie"].astype(int)] * share[..., None]).sum(1); _, one = np.unique(np.round(P, 5), axis=0, return_inverse=True); one = one.reshape(-1); told = []; hem = np.zeros(one.max() + 1, bool)
    for k in [k for k in a if k.startswith("index")]:
        T = a[k].astype(int); t = one[T]; e = np.sort(np.stack([t, np.roll(t, -1, 1)], 2).reshape(-1, 2), 1); _, inv, n = np.unique(e, axis=0, return_inverse=True, return_counts=True); rim = np.unique(e[n[inv.reshape(-1)] == 1])
        fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12); way = (fn * out[T].mean(1)).sum(1); way *= np.sign(np.median(way))
        # collars, hoods and ties are thick for good
        inward = (way < .3) & np.isin(t, rim).any(1) & (P[T].max(1)[:, 1] < b.joints[26, 1] - .15) & plain(T); told.append(int(inward.sum())); a[k] = a[k][~inward]
        if k == "index":
            hem[np.unique(t[inward])] = True
    T = one[a["index"].astype(int)]; e = np.unique(np.sort(np.stack([T, np.roll(T, -1, 1)], 2).reshape(-1, 2), 1), axis=0); m = one.max() + 1; e = e[e[:, 0] != e[:, 1]]; deg = np.maximum(np.bincount(e.ravel(), minlength=m), 1)
    used = np.zeros(m, bool); used[T] = True; first = np.zeros(m, int); first[one[::-1]] = np.arange(len(one))[::-1]; moved = 0
    mean = lambda x: (np.stack([np.bincount(e[:, 0], x[e[:, 1], c], m) + np.bincount(e[:, 1], x[e[:, 0], c], m) for c in range(3)], 1)) / deg[:, None]
    for fit_, w in (("f", 2), ("m", 8), ("g", 6), ("b", 14)):  # each body has its own cut
        if "fit_" + fit_ not in a:
            continue
        c = compose.Body(compose.cast()[w]["appearance"]); X = np.asarray(compose.garment_points(a, h, fit_, c.p))[first]; start = X.copy(); band = used & (deg > 2) & (cKDTree(X[hem & used]).query(X)[0] < .05) & (X[:, 1] < c.joints[26, 1] - .15)
        for _ in range(12):
            fn = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); n = np.stack([np.bincount(T.ravel(), np.repeat(fn[:, c_], 3), m) for c_ in range(3)], 1); n = n + mean(n) * deg[:, None]; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            off = ((mean(X) - X) * n).sum(1); far = band & (np.abs(off) > .0035); X[far] += n[far] * (off[far] - np.sign(off[far]) * .0025)[:, None] * .6
        move = X - start; l = np.linalg.norm(move, axis=1, keepdims=True); move *= np.minimum(1, .018 / np.maximum(l, 1e-9)); moved = max(moved, int((l > .001).sum())); a["fit_" + fit_] = np.clip(a["fit_" + fit_].astype(int) + np.round(move[one] / h["step"]).astype(int), -32767, 32767).astype("i2")
    # the picture is laid on those points anew, as it runs over the cloth round them
    T = a["index"].astype(int); m = len(one); e = np.unique(np.sort(np.stack([T, np.roll(T, -1, 1)], 2).reshape(-1, 2), 1), axis=0); near = [[] for _ in range(m)]; uv = a["uv"].astype(float) / 65535; X = np.asarray(compose.garment_points(a, h, fit, b.p)); laid = 0
    for i, j in e:
        near[i].append(j); near[j].append(i)
    close = np.zeros(m, bool); close[np.unique(T)] = True; close &= cKDTree(P[hem[one]]).query(P)[0] < .05
    for i in np.flatnonzero(close):
        r = {j for k in near[i] for j in [k, *near[k], *(q for o in near[k] for q in near[o])]} - {i}; r = np.array(sorted(r))
        if len(r) < 8:
            continue
        d = X[r] - X[i]; w = np.exp(-(np.linalg.norm(d, axis=1) / .06) ** 2); _, _, V = np.linalg.svd(d - d.mean(0), full_matrices=False); A = np.concatenate([d @ V[:2].T, np.ones((len(r), 1))], 1); y = uv[r]
        for _ in range(4):  # those that lie wrong themselves have no say
            q = np.linalg.lstsq(A * w[:, None], y * w[:, None], rcond=None)[0]; miss = np.linalg.norm(A @ q - y, axis=1) * h["metres"]; w = w / (1 + (miss / .004) ** 2)
        if np.linalg.norm(q[2] - uv[i]) * h["metres"] > .007 and (miss < .005).mean() > .6:
            a["uv"] = np.array(a["uv"]); a["uv"][i] = np.clip(np.round(q[2] * 65535), 0, 65535); laid += 1
    h.pop("arrays"); pack.write(f, a, unlined=True, **h); print(name, "faces of turned hems taken away, by level:", told, "points put back:", moved, "laid anew:", laid)


if __name__ == "__main__":
    for f in [os.path.join(paths.PEOPLE, "outfits", n + ".people") for n in sys.argv[1:]] or sorted(glob.glob(os.path.join(paths.PEOPLE, "outfits", "*.people"))):
        unlined(f)
