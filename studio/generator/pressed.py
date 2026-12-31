"""pressed.py [garment ...] : irons a garment. Where a garment of one layer is folded sharper than SHARP as it hangs on somebody who stands, it was crumpled when it was sewn (at necklines, under arms, beside seams): just there it is made even, thread by
thread, until it is not. An edge is evened along itself, and no point goes further than FAR.
Its pictures as well: where the drawn folds (_fold) lean further than LEAN they are crumples too, and what is round them goes on over them, in the shade (_info) likewise. Necklines, hems and cuffs are made to run evenly, once (`pressed` in the head). Not for what is folded on purpose: collars, plackets, lapels, hoods. May run again: what is smooth stays. outside.py after it."""
import os
import sys

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import compose
import outside
import pack
import paths

SHARP, FAR, LEAN, CORNER, FRONT = 60., .015, .60, 40., 35.; FOLDED = ("blazer", "blazer_fitted", "coat", "denim_jacket", "hoodie", "polo", "shirt", "shirt_fitted", "shirt_short", "track_jacket")


def even(n, t, uv):
    """What lies round each point, weighed by the pattern the garment was cut from (cotangents of its flat triangles): made even with these, cloth keeps its threads, seams and prints straight. uv: the three flat corners of every triangle."""
    I, J, W = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, v = uv[:, a] - uv[:, c], uv[:, b] - uv[:, c]; area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]); w = np.clip((u * v).sum(1) / np.maximum(area, 1e-12), .05, 4); I += [t[:, a], t[:, b]]; J += [t[:, b], t[:, a]]; W += [w, w]
    A = sp.coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), (n, n)).tocsr(); return A, np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)


def along(n, rim, flat):
    """The same along an open edge: each point between its two neighbours, by how far they are in the pattern."""
    w = 1 / np.maximum(flat, 1e-6); A = sp.coo_matrix((np.r_[w, w], (np.r_[rim[:, 0], rim[:, 1]], np.r_[rim[:, 1], rim[:, 0]])), (n, n)).tocsr(); return A, np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)


def main(name):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a); T = a["index"].astype(int); told = []; changed = False; done = h.get("pressed", "")
    for fit, who in outside.WEARERS.items():
        if "fit_" + fit not in a:
            continue
        P = np.asarray(compose.garment_points(a, h, fit, outside.body(who[len(who) // 2])[0]), float); one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); n = one.max() + 1; Q = np.zeros((n, 3)); Q[one] = P; start = Q.copy(); t = one[T]; ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2]); t, flat = t[ok], (a["uv"].astype(float) / 65535)[T[ok]]
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); of = np.tile(np.arange(len(t)), 3); key = e[:, 0] * n + e[:, 1]; o = np.argsort(key, kind="stable"); two = np.flatnonzero(key[o][1:] == key[o][:-1]); f1, f2, E = of[o[two]], of[o[two + 1]], e[o[two]]; u, c = np.unique(key, return_counts=True); rim = np.stack([u[c == 1] // n, u[c == 1] % n], 1); lone = o[np.searchsorted(key[o], u[c == 1])]; long_ = np.linalg.norm(flat[of[lone], lone // len(t)] - flat[of[lone], (lone // len(t) + 1) % 3], axis=1); on = np.zeros(n, bool); on[rim] = True
        A, d = even(n, t, flat); near = (A > 0).astype(float); R, r = along(n, rim, long_) if len(rim) else (A, d); many = []
        for turn in range(80):
            N = np.cross(Q[t[:, 1]] - Q[t[:, 0]], Q[t[:, 2]] - Q[t[:, 0]]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); bad = (N[f1] * N[f2]).sum(1) < np.cos(np.radians(SHARP)); many.append(int(bad.sum()))
            if not bad.any():
                break
            w = np.zeros(n); w[E[bad]] = 1; w = np.maximum(w, .5 * ((near @ w) > 0)); mean = np.where(on[:, None], (R @ Q) / r[:, None], (A @ Q) / d[:, None]); Q += (.5 * w)[:, None] * (mean - Q); go = Q - start; l = np.linalg.norm(go, axis=1); Q = start + go * np.minimum(1, FAR / np.maximum(l, 1e-9))[:, None]
        jag = 0.
        if len(rim) and done != "neck 3":  # necklines, hems and cuffs run evenly (Taubin: they do not get shorter by it); a corner that is one over CORNER along the edge stays; the cloth beside goes along by half
            high = (Q[:, 1] > Q[:, 1].max() - .16) & (np.abs(Q[:, 0]) < .14); ways = np.bincount(rim.ravel(), minlength=n); line = (ways == 2) & (high | (done == "")) | high & on; far = Q.copy(); K = (R.multiply(1 / r[:, None])).tocsr()
            for _ in range(6):
                far = np.where(line[:, None], K @ far, far)
            nb = R.indices[np.repeat(R.indptr[:-1], 1)[line]], R.indices[(R.indptr[:-1] + 1)[line]]; d1, d2 = far[line] - far[nb[0]], far[nb[1]] - far[line]; turn = np.zeros(n); turn[line] = np.degrees(np.arccos(np.clip((d1 * d2).sum(1) / np.maximum(np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1), 1e-12), -1, 1))); held = ~line | (turn > CORNER) & ~(high & ((np.abs(Q[:, 0]) > .03) | (Q[:, 2] < Q[high & on, 2].mean())));  # of a neckline only the point of its V, in front, is a corner
            held |= ((R > 0) @ held.astype(float)) > 0; X = Q.copy()
            for _ in range(10 if done == "" else 30):
                for k in (.5, -.52):
                    X = np.where(held[:, None], X, X + k * (K @ X - X))
            D = X - Q
            l = np.linalg.norm(D, axis=1); D *= np.minimum(1, .008 / np.maximum(l, 1e-9))[:, None]; jag = np.linalg.norm(D, axis=1).max() * 1000; beside = (near @ D) / np.maximum(near @ on.astype(float), 1)[:, None] * .5; Q = Q + np.where(on[:, None], D, beside)
        go = Q - start; go[np.linalg.norm(go, axis=1) < h["step"] / 2] = 0; told.append(f"{fit} {many[0]} -> {many[-1]} ({np.linalg.norm(go, axis=1).max() * 1000:.0f} mm, {(np.linalg.norm(go, axis=1) > .001).sum()} points; edge {jag:.0f} mm)")
        if go.any():
            changed = True; a["fit_" + fit] = np.round((a["fit_" + fit] * h["step"] + go[one]) / h["step"]).astype(a["fit_" + fit].dtype)
    print(f"{name:14}", *told, sep="  ", flush=True)
    if changed:
        h.pop("arrays"); h["pressed"] = "neck 3"; pack.write(f, a, **h)



def front(name):
    """The front of the shirt within a jacket was crumpled between neck and jacket when it was sewn: that piece alone is ironed, beside the collar, by its pattern; jacket, collar and tie stay. Once a file (`ironed`)."""
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a); T = a["index"].astype(int); told = []
    if h.get("ironed") or "layer" not in a:
        return
    for fit, who in outside.WEARERS.items():
        if "fit_" + fit not in a:
            continue
        b = outside.body(who[len(who) // 2])[0]; P = np.asarray(compose.garment_points(a, h, fit, b), float); one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); n = one.max() + 1; Q = np.zeros((n, 3)); Q[one] = P; start = Q.copy(); t = one[T]; ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        piece = connected_components(sp.coo_matrix((np.ones(2 * len(t)), np.concatenate([t[:, :2], t[:, 1:]]).T), (n, n)), False)[1][t[:, 0]]; many = np.bincount(piece[ok & (a["layer"][T].min(1) > 0)]); ok &= piece == many.argmax(); flat = (a["uv"].astype(float) / 65535)[T[ok]]; t = t[ok]; neck = b.joints[26]; S = b.joints[43][1] / .84
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); of = np.tile(np.arange(len(t)), 3); key = e[:, 0] * n + e[:, 1]; o = np.argsort(key, kind="stable"); two = np.flatnonzero(key[o][1:] == key[o][:-1]); f1, f2, E = of[o[two]], of[o[two + 1]], e[o[two]]; u, c = np.unique(key, return_counts=True); on = np.zeros(n, bool); on[np.stack([u[c == 1] // n, u[c == 1] % n], 1)] = True
        A, d = even(n, t, flat); near = (A > 0).astype(float); mine = np.zeros(n, bool); mine[t] = True; side = mine & (Q[:, 1] > neck[1] - .10 * S) & (np.abs(Q[:, 0]) > .035 * S); count = []
        for turn in range(200):
            N = np.cross(Q[t[:, 1]] - Q[t[:, 0]], Q[t[:, 2]] - Q[t[:, 0]]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); bad = ((N[f1] * N[f2]).sum(1) < np.cos(np.radians(FRONT))) & side[E].all(1); count.append(int(bad.sum()))
            if not bad.any():
                break
            w = np.zeros(n); w[E[bad]] = 1; w = np.maximum(w, .5 * ((near @ w) > 0)) * side * ~on; mean = (A @ Q) / d[:, None]; Q += (.5 * w)[:, None] * (np.where(mine[:, None], mean, Q) - Q); go = Q - start; l = np.linalg.norm(go, axis=1); Q = start + go * np.minimum(1, .010 / np.maximum(l, 1e-9))[:, None]
        go = Q - start; told.append(f"{fit} {count[0]} -> {count[-1]} ({np.linalg.norm(go, axis=1).max() * 1000:.0f} mm, {(np.linalg.norm(go, axis=1) > .001).sum()} points)"); a["fit_" + fit] = np.round((a["fit_" + fit] * h["step"] + go[one]) / h["step"]).astype(a["fit_" + fit].dtype)
    h.pop("arrays"); h["ironed"] = 1; pack.write(f, a, **h); print(f"{name:14} folds over {FRONT:.0f} degrees in the shirt's front:", *told, sep="  ", flush=True)


def pictures(name):
    f = os.path.join(paths.PEOPLE, "outfits", name); fold, info = cv2.imread(f + "_fold.png", -1), cv2.imread(f + "_info.png", -1); n = fold[..., :3].astype("f4") / 127.5 - 1; knob = fold[..., 0] < 64; bad = (np.hypot(n[..., 1], n[..., 2]) > LEAN) & ~knob; k = max(3, len(fold) // 340)
    wide = cv2.dilate(bad.astype("u1"), np.ones((k, k), "u1")).astype(bool) & ~knob; w = (~wide & ~knob).astype("f4"); blur = lambda x: cv2.GaussianBlur(x, (0, 0), 2.2 * k); there = blur(w); soft = np.clip(cv2.GaussianBlur(wide.astype("f4"), (0, 0), .5 * k) * 1.6, 0, 1); soft[knob | (there < .02)] = 0
    for c in range(3):
        n[..., c] = n[..., c] * (1 - soft) + blur(n[..., c] * w) / np.maximum(there, .02) * soft
    big = soft if info.shape == fold.shape[:2] + info.shape[2:] else cv2.resize(soft, info.shape[1::-1]); wi = cv2.resize(w, info.shape[1::-1]); shade = info[..., 2].astype("f4"); kb = 2.2 * k * info.shape[0] / len(fold); info[..., 2] = np.round(shade * (1 - big) + cv2.GaussianBlur(shade * wi, (0, 0), kb) / np.maximum(cv2.GaussianBlur(wi, (0, 0), kb), .02) * big)
    l = np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6); out = fold.copy(); m = soft > 0; out[..., :3][m] = np.round((n / l * 127.5 + 127.5)[m]); cv2.imwrite(f + "_fold.png", out); cv2.imwrite(f + "_info.png", info); print(f"{name:14} crumples drawn on {bad.mean() * 100:.1f} % of the cloth", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or [n[:-7] for n in sorted(os.listdir(os.path.join(paths.PEOPLE, "outfits"))) if n.endswith(".people")]:
        if name not in FOLDED and pack.read(os.path.join(paths.PEOPLE, "outfits", name + ".people"))[0]["slot"] in ("top", "bottom", "full"):
            main(name); pictures(name)
        elif name in ("blazer", "blazer_fitted", "coat"):
            front(name)
