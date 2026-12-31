"""mended.py [garment ...] : lays cloth anew where a garment was crumpled into itself when it was sewn. PLACES tells where, on the grown man who tries it on: a middle and how far round it, metres. The points in there go where the cloth round them leads
them, as evenly as it can (biharmonic, weighed by the pattern the garment was cut from), in every cut alike. Then the two layers of that piece, two pieces of the pattern, are parted there: APART between them, the one that looks out outside. The folds drawn in its pictures there are smoothed too. Runs once for a place (`mended` in the head)."""
import os
import sys

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

import compose
import outside
import pack
import paths
import pressed

PLACES = dict(hoodie=[(.112, 1.380, .045, .065), (-.112, 1.383, .045, .065)])
APART, TENSE = .003, .15  # metres between two layers; how much of a stretched skin it is beside a bent one: without it, it bulges


def parted(q, t, a, T, soft):
    """moves points q (welded; faces t of one piece, T the same by corners) until its two layers lie one over the other and not through each other; soft: how much each may move, for beyond the place that was laid anew they lie well"""
    n = len(q); near = sp.coo_matrix((np.ones(6 * len(t)), (np.r_[t[:, 0], t[:, 1], t[:, 2], t[:, 1], t[:, 2], t[:, 0]], np.r_[t[:, 1], t[:, 2], t[:, 0], t[:, 0], t[:, 1], t[:, 2]])), (n, n)).tocsr(); near.data[:] = 1; many = np.maximum(np.asarray(near.sum(1)).ravel(), 1)[:, None]
    flat = np.unique(a["uv"].astype(int), axis=0, return_inverse=True)[1].reshape(-1)[T]; m = flat.max() + 1; isle = connected_components(sp.coo_matrix((np.ones(2 * len(flat)), np.concatenate([flat[:, :2], flat[:, 1:]]).T), (m, m)), False)[1][flat[:, 0]]; two = np.argsort(-np.bincount(isle))[:2]; on = [np.isin(np.arange(n), t[isle == k]) for k in two]; seam = np.flatnonzero(on[0] & on[1]); on = [np.flatnonzero(x & ~(on[0] & on[1])) for x in on]; start = q.copy(); left = []
    for _ in range(30):
        N = np.zeros((n, 3)); f = np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]); [np.add.at(N, t[:, k], f) for k in range(3)]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); room = np.minimum(APART, .3 * cKDTree(q[seam]).query(q)[0]); go = np.zeros((n, 3)); bad = 0
        for x, y in ((0, 1), (1, 0)):
            d, i = cKDTree(q[on[y]]).query(q[on[x]]); j = on[y][i]; apart = ((q[on[x]] - q[j]) * N[on[x]]).sum(1); facing = (N[on[x]] * N[j]).sum(1) < -.3; need = np.where(facing & (d < .02), np.maximum(0, room[on[x]] - apart), 0); go[on[x]] += N[on[x]] * need[:, None] * .5; bad += int((need > .001).sum())
        left.append(bad); go = .5 * go + .5 * (near @ go) / many; q = q + go * soft[:, None]; go = q - start
    return q, f"{left[0]} -> {left[-1]} points through the other layer"


def main(name):
    f = os.path.join(paths.PEOPLE, "outfits", name); h, a = pack.read(f + ".people"); a = dict(a); T = a["index"].astype(int); told = []
    if h.get("mended") == len(PLACES[name]):
        return print(f"{name:14} is mended")
    P = np.asarray(compose.garment_points(a, h, "m", outside.body(12)[0]), float); one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); n = one.max() + 1; t = one[T]; ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2]); t, flat = t[ok], (a["uv"].astype(float) / 65535)[T[ok]]; Q = np.zeros((n, 3)); Q[one] = P
    piece = connected_components(sp.coo_matrix((np.ones(2 * len(t)), np.concatenate([t[:, :2], t[:, 1:]]).T), (n, n)), False)[1]; large = np.argsort(-np.bincount(piece[t[:, 0]]))[:2]; of = np.array([np.bincount(piece[np.linalg.norm(Q - c[:3], axis=1) < c[3]], minlength=piece.max() + 1)[large].argmax() for c in PLACES[name]])
    inside = np.zeros(n, bool)
    for c, k in zip(PLACES[name], of):
        inside |= (np.linalg.norm(Q - c[:3], axis=1) < c[3]) & (piece == large[1 if name == "hoodie" else k])
    soft = np.max([np.clip((1.45 - np.linalg.norm(Q - c[:3], axis=1) / c[3]) / .45, 0, 1) for c in PLACES[name]], 0); A, d = pressed.even(n, t, flat); L = sp.diags(d) - A; L = sp.diags(1 / d) @ L; B = (L @ L + TENSE * L).tocsr(); i, o = np.flatnonzero(inside), np.flatnonzero(~inside & (d > 1e-6))
    for fit, who in outside.WEARERS.items():
        if "fit_" + fit in a:
            p = np.asarray(compose.garment_points(a, h, fit, outside.body(who[len(who) // 2])[0]), float); q = np.zeros((n, 3)); q[one] = p; new = spsolve(B[i][:, i].tocsc(), -(B[i][:, o] @ q[o])); go = np.zeros((n, 3)); go[i] = new - q[i]; hood = piece[t[:, 0]] == large[1]; new, said = parted(q + go, t[hood], a, T[ok][hood], soft); go = new - q;  a["fit_" + fit] = np.round((a["fit_" + fit] * h["step"] + go[one]) / h["step"]).astype(a["fit_" + fit].dtype); told.append(f"{fit} by up to {np.linalg.norm(go, axis=1).max() * 1000:.0f} mm, {said}")
    for kind in ("_fold", "_info"):  # what was drawn there
        I = cv2.imread(f + kind + ".png", -1); s = len(I); m = np.zeros((s, s), "u1"); uv = a["uv"] / 65535. * s; uv[:, 1] = s - uv[:, 1]
        for q in uv[T[inside[one[T]].any(1)]]:
            cv2.fillConvexPoly(m, np.round(q * 16).astype("i4"), 255, cv2.LINE_8, 4)
        soft = cv2.GaussianBlur(cv2.dilate(m, np.ones((5, 5), "u1")).astype("f4") / 255, (0, 0), s / 340)[..., None]; far = cv2.GaussianBlur(I.astype("f4"), (0, 0), s / 60); far[..., 1:3 if kind == "_fold" else 1] = 127.5 if kind == "_fold" else far[..., 1:1]; J = I * (1 - soft) + far * soft; keep = [3] if kind == "_fold" else [0, 1]
        for c in keep:
            if c < I.shape[2]:
                J[..., c] = I[..., c]
        cv2.imwrite(f + kind + ".png", np.round(np.clip(J, 0, 255)).astype("u1"))
    h.pop("arrays"); h["mended"] = len(PLACES[name]); pack.write(f + ".people", a, **h); print(f"{name:14} {inside.sum()} points laid anew:", *told, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or PLACES:
        main(name)
