"""yoke.py [garment ...] : the shirt within a jacket is only a front: its edge ends on top of the shoulder, some millimetres beneath the jacket, and past the collar one looked over it into nothing. Here a strip of the same cloth goes
on from that edge over the shoulder, WIDE metres to the back, OFF metres off the skin of whoever wears it. New points are tied to the skin beneath them, so they fit every body. Once a file (`yoke`). After it: outside.py, veil.py, and doit for the levels."""
import os
import sys

import igl
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import compose
import outside
import pack
import paths

NAMES, WIDE, ROWS, OFF = ("blazer", "blazer_fitted", "coat"), .045, 4, .004


def skin(b):
    q = b.c["body_quads"].astype(int); F = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]; p = b.p; c = np.cross(p[F[:, 1]] - p[F[:, 0]], p[F[:, 2]] - p[F[:, 0]]); N = np.zeros_like(p); np.add.at(N, F.reshape(-1), np.repeat(c, 3, 0)); return F, p, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def main(name):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a); T = a["index"].astype(int)
    if h.get("yoke"):
        return
    fits = [k for k in "mfgb" if "fit_" + k in a]; bodies = {k: outside.body(outside.WEARERS[k][len(outside.WEARERS[k]) // 2])[0] for k in fits}; b = bodies[fits[0]]; P = np.asarray(compose.garment_points(a, h, fits[0], b), float); J = b.joints[26]; S = b.joints[43][1] / .84
    one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); n = one.max() + 1; Q = np.zeros((n, 3)); Q[one] = P; t = one[T]; piece = connected_components(sp.coo_matrix((np.ones(2 * len(t)), np.concatenate([t[:, :2], t[:, 1:]]).T), (n, n)), False)[1][t[:, 0]]; front = np.flatnonzero(piece == np.bincount(piece[a["layer"][T].min(1) > 0]).argmax())
    e = np.concatenate([T[front][:, [0, 1]], T[front][:, [1, 2]], T[front][:, [2, 0]]]); third = np.concatenate([T[front][:, 2], T[front][:, 0], T[front][:, 1]]); w = np.sort(one[e], 1); _, inv, many = np.unique(w[:, 0] * n + w[:, 1], return_inverse=True, return_counts=True); free = many[inv.reshape(-1)] == 1; e, third = e[free], third[free]; M = P[e].mean(1)
    top = (M[:, 1] > J[1] - .085 * S) & (np.abs(M[:, 0]) > .050 * S) & (np.abs(M[:, 0]) < .125 * S) & (M[:, 2] < J[2] + .050 * S); e, third = e[top], third[top]; F, p, N = skin(b); ids, at = np.unique(one[e], return_inverse=True); at = at.reshape(-1, 2); own = np.zeros(len(ids), int); own[at] = e; inner = np.zeros(len(ids), int); inner[at] = third[:, None]
    # row after row: a step to the back along the skin, then down on it
    X = Q[ids].copy(); rows = []
    for _ in range(ROWS):
        _, i, c = igl.point_mesh_squared_distance(X, p, F); bar = igl.barycentric_coordinates(np.asarray(c), p[F[i, 0]], p[F[i, 1]], p[F[i, 2]]); m = (N[F[i]] * bar[..., None]).sum(1); m /= np.linalg.norm(m, axis=1, keepdims=True); go = np.array([0., 0., -1.]) - m * -m[:, 2:3]; go /= np.maximum(np.linalg.norm(go, axis=1, keepdims=True), 1e-9); X = np.asarray(c) + go * WIDE * S / ROWS
        _, i, c = igl.point_mesh_squared_distance(X, p, F); bar = np.clip(igl.barycentric_coordinates(np.asarray(c), p[F[i, 0]], p[F[i, 1]], p[F[i, 2]]), 0, 1); rows.append((F[i], bar / bar.sum(1, keepdims=True))); X = np.asarray(c)
    first, k = len(P), len(ids); tie = np.concatenate([r[0] for r in rows]); share = np.concatenate([r[1] for r in rows]); near = np.tile(own, ROWS); full = np.round(share * 65535).astype(int); full[:, 0] += 65535 - full.sum(1); a["tie"] = np.concatenate([a["tie"], np.c_[tie, tie[:, 0]].astype("u2")]); a["tie_share"] = np.concatenate([a["tie_share"], np.c_[full, np.zeros(len(full), int)].astype("u2")])
    uv = a["uv"].astype(float); long_ = np.maximum(np.linalg.norm(P[inner] - P[own], axis=1), 1e-4); a["uv"] = np.concatenate([a["uv"]] + [np.clip(np.round(uv[own] + (uv[inner] - uv[own]) * np.minimum(1, (r + 1) * WIDE * S / ROWS / long_)[:, None] * .9), 0, 65535).astype("u2") for r in range(ROWS)])  # the weave goes back into the front as it came: its colour is there
    a["layer"] = np.concatenate([a["layer"], a["layer"][near]]); outer = np.flatnonzero(piece == np.bincount(piece[a["layer"][T].max(1) == 0]).argmax()); over = np.unique(T[outer]); at_ = (p[tie] * share[..., None]).sum(1); above = over[cKDTree(P[over]).query(at_)[1]]
    for key in ("bones", "shares"):  # it moves as the jacket above it moves, not as the front it goes on from: with a raised shoulder it came out of the jacket
        a[key] = np.concatenate([a[key], a[key][above]])
    for fit in fits:
        a["fit_" + fit] = np.concatenate([a["fit_" + fit], np.zeros((len(tie), 3), a["fit_" + fit].dtype)]); base = np.asarray(compose.garment_points(a, h, fit, bodies[fit]), float)[first:]; _, q, m = skin(bodies[fit]); m = (m[tie] * share[..., None]).sum(1); m /= np.linalg.norm(m, axis=1, keepdims=True); off = ((q[tie] * share[..., None]).sum(1) + m * OFF - base) / h["step"]; a["fit_" + fit][first:] = np.clip(np.round(off), -32767, 32767).astype(a["fit_" + fit].dtype); told = np.abs(off).max()
    line = lambda r: first + (r - 1) * k + at if r else e; new = []
    for r in range(ROWS):
        u, v = line(r), line(r + 1); new += [np.stack([u[:, 1], u[:, 0], v[:, 0]], 1), np.stack([u[:, 1], v[:, 0], v[:, 1]], 1)]
    a["index"] = np.concatenate([T, *new]).astype(a["index"].dtype); h.pop("arrays"); h["yoke"] = 1; pack.write(f, a, **h); print(f"{name:14} {len(e)} edges at the shoulders go on: {len(tie)} points, {sum(map(len, new))} faces; largest offset {told * h['step'] * 1000:.0f} mm", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or NAMES:
        main(name)
