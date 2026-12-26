"""Carries the heads found by fit_people.py over to the scan's points: every face is a whole person's, so that all its proportions belong together.

The head model (HIFI3D++) is met once by the scan's skin; then a person's head, laid on the skull, says where each point goes.
Balls, lids, lashes, teeth and gums follow what is round them. Kept in <cache>/faces.npz; build_faces.py and photo_skin.py read it."""
import functools
import json
import os

import numpy as np
import scipy.io
from numba import njit, prange
from scipy.interpolate import RBFInterpolator
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree

import ict
import paths

HOME = os.path.join(paths.CACHE, "free", "ffhquv"); KEEP = os.path.join(paths.CACHE, "faces.npz"); UNIT = 9.95
EYES = {1: np.array([3.095, 3.62, 8.1]), -1: np.array([-3.095, 3.62, 8.1])}


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def vertex_normals(p, t):
    f = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]); n = np.zeros_like(p)
    for i in range(3):
        np.add.at(n, t[:, i], f)
    return unit(n), unit(f)


@functools.lru_cache(None)
def model():
    m = scipy.io.loadmat(os.path.join(HOME, "topo.mat"), variable_names=["meanshape", "keypoints", "head_tri", "head_tri_vt", "tri", "tri_vt", "vt_list"])
    p = m["meanshape"].reshape(-1, 3).astype(float); return dict(p=(p - p.mean(0)) * UNIT, key=m["keypoints"][0].astype(int) - 1, tri=m["head_tri"].astype(int) - 1, tri_vt=m["head_tri_vt"].astype(int) - 1, vt=m["vt_list"].astype(float))


@functools.lru_cache(None)
def skin():
    """The scan's face skin: its points, triangles and who neighbours whom."""
    d = ict.load(); q = d["fv"][d["material"] == "M_Face"].astype(int); t = np.concatenate([q[:, :3], q[:, [0, 2, 3]]]); t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    n = len(d["p"]); e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]); e = e[e[:, 0] != e[:, 1]]; A = coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); A.data[:] = 1
    return np.unique(q), t, diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


@njit(parallel=True, cache=True)
def nearest(q, nq, p, tri, nf, cand):
    """Nearest place of the surface that faces the same way: triangle, shares, distance."""
    who = np.zeros(len(q), np.int64); share = np.zeros((len(q), 3)); far = np.full(len(q), 1e9)
    for i in prange(len(q)):
        for c in cand[i]:
            if (nf[c] * nq[i]).sum() < .35:
                continue
            a, b, d = p[tri[c, 0]], p[tri[c, 1]], p[tri[c, 2]]; u, v, w = b - a, d - a, q[i] - a; uu, uv, vv, wu, wv = (u * u).sum(), (u * v).sum(), (v * v).sum(), (w * u).sum(), (w * v).sum(); z = uu * vv - uv * uv + 1e-14
            s, r = (vv * wu - uv * wv) / z, (uu * wv - uv * wu) / z; s = min(max(s, 0.), 1.); r = min(max(r, 0.), 1.)
            if s + r > 1:
                k = s + r; s /= k; r /= k
            e = ((a + u * s + v * r - q[i]) ** 2).sum()
            if e < far[i]:
                far[i] = e; who[i] = c; share[i, 0] = 1 - s - r; share[i, 1] = s; share[i, 2] = r
    return who, share, np.sqrt(far)


@njit(parallel=True, cache=True)
def shut_in(q, n, p, tri, reach):
    """Whether a point looks at its own skin close by: inside a nostril or behind the lips."""
    out = np.zeros(len(q), np.bool_)
    for i in prange(len(q)):
        for c in range(len(tri)):
            a = p[tri[c, 0]]; e1 = p[tri[c, 1]] - a; e2 = p[tri[c, 2]] - a; h = np.cross(n[i], e2); det = (e1 * h).sum()
            if abs(det) < 1e-12:
                continue
            s = q[i] + n[i] * .03 - a; u = (s * h).sum() / det
            if u < 0 or u > 1:
                continue
            g = np.cross(s, e1); v = (n[i] * g).sum() / det
            if v < 0 or u + v > 1:
                continue
            t = (e2 * g).sum() / det
            if 0 < t < reach:
                out[i] = True; break
    return out


def on_surface(q, nq, p, tri):
    _, nf = vertex_normals(p, tri); _, c = cKDTree(p[tri].mean(1)).query(q, k=40); return nearest(q, nq, p, tri, nf, c)


def similar(a, b, w, turn=True):
    """Scale, turn and shift that lay a on b."""
    w = w / w.sum(); ca, cb = w @ a, w @ b; X, Y = a - ca, b - cb
    if turn:
        u, s, vt = np.linalg.svd((X * w[:, None]).T @ Y); f = np.array([1, 1, np.sign(np.linalg.det(u @ vt))]); R = (u * f) @ vt; k = (s * f).sum() / (w @ (X ** 2).sum(1))
    else:
        R = np.eye(3); k = (w @ (X * Y).sum(1)) / (w @ (X ** 2).sum(1))
    return k, R, cb - k * ca @ R


@functools.lru_cache(None)
def meet():
    """Where each point of the scan's skin lies on the head model: triangle, shares, and how surely."""
    d = ict.load(); P = d["p"].astype(float); m = model(); use, T, A = skin(); at = np.array(json.load(open(os.path.join(paths.ICT, "vertex_indices.json")))["idx_to_landmark_verts"]); inner = np.arange(17, 68)
    k, R, t = similar(m["p"][m["key"]][inner], P[at][inner], np.ones(51)); H = k * m["p"] @ R + t
    S = P + RBFInterpolator(P[at][inner], H[m["key"]][inner] - P[at][inner], kernel="thin_plate_spline", smoothing=.02)(P)
    for wide in (2.6, 2.0, 1.5, 1.1, .8, .6, .5):
        n, _ = vertex_normals(S, T); w, sh, far = on_surface(S[use], n[use], H, m["tri"]); goal = (H[m["tri"][w]] * sh[..., None]).sum(1); good = far < (1.2 if wide > 1 else .6); off = goal - S[use]
        g = np.flatnonzero(good); q, j = cKDTree(S[use][g]).query(S[use], k=30); e = np.exp(-(q / wide) ** 2); mv = (off[g][j] * e[..., None]).sum(1) / (e.sum(1, keepdims=True) + .05); S[use] += mv
        lm = H[m["key"]][inner] - S[at][inner]; S[use] += RBFInterpolator(S[at][inner], lm, kernel="gaussian", epsilon=1 / 1.2, smoothing=.05)(S[use]) * .8
    n, _ = vertex_normals(S, T); w, sh, far = on_surface(S[use], n[use], H, m["tri"]); sure = step(.22, .06, far); n0, _ = vertex_normals(P, T); x, y, z = P[use].T
    some = np.flatnonzero((np.abs(x) < 3.4) & (y < 1.2) & (y > -5) & (z > 7.5)); tt = T[(np.abs(P[T[:, 0], 0]) < 3.6) & (P[T[:, 0], 1] < 1.8) & (P[T[:, 0], 1] > -5.5) & (P[T[:, 0], 2] > 7)]; inside_ = some[shut_in(P[use[some]], n0[use[some]], P, tt, 1.6)]; sure[inside_] = 0; print("shut in", (sure == 0).sum()); print("skin met", np.percentile(far, [50, 90, 97]).round(3), "marks", np.linalg.norm(H[m["key"]][inner] - S[at][inner], axis=1).mean().round(3))
    _, j = cKDTree(S[use]).query(H[m["key"]], k=6); q = np.linalg.norm(S[use][j] - H[m["key"]][:, None], axis=2); e = 1 / (q + .02) ** 2; back = (P[use][j] * e[..., None]).sum(1) / e.sum(1, keepdims=True)
    shut = np.zeros(len(P), bool); shut[use[inside_]] = True
    for _ in range(12):  # and the far end of each nostril, which looks at nothing
        more = np.flatnonzero((A @ (shut & (np.abs(P[:, 0]) < 1.7) & (P[:, 1] > .0) & (P[:, 1] < 2.5)).astype(float) > 0) & ~shut & (P[:, 1] > .1)); shut[more] = True
    return dict(shut=shut, laid_back=back, use=use, tri=w, share=sh, sure=sure, H=H, laid=S, k=k, R=R, t=t)


def spread(x, sure, rounds, A, use):
    """Lets unsure points take what their neighbours have, and evens the rest a little."""
    n = A.shape[0]; X = np.zeros((n, 3)); W = np.zeros(n); X[use] = x * sure[:, None]; W[use] = sure
    V, Z = X.copy(), W.copy()
    for _ in range(60):
        V, Z = A @ V * .98 + X * .5, A @ Z * .98 + W * .5
    fill = V / np.maximum(Z, 1e-9)[:, None]; Y = np.zeros((n, 3)); Y[use] = x * sure[:, None] + fill[use] * (1 - sure[:, None])
    for _ in range(rounds):
        Y = Y * .4 + (A @ Y) * .6
    return Y


def carry(points):
    """Moves of all scan points that turn the plain head into this one. points: the head model's, its own unit."""
    d = ict.load(); P = d["p"].astype(float); m = model(); f = meet(); use, T, A = skin(); H = f["H"]; Q = f["k"] * (points * UNIT) @ f["R"] + f["t"]
    # laid on the skull: temples, ears and the upper forehead say size and place
    h = H; w = np.exp(-(((np.abs(h[:, 0]) - 7.4) / 1.2) ** 2 + ((h[:, 1] - 2.5) / 3) ** 2 + ((h[:, 2] - 3) / 3) ** 2)) + .8 * np.exp(-((h[:, 0] / 5) ** 2 + ((h[:, 1] - 10.5) / 2.5) ** 2 + ((h[:, 2] - 8) / 3) ** 2)); used = np.zeros(len(h)); used[np.unique(m["tri"])] = 1
    k, R, t = similar(Q, H, w * used + 1e-6); Q = k * Q @ R + t
    to = (Q[m["tri"][f["tri"]]] * f["share"][..., None]).sum(1); own = (H[m["tri"][f["tri"]]] * f["share"][..., None]).sum(1)
    D = spread(own - f["laid"][use] + f["laid"][use] - P[use], f["sure"], 14, A, use) + spread(to - own, f["sure"], 3, A, use)
    # away from the face the skull stays as it is
    x, y, z = P.T; low = -8.6 + 5.4 * step(9.5, 1.5, z); under = step(low - 2.6, low - .2, y)  # the throat stays the body's own
    hold = step(-4.5, -.5, z) * under * step(13.8, 11.4, y) * (1 - step(6.6, 7.6, np.abs(x)) * step(3.0, 1.0, z) * step(-3.5, -1.5, y) * .75); D *= hold[:, None]
    done = np.zeros(len(P), bool); done[use] = True; tree = cKDTree(P[use]); rest = np.flatnonzero(~done); q, j = tree.query(P[rest], k=24); e = 1 / (q + .15) ** 3; D[rest] = (D[use][j] * e[..., None]).sum(1) / e.sum(1, keepdims=True) * step(5, .5, q[:, 0])[:, None]
    G = np.zeros(len(P), int)
    for i, name in enumerate(np.unique(d["material"]), 1):
        G[np.unique(d["fv"][d["material"] == name])] = i
    names = {n: i for i, n in enumerate(np.unique(d["material"]), 1)}; new = P + D
    # the hollow of each nostril: it draws in towards its opening, so that it never comes out through a slimmer wing
    for s in (1, -1):
        deep = np.flatnonzero(done & f["shut"] & (np.sign(x) == s) & (np.abs(x) < 2.2) & (y > -2.2) & (y < 1.6) & (z > 8.5)); ring = np.unique((A[deep] != 0).tocoo().col); ring = ring[done[ring] & ~f["shut"][ring]]; c = new[ring].mean(0); q = np.linalg.norm(P[deep] - P[ring].mean(0), axis=1); new[deep] = c + (P[deep] - P[ring].mean(0)) * (1 - .55 * step(.15, 1.1, q))[:, None] * [.55, .55, .7]
    # teeth, gums and tongue: one body, held by the mouth's corners and the lips
    mouth = np.flatnonzero(done & (np.hypot(x / 2.9, (y + 3.4) / 1.3) < 1) & (z > 8.5)); inside = np.isin(G, [names["M_Teeth"], names["M_GumsTongue"]]); k, R, t = similar(P[mouth], new[mouth], np.ones(len(mouth)), turn=False); k = np.clip(k, .88, 1.08); t = new[mouth].mean(0) - k * P[mouth].mean(0); new[inside] = P[inside] * k + t - (0, 0, .12)
    # eyes: the ball takes the size and place its lids leave; the lids then lie on it as they did
    ball = np.isin(G, [names[n] for n in names if n.startswith(("M_Iris", "M_Sclera"))])
    for s, c in EYES.items():
        r = np.linalg.norm(P - c, axis=1); rim = np.flatnonzero(done & (r < 1.82) & (z > 8.4)); k, _, t = similar(P[rim], new[rim], np.ones(len(rim)), turn=False); k = float(np.clip(k, .92, 1.08)); b = new[rim].mean(0) - k * (P[rim].mean(0) - c)
        mine = ball & (np.sign(x) == s); new[mine] = (P[mine] - c) * k + b
        near = ~mine & (np.sign(x) == s) & (r < 2.7) & ~inside; v = new[near] - b; l = np.linalg.norm(v, axis=1, keepdims=True); w = step(2.5, 1.7, r[near])[:, None]; new[near] = b + v / l * (l * (1 - w) + r[near][:, None] * k * w)
    return new - P


if __name__ == "__main__":
    import sys
    book = json.load(open(os.path.join(paths.HERE, "people.json"))); ids = sorted({p["photo"] for p in book["faces"]}); out = {}
    for i in ids:
        out["%06d" % i] = carry(np.load(os.path.join(HOME, "fit", "%06d.npz" % i))["shape"].astype(float)).astype("f4")
    np.savez(KEEP, **out); print("faces", len(out), "largest move", max(np.abs(v).max() for v in out.values()).round(2))
