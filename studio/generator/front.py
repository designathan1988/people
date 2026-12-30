"""front.py [garment ...] : the shirt front, its collar and the tie in a jacket lie between the skin and the jacket of everyone who wears it. One quadratic program for each cut (OSQP): the front moves as little and as smoothly as it can
(the Laplacian of the skin beneath it, libigl) while along every way out of the skin its cloth stays at least ROOM over the skin and AIR beneath the jacket, on all wearers at once. The skin is asked, not the points of the cloth: between two points
of a wide face a chest can come through. What lies at one place goes one way, shirt, collar and tie, so that no sheet comes
through another. May run again. front.py look [garment ...] only tells how much is wrong."""
import os
import sys

import cv2
import igl
import igl.embree
import igl.predicates
import numpy as np
import osqp
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import compose
import pack
import paths

ROOM, AIR, DEEP, SEEN = .0028, .0012, .045, .022; WEARERS = dict(f=(0, 1, 2, 3, 5), m=(8, 9, 10, 11, 13), g=(6, 7), b=(14, 15)); BODIES = {}


def skin(w):
    if w not in BODIES:
        b = compose.Body(compose.cast()[w]["appearance"]); T = b.c["skin_triangles"].astype(int).reshape(-1, 3); T = T[(T < b.b).all(1)]; J = b.joints; n = b.normals(b.p); c = b.p[T]; k = 3; W = np.array([(i / k, j / k, 1 - (i + j) / k) for i in range(k + 1) for j in range(k + 1 - i)])
        t = c.mean(1); m = (np.abs(t[:, 0]) < .20) & (t[:, 1] > J[43, 1] + .10) & (t[:, 1] < J[26, 1] + .12); S = np.einsum("wk,tkd->twd", W, c[m]).reshape(-1, 3); N = np.einsum("wk,tkd->twd", W, n[T[m]]).reshape(-1, 3); one = np.unique(np.round(S / .004), axis=0, return_index=True)[1]; S, N = S[one], N[one]
        BODIES[w] = b, S, N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    return BODIES[w]


def parts(f, a, P):
    """Which points are sewn together (the same in every cut), and the faces of the front: the sheets painted as shirt or tie in the garment's second picture, but for the cuffs."""
    T = a["index"].astype(int); fits = [a["fit_" + k] for k in WEARERS if "fit_" + k in a]; one = np.unique(np.concatenate([np.round(P / 1e-5), *fits], 1), axis=0, return_inverse=True)[1].reshape(-1); F = one[T]; n = one.max() + 1; e = np.concatenate([F[:, :2], F[:, 1:]]); of = connected_components(sp.coo_matrix((np.ones(len(e)), e.T), (n, n)), False)[1][F[:, 0]]
    I = cv2.imread(f[:-7] + "_info.png", -1); m = I.shape[0]; c = a["uv"][T].mean(1) / 65535; other = I[np.clip(((1 - c[:, 1]) * m).astype(int), 0, m - 1), np.clip((c[:, 0] * m).astype(int), 0, m - 1), 0] > 64; share = np.bincount(of, other) / np.maximum(np.bincount(of), 1); return one, F, np.flatnonzero((share[of] > .55) & (np.abs(P[T][..., 0]).max(1) < .25))


def hits(V, F, S, N):
    """Where each way out of the skin, from DEEP within, meets a face: which way, which face, its shares, how high over the skin."""
    E = igl.embree.EmbreeIntersector(); E.init(np.asarray(V, "f4"), np.asarray(F, "i4")); out = [(i, *q) for i, (s, n) in enumerate(zip(np.asarray(S - N * DEEP, "f4"), np.asarray(N, "f4"))) for q in E.intersectRay(s, n, 0., DEEP + .07)[0]]
    a = np.array(out).reshape(-1, 5); return a[:, 0].astype(int), a[:, 1].astype(int), np.stack([1 - a[:, 3] - a[:, 4], a[:, 3], a[:, 4]], 1), a[:, 2] - DEEP


def crossed(V, F):
    return len(igl.predicates.find_self_intersections(np.ascontiguousarray(V), np.ascontiguousarray(F.astype(np.int64)))[1])


def seen(Q, F, inner, outer):
    """Which faces of the front can be seen past the jacket, from forty ways before the person."""
    E = igl.embree.EmbreeIntersector(); E.init(np.asarray(Q, "f4"), np.asarray(F[outer], "i4")); k = np.arange(40) + .5; z = .25 + .75 * k / 40; W = np.stack([np.cos(k * 2.39996) * np.sqrt(1 - z * z), np.sin(k * 2.39996) * np.sqrt(1 - z * z), z], 1).astype("f4"); c = Q[F[inner]].mean(1).astype("f4")
    return np.array([sum(E.intersectRay_first(p, w, 5e-4, .5)[0] < 0 for w in W) > 1 for p in c])


def main(name, look):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a); T = a["index"].astype(int); told = []; keep = None
    for fit in [k for k in WEARERS if "fit_" + k in a]:
        P0 = np.asarray(compose.garment_points(a, h, fit, skin(WEARERS[fit][0])[0])); one, F, inner = parts(f, a, P0); Q0 = np.zeros((one.max() + 1, 3)); Q0[one] = P0
        keep = np.zeros(len(inner), bool) if keep is None else keep; outer = np.setdiff1d(np.arange(len(F)), inner); V = np.unique(F[inner]); b = skin(WEARERS[fit][0])[0]; tri = b.c["skin_triangles"].astype(int).reshape(-1, 3); tri = tri[(tri < b.b).all(1)]; t = b.p[tri].mean(1); box = Q0[V].min(0) - .03, Q0[V].max(0) + .03; out = b.normals(b.p)
        use, G = np.unique(tri[(t > box[0]).all(1) & (t < box[1]).all(1) & (out[tri][:, :, 2].mean(1) > -.3)], return_inverse=True); G = G.reshape(-1, 3).astype(np.int64); X, out, n = b.p[use], out[use], len(use); L = igl.cotmatrix(X, G); M = igl.massmatrix(X, G, igl.MASSMATRIX_TYPE_VORONOI).diagonal(); M = np.maximum(M, M.mean() * .1); K = L.T @ sp.diags(1 / M) @ L; K = K / K.diagonal().mean() + 3e-4 * sp.diags(M / M.mean())
        near, k = cKDTree(X).query(Q0[V], 40); near = near - near[:, :1]; g = np.exp(-(near / .012) ** 2) * M[k]; g /= g.sum(1, keepdims=True); go3 = sp.coo_matrix(((g[:, :, None] * out[k]).ravel(), ((V[:, None, None] * 3 + np.arange(3)[None, None]).repeat(40, 1).ravel(), k[:, :, None].repeat(3, 2).ravel())), (len(Q0) * 3, n)).tocsr(); d = np.zeros(n); base = []; far = np.full(n, 9.); J0 = b.joints[26].copy()  # how far each place of the skin sends out what lies over it
        for w in WEARERS[fit]:
            b, S, N = skin(w); Q = np.zeros_like(Q0); Q[one] = np.asarray(compose.garment_points(a, h, fit, b)); i, _, _, high = hits(Q, F[outer], S, N); top = np.full(len(S), .2); m = high > .004; np.minimum.at(top, i[m], high[m]); open_ = seen(Q, F, inner, outer); i, t, _, _ = hits(Q, F[inner], S, N); shows = np.zeros(len(S), bool); np.logical_or.at(shows, i, open_[t]); keep |= cKDTree(Q[F[inner[open_]]].mean(1)).query(Q[F[inner]].mean(1))[0] < SEEN; far = np.minimum(far, cKDTree(S[shows]).query(X + (b.joints[26] - J0))[0]); off = cKDTree(S[shows]).query(S)[0]; near = off < SEEN * 1.6; S, N, top, off = S[near], N[near], top[near], off[near]; base.append((Q, S, N, top, off < .006))  # only where the jacket is open and a little beneath its edges
        all_ = inner
        K = (K + sp.diags(np.clip((far - SEEN) / SEEN, 0, 1) ** 2 * .3)).tocsr()  # beneath the jacket all stays as it was
        for turn in range(6):
            rows = []; lo = []; hi = []; wrong = []; Z = (go3 @ d).reshape(-1, 3)
            for w, (Q, S, N, top, bare) in zip(WEARERS[fit], base):
                i, t, B, high = hits(Q + Z, F[inner], S, N); X = F[inner][t]; fn = np.cross((Q + Z)[X[:, 1]] - (Q + Z)[X[:, 0]], (Q + Z)[X[:, 2]] - (Q + Z)[X[:, 0]]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12); m = (np.abs((fn * N[i]).sum(1)) > .45) & (high < .028); i, X, B, high = i[m], X[m], B[m], high[m]
                wrong.append(f"{w}:{(bare[i] & (high < 3e-4)).sum()}/{(high > top[i] - 3e-4).sum()}({max(0, -high[bare[i]].min()) * 1000:.1f})"); A = sp.coo_matrix(((B[:, :, None] * N[i][:, None, :]).ravel(), (np.repeat(np.arange(len(i)), 9), (X[:, :, None] * 3 + np.arange(3)).ravel())), (len(i), len(Q0) * 3)).tocsr() @ go3
                now = high - A @ d; rows.append(A); lo.append(np.where(bare[i], ROOM - now, -1.)); hi.append(np.maximum(np.maximum(top[i] - AIR, now) - now, lo[-1] + 1e-4))
            if turn == 0 or look:
                told.append(fit + " in the skin/through the jacket (mm) " + " ".join(wrong))
            if look or turn == 5:
                break
            A = sp.vstack(rows); l, u = np.concatenate(lo), np.concatenate(hi); q = len(l); near = np.flatnonzero((l > -.004 + A @ d) | (u < A @ d + .004)); A, l, u = A[near], l[near], u[near]; q = len(near); s = 1000.  # in millimetres; a bound that cannot be kept gives way: above all not the skin
            P = sp.block_diag([K, sp.eye(q) * 60. * n / q, sp.eye(q) * 60. * n / q]).tocsc(); C = sp.bmat([[A, sp.eye(q), None], [A, None, -sp.eye(q)], [sp.eye(n), None, None]]).tocsc(); m = osqp.OSQP(); m.setup(sp.triu(P).tocsc(), np.zeros(P.shape[0]), C, np.r_[l * s, np.full(q, -np.inf), np.full(n, -1.)], np.r_[np.full(q, np.inf), u * s, np.full(n, 26.)], verbose=False, eps_abs=2e-2, eps_rel=1e-4, max_iter=4000); r = m.solve(); d = r.x[:n] / s; state = r.info.status
        if look:
            continue
        Z = (go3 @ d).reshape(-1, 3); c0, c1 = (sum(crossed(Q + z, F[inner]) for Q, *_ in base) for z in (0, Z)); told.append(f"   sheets of the front through one another {c0} -> {c1}")
        told.append(f"   after {' '.join(wrong)}; moved at most {np.abs(d).max() * 1000:.1f} mm, {state}"); off = a["fit_" + fit] * h["step"] + (go3 @ d).reshape(-1, 3)[one]; a["fit_" + fit] = np.round(off / h["step"]).astype(a["fit_" + fit].dtype)
    print(name, *told, sep="\n   ", flush=True)
    if not look:
        if keep is not None:  # what lies deep beneath the jacket is never seen: no cloth there, no cloth that could come through
            a["index"] = np.delete(a["index"], all_[~keep], 0); print("   faces beneath the jacket taken out", (~keep).sum(), "of", len(keep))
        h.pop("arrays"); h["front"] = True; pack.write(f, a, **h)


if __name__ == "__main__":
    look = "look" in sys.argv
    for name in [x for x in sys.argv[1:] if x != "look"] or ["blazer", "blazer_fitted", "coat"]:
        main(name, look)
