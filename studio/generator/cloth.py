"""Cloth for the tailor: body as a grid of distances, a mesh cut on exact lines, and the cloth's fall (position based)."""
import os

import numpy as np
from numba import njit
from scipy import sparse
from scipy.spatial import cKDTree

import build_hair
import meshes
import paths

away = build_hair.away
CELL = .008


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def normals(p, t):
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    o = np.zeros_like(p)
    for i in range(3):
        np.add.at(o, t[:, i], n)
    return unit(o)


def body_grid(p, t, name, open_=False):
    """Signed distance to a closed body, metres. open_: the skin is a part with cut edges; beyond these it says nothing."""
    f = os.path.join(paths.CACHE, f"body_grid_{name}.npz")
    low = p.min(0) - .12
    size = np.ceil((p.max(0) + .12 - low) / CELL).astype(int) + 1
    if os.path.exists(f):
        z = np.load(f)
        if np.allclose(z["low"], low):
            return z["d"].astype("f8"), z["low"]
    n = normals(p, t); rim = np.zeros(len(p), bool)
    if open_:
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); u, c = np.unique(e, axis=0, return_counts=True); rim[u[c == 1].reshape(-1)] = True
    k = np.array([(i / 5, j / 5, 1 - (i + j) / 5) for i in range(6) for j in range(6 - i)])
    s = np.einsum("kc,tcd->tkd", k, p[t]).reshape(-1, 3); m = np.einsum("kc,tcd->tkd", k, n[t]).reshape(-1, 3)
    g = np.stack(np.meshgrid(*[low[i] + CELL * np.arange(size[i]) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    tree = cKDTree(s)
    coarse, _ = tree.query(g[:, :], distance_upper_bound=.06, workers=-1, eps=.5)
    near = np.isfinite(coarse); d = np.full(len(g), 9.0)
    dn, i = tree.query(g[near], workers=-1); d[near] = np.where(np.repeat(rim[t].any(1), len(k))[i], .06, dn * np.sign(((g[near] - s[i]) * m[i]).sum(1)))
    # inside, beyond the reach of the samples: along each column between two entries
    from scipy import ndimage
    d = d.reshape(size); far = ~near.reshape(size)
    lab, k = ndimage.label(far)
    edge = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]))
    inner = far & ~np.isin(lab, edge); d[far] = .06; d[inner] = .06 if open_ else -.06
    np.savez(f, d=d.astype("f4"), low=low)
    return d, low


def cut(p, t, f, others):
    """Keeps f >= 0: a point close to the line is laid upon it, so the border is clean and no thin faces arise."""
    e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0)
    c = e[(f[e[:, 0]] > 0) != (f[e[:, 1]] > 0)]
    a = f[c[:, 0]] / (f[c[:, 0]] - f[c[:, 1]])
    near = np.where(a < .5, c[:, 0], c[:, 1]); far = np.where(a < .5, c[:, 1], c[:, 0]); w = np.where(a < .5, a, 1 - a)
    n = np.zeros(len(p)); np.add.at(n, near, 1)
    m = n > 0
    def slide(x):
        s = np.zeros((len(p),) + x.shape[1:]); np.add.at(s, near, x[near] + (x[far] - x[near]) * w.reshape(-1, *[1] * (x.ndim - 1)))
        y = x.astype(float).copy(); y[m] = s[m] / n[m].reshape(-1, *[1] * (x.ndim - 1)); return y
    p, others, f = slide(p), [slide(o) for o in others], np.where(m, 0, f)
    t = t[(f[t] >= 0).all(1) & (f[t] > 0).any(1)]
    use = np.unique(t); back = np.full(len(p), -1); back[use] = np.arange(len(use))
    return p[use], back[t], [o[use] for o in others], use


def compact(t, *arrays):
    use = np.unique(t); back = np.full(t.max() + 1, -1); back[use] = np.arange(len(use))
    return (back[t],) + tuple(a[use] for a in arrays)


def loops(t):
    return meshes.boundary_loops(np.concatenate([t, t[:, 2:]], 1))


def edges(t):
    """Edges with the two corners across from each (or -1)."""
    h = {}
    for a, b, c in t.tolist():
        for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
            h.setdefault((min(x, y), max(x, y)), []).append(z)
    e = np.array(list(h)); o = np.array([(v + [-1])[:2] for v in h.values()])
    return e, o


def adjacency(t, n):
    a = np.concatenate([t[:, 0], t[:, 1], t[:, 2]]); b = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    m = sparse.coo_matrix((np.ones(len(a)), (a, b)), (n, n)).tocsr(); m = ((m + m.T) > 0).astype(float)
    return sparse.diags(1 / np.maximum(np.asarray(m.sum(1)).ravel(), 1)) @ m


def evened(p, t, d, wave):
    """A field on a piece of cloth without what is shorter than a wave (metres), whatever the size of its faces."""
    from scipy import sparse
    from scipy.sparse.linalg import splu
    n = len(p); a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]; area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2; M = np.bincount(t.reshape(-1), np.repeat(area / 3, 3), n) + 1e-10; rows, cols, vals = [], [], []
    for k in range(3):
        i, j, o = t[:, k], t[:, (k + 1) % 3], t[:, (k + 2) % 3]; u, v = p[i] - p[o], p[j] - p[o]; cot = np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12), .02, 8) / 2; rows += [i, j]; cols += [j, i]; vals += [cot, cot]
    W = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (n, n)).tocsr(); K = sparse.diags(np.asarray(W.sum(1)).ravel()) - W
    return splu((sparse.diags(M) + (wave / (2 * np.pi)) ** 2 * K).tocsc()).solve(M[:, None] * d)


@njit(cache=True, fastmath=True)
def fall(p, e, rest, stiff, bend, bend_rest, bend_k, D, low, gap, hold, home, steps, inner, pull, friction, damp):
    """hold: 0..1 how firmly a point stays at home; pull: where its weight draws each point in one step."""
    v = np.zeros_like(p); g = np.zeros(3); q = np.zeros(3)
    for s in range(steps):
        old = p.copy()
        for i in range(len(p)):
            for c in range(3):
                p[i, c] += v[i, c] + pull[i, c]
        for it in range(inner):
            for k in range(len(e)):
                a, b = e[k, 0], e[k, 1]
                x, y, z = p[b, 0] - p[a, 0], p[b, 1] - p[a, 1], p[b, 2] - p[a, 2]
                l = (x * x + y * y + z * z) ** .5 + 1e-12
                w = .5 * (l - rest[k]) / l * (stiff[k] if l > rest[k] else stiff[k] * .55)
                p[a, 0] += x * w; p[a, 1] += y * w; p[a, 2] += z * w; p[b, 0] -= x * w; p[b, 1] -= y * w; p[b, 2] -= z * w
            for k in range(len(bend)):
                a, b = bend[k, 0], bend[k, 1]
                x, y, z = p[b, 0] - p[a, 0], p[b, 1] - p[a, 1], p[b, 2] - p[a, 2]
                l = (x * x + y * y + z * z) ** .5 + 1e-12
                w = .5 * (l - bend_rest[k]) / l * bend_k
                p[a, 0] += x * w; p[a, 1] += y * w; p[a, 2] += z * w; p[b, 0] -= x * w; p[b, 1] -= y * w; p[b, 2] -= z * w
            for i in range(len(p)):
                if hold[i] > 0:
                    for c in range(3):
                        p[i, c] += (home[i, c] - p[i, c]) * hold[i]
                q[0], q[1], q[2] = p[i, 0], p[i, 1], p[i, 2]
                d = away(D, low, CELL, q, g)
                if d < gap[i]:
                    for c in range(3):
                        p[i, c] += g[c] * (gap[i] - d)
                    if it == inner - 1:  # cloth on skin does not slide freely
                        for c in range(3):
                            p[i, c] += (old[i, c] - p[i, c]) * friction
        for i in range(len(p)):
            for c in range(3):
                v[i, c] = (p[i, c] - old[i, c]) * damp
                if v[i, c] > .006: v[i, c] = .006
                if v[i, c] < -.006: v[i, c] = -.006
    return p
