"""The outside of a head of hair as one skin, for people seen from beyond nine metres: strands become cells, cells a surface, the surface few faces."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import build_hair

CELL = .7


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def clear(p, t, D, low, cell, room=.42, most=1.0, rounds=24):
    """A wide face cuts through a round head though its corners do not: wherever its middle comes too near the skin, the corners step back from it."""
    w = np.array([[a, b, 6 - a - b] for a in range(7) for b in range(7 - a)]) / 6.0; start = p; told = []
    look = lambda G, x: map_coordinates(G, ((x - low) / cell).T, order=1, mode="nearest"); slope = np.gradient(gaussian_filter(D, .8), cell)
    for _ in range(rounds):
        d = look(D, np.einsum("sk,fkc->fsc", w, p[t]).reshape(-1, 3)).reshape(len(t), -1); lack = np.clip(room - d, 0, most).max(1); told.append((lack > .15).mean())
        push = np.zeros(len(p))
        for k in range(3):
            np.maximum.at(push, t[:, k], lack)
        n = unit(np.stack([look(g, p) for g in slope], 1)); p = p + n * np.minimum(push, .2)[:, None] * .7; m = p - start; l = np.linalg.norm(m, axis=1, keepdims=True); p = start + m * np.minimum(1, most / np.maximum(l, 1e-9))
    return p, float(told[0]), float(told[-1])


def mended(p, t, widest=8.0, longest=44):
    """Small holes in the skin of hair closed with faces between their own corners; the face, the neck and what hangs apart stay open."""
    from cloth import loops
    _, first, inv = np.unique(np.round(p, 4), axis=0, return_index=True, return_inverse=True); inv = inv.reshape(-1); T = inv[t]; q = p[first]; edge = {(a, b) for f in T for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}; more = []; closed = 0
    for l in loops(T):
        l = [int(x) for x in l]; m = q[l].mean(0)
        if len(l) < 3 or len(l) > longest or np.ptp(q[l], axis=0).max() > widest or not (m[1] > 4 and (m[1] > 9 or abs(m[0]) > 5.5 or m[2] < 2)):
            continue
        if (l[0], l[1]) in edge:
            l = l[::-1]
        while len(l) > 2:  # the shortest cut first
            n = len(l); k = min(range(n), key=lambda i: np.linalg.norm(q[l[i - 1]] - q[l[(i + 1) % n]])) if n > 3 else 1; more.append([l[k - 1], l[k], l[(k + 1) % n]]); l.pop(k)
        closed += 1
    return (np.concatenate([t, first[np.array(more)]]) if more else t), closed


def hull(X, D, low, cell, faces, lock, r):
    """X: strands (n, m, 3) in centimetres; D: distance to the skin on a grid. Points, triangles, uv: u across a lock, v from root to the longest tip."""
    import meshoptimizer as mo
    from skimage.measure import marching_cubes
    X = X[r.choice(len(X), min(len(X), 26000), replace=False)]; L = np.linalg.norm(np.diff(X, axis=1), axis=2); S = np.concatenate([np.zeros((len(X), 1)), np.cumsum(L, 1)], 1); reach = np.percentile(S[:, -1], 90)
    k = 4; f = np.arange(k) / k; P = (X[:, :-1, None] * (1 - f)[None, None, :, None] + X[:, 1:, None] * f[None, None, :, None]).reshape(-1, 3); W = np.repeat(L.reshape(-1) / k, k); own = S[:, -1:, None]; V = ((S[:, :-1, None] * (1 - f) + S[:, 1:, None] * f) / np.maximum(own, .1) * np.clip(own / (.6 * reach), 0, 1)).reshape(-1) * (1 if reach > 15 else .70)  # along its own length, so that a shorter cut cuts here as it does there
    a = P.min(0) - 3; size = np.ceil((P.max(0) + 3 - a) / CELL).astype(int); H = np.zeros(size); q = ((P - a) / CELL).astype(int); np.add.at(H, tuple(q.T), W); low_y = np.clip((-6 - (a[1] + (np.arange(size[1]) + .5) * CELL)) / 6, 0, 1)[None, :, None]; H = gaussian_filter(H, 1.0) * (1 - low_y) + gaussian_filter(H, 2.4) * 1.5 * low_y  # long hair thins out, but it hangs together
    at = lambda G, p: map_coordinates(G, ((p - a) / CELL - .5).T, order=1, mode="nearest"); level = np.percentile(at(H, P[::17]), 9)
    g = np.stack(np.meshgrid(*[a[i] + (np.arange(size[i]) + .5) * CELL for i in range(3)], indexing="ij"), -1).reshape(-1, 3); skin = map_coordinates(D, ((g - low) / cell).T, order=1, mode="constant", cval=9).reshape(size)
    # the head fills the hair from within, so that there is only an outside
    near = np.flatnonzero((skin.reshape(-1) > -1.2) & (skin.reshape(-1) < 2)); grown = np.zeros(size); grown.reshape(-1)[near] = np.clip(build_hair.scalp(g[near]) * 1.6 - .3, 0, 1); H = np.maximum(H, level * grown * np.clip(1.9 - skin / .9, 0, 1.9))  # all the scalp is covered, up to the line
    F = np.maximum(H, level * np.clip(1.6 - (skin + .4) / .8, 0, 1.6)); p, t, _, _ = marching_cubes(F, level); p = a + (p + .5) * CELL; t = t.astype("u4")
    def around(x):
        n = np.zeros_like(x); c = np.zeros(len(x))
        for i, j in ((0, 1), (1, 2), (2, 0)):
            np.add.at(n, t[:, i], x[t[:, j]]); np.add.at(n, t[:, j], x[t[:, i]]); np.add.at(c, t[:, i], 1); np.add.at(c, t[:, j], 1)
        return n / np.maximum(c, 1)[:, None]
    for s in (.5, -.52) * 5:
        p = p + s * (around(p) - p)
    n = np.zeros_like(p); fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    for i in range(3):
        np.add.at(n, t[:, i], fn)
    n = unit(n); o = np.sign((n * (p - p.mean(0))).sum(1).mean()); n *= o
    if o < 0:
        t = t[:, [0, 2, 1]]
    keep = at(H, p[t].mean(1) - n[t].mean(1) * .2) > level * .5; t = t[keep]
    # stands off the skin a little, so that short hair does not sink in
    d = map_coordinates(D, ((p - low) / cell).T, order=1, mode="constant", cval=9); p = p + n * np.clip(.55 + .45 * np.clip((p[:, 2] - 5) / 3, 0, 1) - d, 0, 1.4)[:, None]
    use, inv = np.unique(t.reshape(-1), return_inverse=True); p, n, t = p[use], n[use], inv.reshape(-1, 3).astype("u4")
    out = np.empty(len(t) * 3, "u4"); c = mo.simplify(out, t.reshape(-1).copy(), p.astype("f4").copy(order="C"), target_index_count=faces * 3, target_error=1.0); t = out[:c].reshape(-1, 3)
    use, inv = np.unique(t.reshape(-1), return_inverse=True); p, t = p[use], inv.reshape(-1, 3)
    _, part = connected_components(coo_matrix((np.ones(len(t) * 2), (t[:, [0, 1]].reshape(-1), t[:, [1, 2]].reshape(-1))), (len(p), len(p))), False); size_ = np.bincount(part[t[:, 0]]); t = t[size_[part[t[:, 0]]] > .06 * len(t)]  # no crumbs
    use, inv = np.unique(t.reshape(-1), return_inverse=True); p, t = p[use], inv.reshape(-1, 3)
    d, j = cKDTree(P[::5]).query(p, k=24); v = np.percentile(V[::5][j], 60, axis=1); near_ = cKDTree(p).query(p, k=7)[1]
    for _ in range(3):
        v = v[near_].mean(1)
    v = np.where((p[:, 2] > 5) & (p[:, 1] > 3), np.minimum(v, .35), v)  # a fringe is never open
    turn = np.arctan2(p[:, 0], p[:, 2] + 1.5) * 9 / lock; u = np.abs((turn + 100) % 2 - 1) * .9 + .05
    t = mended(p, t)[0]; return clear(p, t, D, low, cell)[0], t, np.stack([u, np.clip(v, 0, 1)], 1)


if __name__ == "__main__":  # for hair that is written already
    import glob
    import os

    import pack
    import paths
    D = build_hair.Head().d.astype("f8")
    for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "hair", "*.people"))):
        h, d = pack.read(f); d = dict(d); told = []
        for l in (2, 3):
            if "hull_%d" % l in d:
                old = d["hull_%d" % l].astype(float); tri, closed = mended(old, d["hull_index_%d" % l].astype(int)); d["hull_index_%d" % l] = tri.astype("u4"); p, was, now = clear(old, d["hull_index_%d" % l].astype(int), D, build_hair.LOW, build_hair.CELL); d["hull_%d" % l] = p.astype("f4"); told.append("%d: %d holes closed, too near %.0f%% to %.0f%% of the faces, moved %.2f cm at most, %.2f in the middle" % (l, closed, was * 100, now * 100, np.linalg.norm(p - old, axis=1).max(), np.median(np.linalg.norm(p - old, axis=1))))
        if told:
            pack.write(f + ".new", d, **{k: v for k, v in h.items() if k != "arrays"}); os.replace(f + ".new", f); print(os.path.basename(f), told, flush=True)
