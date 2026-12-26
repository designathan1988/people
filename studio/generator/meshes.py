"""Small tools on meshes: edges, rings, subdivision, closest points, smoothing."""
import collections

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from raster import normals, triangles  # noqa: F401  (shared helpers)


def quad_edges(q):
    """Directed edges (a, b, face) of quads whose triangles repeat their last corner."""
    is4 = q[:, 2] != q[:, 3]
    a = np.concatenate([q[:, 0], q[:, 1], q[:, 2], q[is4, 3]])
    b = np.concatenate([q[:, 1], q[:, 2], np.where(is4, q[:, 3], q[:, 0]), q[is4, 0]])
    f = np.concatenate([np.arange(len(q))] * 3 + [np.flatnonzero(is4)])
    return a, b, f


def boundary_loops(q):
    """Ordered loops of the open borders, following the winding of the faces."""
    a, b, _ = quad_edges(q)
    have = set(zip(a.tolist(), b.tolist()))
    nxt = {x: y for x, y in have if (y, x) not in have}
    loops, seen = [], set()
    for s in list(nxt):
        if s in seen:
            continue
        loop, x = [], s
        while x in nxt and x not in seen:
            seen.add(x); loop.append(x); x = nxt[x]
        loops.append(loop)
    return loops


def edge_loop(q, start, second):
    """The loop of edges that goes straight on through four-way corners, from start through second."""
    ring = collections.defaultdict(set)
    a, b, f = quad_edges(q)
    faces = collections.defaultdict(set)
    for x, y, k in zip(a.tolist(), b.tolist(), f.tolist()):
        ring[x].add(y); ring[y].add(x); faces[x].add(k); faces[y].add(k)
    out = [start, second]
    while True:
        p, c = out[-2], out[-1]
        shared = faces[p] & faces[c]
        side = [n for n in ring[c] if n != p and not (faces[n] & faces[c] & shared)]
        if len(side) != 1 or side[0] == start:
            return out, len(side) == 1
        out.append(side[0])
        if len(out) > 500:
            return out, False


def adjacency(q, n):
    a, b, _ = quad_edges(q)
    m = sparse.coo_matrix((np.ones(len(a)), (a, b)), (n, n)).tocsr()
    m = ((m + m.T) > 0).astype(float)
    d = np.asarray(m.sum(1)).ravel()
    return sparse.diags(1 / np.maximum(d, 1)) @ m


def smooth(x, w, rounds, step=0.5, mask=None):
    for _ in range(rounds):
        y = x + step * (w @ x - x)
        x = y if mask is None else np.where(mask[:, None], y, x)
    return x


class Surface:
    """Closest places on a triangle mesh, found among dense samples and then refined on the triangle."""

    def __init__(self, v, tri, density=6):
        self.v, self.tri = v, tri
        k = [(i / density, j / density, 1 - (i + j) / density) for i in range(density + 1) for j in range(density + 1 - i)]
        k = np.array(k) * 0.98 + 0.02 / 3
        self.points = np.einsum("kc,tcd->tkd", k, v[tri]).reshape(-1, 3)
        self.owner = np.repeat(np.arange(len(tri)), len(k))
        n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
        self.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
        self.tree = cKDTree(self.points)

    def closest(self, p, n=None, k=24, bend=0.0):
        """Triangle and parts of the closest place; with normals, places that face away cost more."""
        if n is None:
            _, i = self.tree.query(p)
            t = self.owner[i]
        else:
            d, i = self.tree.query(p, k=k)
            t = self.owner[i]
            cost = d * (1 + bend * (1 - np.einsum("ikd,id->ik", self.n[t], n)))
            t = t[np.arange(len(p)), cost.argmin(1)]
        return t, barycentric(p, self.v[self.tri[t]])

    def at(self, t, w, v=None):
        return np.einsum("ic,icd->id", w, (self.v if v is None else v)[self.tri[t]])


def barycentric(p, c):
    """Parts of the place of triangle c closest to p (clamped to the triangle, near enough for binding)."""
    a, b, d = c[:, 0], c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
    q = p - a
    bb, bd, dd = (b * b).sum(1), (b * d).sum(1), (d * d).sum(1)
    qb, qd = (q * b).sum(1), (q * d).sum(1)
    k = np.maximum(bb * dd - bd * bd, 1e-24)
    s, t = (dd * qb - bd * qd) / k, (bb * qd - bd * qb) / k
    w = np.clip(np.stack([1 - s - t, s, t], 1), 0, 1)
    return w / w.sum(1, keepdims=True)


def catmull(q, tq, nv, nt):
    """One round of Catmull-Clark on quads: new faces, new texture faces, and two sparse matrices (points smooth, texture linear)."""
    def split(f, n, soft):
        is4 = f[:, 3] != f[:, 2]
        a, b, k = quad_edges(f)
        e = np.sort(np.stack([a, b], 1), 1)
        u, inv = np.unique(e, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        ne, nf = len(u), len(f)
        R, C, V = [], [], []
        add = lambda r, c, v: (R.append(np.asarray(r)), C.append(np.asarray(c)), V.append(np.broadcast_to(np.asarray(v, float), np.shape(r))))
        cnt = np.where(is4, 4, 3)
        fp = n + ne
        for s in range(4):
            g = np.ones(nf, bool) if s < 3 else is4
            add(fp + np.flatnonzero(g), f[g, s], 1 / cnt[g])
        uses = np.bincount(inv, minlength=ne)
        edge = uses != 2
        if soft:
            for s in (0, 1):
                add(n + np.arange(ne), u[:, s], np.where(edge, 0.5, 0.25))
            g = ~edge[inv]
            for s in range(4):
                h = g & ((s < 3) | is4[k])
                add(n + inv[h], f[k[h], s], 0.25 / cnt[k[h]])
            bcount = np.zeros(n, int); np.add.at(bcount, u[edge].reshape(-1), 1)
            val = np.bincount(a, minlength=n)
            fixed = (bcount > 2) | (val == 0)
            add(np.flatnonzero(fixed), np.flatnonzero(fixed), 1.0)
            x = np.flatnonzero((bcount > 0) & ~fixed); add(x, x, 0.75)
            be = u[edge]
            for s in (0, 1):
                g = ~fixed[be[:, s]]; add(be[g, s], be[g, 1 - s], 0.125)
            inner = (bcount == 0) & ~fixed
            x = np.flatnonzero(inner); add(x, x, (val[x] - 3) / val[x])
            g = inner[a]; own, fc = a[g], k[g]
            for s in range(4):
                h = (s < 3) | is4[fc]; add(own[h], f[fc[h], s], 1 / val[own[h]] ** 2 / cnt[fc[h]])
            for s in (0, 1):
                g = inner[u[:, s]]; w = u[g, s]
                for z in (0, 1):
                    add(w, u[g, z], 1 / val[w] ** 2)
        else:
            add(np.arange(n), np.arange(n), 1.0)
            for s in (0, 1):
                add(n + np.arange(ne), u[:, s], 0.5)
        m = sparse.coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (n + ne + nf, n)).tocsr()
        eid = np.full((nf, 4), -1)
        eid[np.arange(nf), 0] = inv[:nf]; eid[np.arange(nf), 1] = inv[nf:2 * nf]; eid[np.arange(nf), 2] = inv[2 * nf:3 * nf]
        eid[np.flatnonzero(is4), 3] = inv[3 * nf:]
        new = []
        for s in range(4):
            g = np.flatnonzero(np.ones(nf, bool) if s < 3 else is4)
            before = np.where(s > 0, s - 1, cnt[g] - 1)
            new.append(np.stack([f[g, s], n + eid[g, s], fp + g, n + eid[g, before]], 1))
        return np.concatenate(new), m
    fv, mv = split(q, nv, True)
    ft, mt = split(tq, nt, False)
    return fv, ft, mv, mt
