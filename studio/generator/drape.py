"""Sews flat pieces of cloth together and lets them hang on a body: small steps, one constraint after another (Macklin et al. 2019, "Small Steps in Physics Simulation").

A piece is a flat outline with named edges. Edges that are sewn have the same number of points and become one line of points. Every face remembers its flat
shape: from it come the lengths the cloth keeps, and the place on the picture. The body stands as the signed distance to its trunk and to its arms."""
import functools
import os

import numpy as np
from numba import njit
from scipy.spatial import Delaunay, cKDTree

import core
import mh
import pack
import paths
import retarget as r
from cloth import CELL, body_grid, normals, unit
from tailor import step


# ---- flat pieces
def polyline(points, n):
    """n equal steps along a line of points."""
    p = np.asarray(points, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; t = np.linspace(0, s[-1], n + 1); return np.stack([np.interp(t, s, p[:, k]) for k in (0, 1)], 1)


def curve(a, b, c, d, n=60):
    """A cubic Bezier line."""
    t = np.linspace(0, 1, n)[:, None]; a, b, c, d = (np.asarray(x, float) for x in (a, b, c, d)); return a * (1 - t) ** 3 + 3 * b * t * (1 - t) ** 2 + 3 * c * t * t * (1 - t) + d * t ** 3


def length(p):
    return np.linalg.norm(np.diff(np.asarray(p, float), axis=0), axis=1).sum()


class Piece2:
    """name; edges: ordered {name: line of points}, each beginning where the last ended, counter-clockwise as seen from outside; place(uv) -> first place in the room; arm: 0..1."""

    def __init__(self, name, edges, place, arm=0.0, out=None):
        self.name, self.edges, self.place, self.arm, self.out = name, edges, place, arm, out


def inside(poly, q):
    x, y = q.T; out = np.zeros(len(q), bool); a = poly; b = np.roll(poly, -1, 0)
    for (x0, y0), (x1, y1) in zip(a, b):
        c = (y0 > y) != (y1 > y); out ^= c & (x < (x1 - x0) * (y - y0) / (y1 - y0 + 1e-30) + x0)
    return out


def mesh(piece, counts, h):
    """Points, faces, and for each edge its points in order."""
    at, pts, base = {}, [], 0
    for k, line in piece.edges.items():
        q = polyline(line, counts[piece.name, k]); at[k] = list(range(base, base + len(q) - 1)); pts.append(q[:-1]); base += len(q) - 1
    B = np.concatenate(pts); keys = list(piece.edges)
    for i, k in enumerate(keys):
        at[k].append(at[keys[(i + 1) % len(keys)]][0])
    lo, hi = B.min(0), B.max(0); ys = np.arange(lo[1], hi[1], h * .866); g = np.concatenate([np.stack([np.arange(lo[0] + (i % 2) * h / 2, hi[0], h), np.full(len(np.arange(lo[0] + (i % 2) * h / 2, hi[0], h)), y)], 1) for i, y in enumerate(ys)])
    dense = np.concatenate([B, (B + np.roll(B, -1, 0)) / 2]); g = g[inside(B, g)]; g = g[cKDTree(dense).query(g)[0] > .62 * h]; P = np.concatenate([B, g]); t = Delaunay(P).simplices
    a, b, c = P[t[:, 0]], P[t[:, 1]], P[t[:, 2]]; area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); t = np.where((area < 0)[:, None], t[:, ::-1], t); ok = inside(B, (a + b + c) / 3) & (np.abs(area) > 1e-3 * h * h); return P, t[ok], at


class Sewn:
    """The sewn garment: p places, t faces, flat (faces, 3, 2) their corners on the piece, piece (faces) which one, arm (points)."""

    def __init__(self, pieces, seams, h=.014):
        counts = {}
        for a, b in seams:
            n = max(3, int(round((length(self.line(pieces, a)) + length(self.line(pieces, b))) / 2 / h))); counts[a[:2]] = counts[b[:2]] = n
        for q in pieces:
            for k, l in q.edges.items():
                counts.setdefault((q.name, k), max(2, int(round(length(l) / h))))
        P, T, F, W, A, N, base, where = [], [], [], [], [], [], 0, {}
        for i, q in enumerate(pieces):
            flat, t, at = mesh(q, counts, h); X = q.place(flat); P.append(X); T.append(t + base); F.append(flat[t]); W.append(np.full(len(t), i)); A.append(np.full(len(flat), float(q.arm))); N.append(np.full(len(flat), i)); base += len(flat)
            for k, v in at.items():
                where[q.name, k] = np.array(v) + base - len(flat)
        P, T, A = np.concatenate(P), np.concatenate(T), np.concatenate(A); up = np.arange(len(P))
        def find(x):
            while up[x] != x:
                up[x] = up[up[x]]; x = up[x]
            return x
        for a, b in seams:
            x, y = where[a[:2]], where[b[:2]]; y = y[::-1] if len(b) < 3 or b[2] else y
            for u, v in zip(x, y):
                u, v = find(u), find(v)
                if u != v:
                    up[v] = u
        root = np.array([find(i) for i in range(len(P))]); use, inv = np.unique(root, return_inverse=True); n = np.bincount(inv); self.p = np.stack([np.bincount(inv, P[:, e]) / n for e in range(3)], 1); self.arm = np.bincount(inv, A) / n; self.t = inv[T]; self.flat = np.concatenate(F); self.piece = np.concatenate(W); self.names = [q.name for q in pieces]
        self.edge = {k: inv[v] for k, v in where.items()}
        good = (self.t[:, 0] != self.t[:, 1]) & (self.t[:, 1] != self.t[:, 2]) & (self.t[:, 0] != self.t[:, 2]); self.t, self.flat, self.piece = self.t[good], self.flat[good], self.piece[good]

    @staticmethod
    def line(pieces, a):
        return next(q for q in pieces if q.name == a[0]).edges[a[1]]

    def finer(self):
        """Four faces from each."""
        t = self.t; e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); u, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.reshape(-1); n, m = len(self.p), len(t); a, b, c = n + inv[:m], n + inv[m:2 * m], n + inv[2 * m:]
        f = self.flat; A, B, C = (f[:, 0] + f[:, 1]) / 2, (f[:, 1] + f[:, 2]) / 2, (f[:, 2] + f[:, 0]) / 2; s = lambda *x: np.stack(x, 1)
        self.t = np.concatenate([s(t[:, 0], a, c), s(a, t[:, 1], b), s(c, b, t[:, 2]), s(a, b, c)]); self.flat = np.concatenate([s(f[:, 0], A, C), s(A, f[:, 1], B), s(C, B, f[:, 2]), s(A, B, C)]); self.piece = np.tile(self.piece, 4); mid = lambda x: np.concatenate([x, .5 * (x[u[:, 0]] + x[u[:, 1]])]); key = {tuple(x): n + i for i, x in enumerate(u.tolist())}
        for k, v in self.edge.items():
            self.edge[k] = np.array([x for a_, b_ in zip(v[:-1], v[1:]) for x in (a_, key.get((min(a_, b_), max(a_, b_)), a_))] + [v[-1]])
        self.p, self.arm = mid(self.p), mid(self.arm)
        if getattr(self, "zone", None) is not None:
            self.zone = mid(self.zone)
        for k in ("W", "M"):
            if getattr(self, k, None) is not None:
                x = getattr(self, k); from scipy import sparse; setattr(self, k, mid(x) if isinstance(x, np.ndarray) else sparse.vstack([x, .5 * (x[u[:, 0]] + x[u[:, 1]])]).tocsr())
        self.pull = None; return self

    def lengths(self):
        """Edges with the length each keeps, and pairs of corners across an edge with their distance when it lies flat."""
        t, f = self.t, self.flat; E = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); O = np.concatenate([t[:, 2], t[:, 0], t[:, 1]]); L = np.concatenate([np.linalg.norm(f[:, 0] - f[:, 1], axis=1), np.linalg.norm(f[:, 1] - f[:, 2], axis=1), np.linalg.norm(f[:, 2] - f[:, 0], axis=1)])
        a = np.concatenate([f[:, 0], f[:, 1], f[:, 2]]); b = np.concatenate([f[:, 1], f[:, 2], f[:, 0]]); c = np.concatenate([f[:, 2], f[:, 0], f[:, 1]]); d = (b - a) / np.maximum(L, 1e-9)[:, None]; x = ((c - a) * d).sum(1); y = np.abs((c - a)[:, 0] * d[:, 1] - (c - a)[:, 1] * d[:, 0]); swap = E[:, 0] > E[:, 1]; x = np.where(swap, L - x, x); E = np.sort(E, 1)
        u, inv, n = np.unique(E, axis=0, return_inverse=True, return_counts=True); inv = inv.reshape(-1); rest = np.bincount(inv, L) / n; o = np.lexsort((np.arange(len(inv)), inv)); s = inv[o]; two = np.flatnonzero(s[1:] == s[:-1]); i, j = o[two], o[two + 1]; return u, rest, np.stack([O[i], O[j]], 1), np.hypot(x[i] - x[j], y[i] + y[j])


# ---- the body
@functools.lru_cache(None)
def stance(ref):
    """How people stand: both arms down beside the body. World turns and hips on body `ref`; shoulders and hands from the idle movement, made even left and right."""
    f = os.path.join(paths.CACHE, "stance_%02d.npz" % ref)
    if os.path.exists(f):
        z = np.load(f); return z["R"], z["hip"]
    sex = pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % ref))[0]["sex"]; J = r.joints(ref); mh_, ma_ = pack.read(os.path.join(paths.PEOPLE, "library", "motion_%s.people" % ("man" if sex == "m" else "woman"))); c_ = next(c for c in mh_["clips"] if c["name"] == "idle"); R = r.globals_(r.unit(ma_["rotation"].reshape(-1, 53, 4)[c_["start"]:c_["start"] + c_["frames"]] / 32767.0)); I = r.I; out = np.tile(np.eye(3), (53, 1, 1)); mean = lambda M: (lambda u, s, v: u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v)(*np.linalg.svd(M)); flip = np.diag([-1.0, 1, 1])
    for n in ("clavicle", "upperarm", "forearm", "hand", *(f"{f_}_0{k}" for f_ in r.FINGERS for k in (1, 2, 3))):
        a, b = R[:, I[n + "_l"]].mean(0), R[:, I[n + "_r"]].mean(0); m = mean(a + flip @ b @ flip); out[I[n + "_l"]] = m; out[I[n + "_r"]] = flip @ m @ flip
    # the upper arm hangs a few degrees out, just so that the hand clears the hip; the forearm a little forward
    for n, e, to in (("upperarm", "forearm", (.125, -.990, -.06) if sex == "m" else (.170, -.984, -.06)), ("forearm", "hand", (.06, -.972, .22))):
        for c, s in (("_l", 1), ("_r", -1)):
            now = out[I[n + c]] @ r.unit(J[I[e + c]] - J[I[n + c]]); q = r.least(now, np.array([to[0] * s, to[1], to[2]]))
            for x in ([n] if n == "upperarm" else ["forearm", "hand", *(f"{f_}_0{k}" for f_ in r.FINGERS for k in (1, 2, 3))]):
                out[I[x + c]] = q @ out[I[x + c]]
    np.savez(f, R=out, hip=J[I["pelvis"]]); return out, J[I["pelvis"]].copy()


def matrices(ref, k=1.0):
    """The bones' turns and shifts from the measuring pose (k=0) to the stance (k=1)."""
    R, hip = stance(ref); J = r.joints(ref); q = r.to_quat(R); one = np.array([0, 0, 0, 1.0]); q = q * np.where(q[:, 3:] < 0, -1, 1); L = r.locals_(R[None])[0]; L = L * np.where(L[:, 3:] < 0, -1, 1); w = np.clip(L[:, 3], -1, 1); a = np.arccos(w); s = np.where(np.sin(a) > 1e-6, np.sin(a * k) / np.maximum(np.sin(a), 1e-9), k); part = np.concatenate([L[:, :3] * s[:, None], np.cos(a * k)[:, None]], 1); G = r.globals_(part[None]); P = r.places(G, J, hip[None])[0]; del one; return G[0], P - np.einsum("bij,bj->bi", G[0], J)


def bent(x, W, m):
    return np.einsum("pb,pbi->pi", W, np.einsum("bij,pj->pbi", m[0], x) + m[1][None]) if len(x) < 60000 else np.concatenate([bent(a, b, m) for a, b in zip(np.array_split(x, 4), np.array_split(W, 4))])


def straight(x, W, m):
    """Back from a pose to the measuring pose."""
    A = np.einsum("pb,bij->pij", W, m[0]); return np.linalg.solve(A, (x - W @ m[1])[..., None])[..., 0]


class Body:
    """Distances to the trunk (with head and legs) and to the arms, in a pose between k=0 and k=1."""

    def __init__(self, d, k, pad=None):
        W = mh.weights()[:len(d.body)]; arm = d.arm0; names = d.names; m = matrices(d.ref, k); p = bent(d.soft, W, m); t = d.tri0; a = arm[t].mean(1); hand = W[:, [i for i, n in enumerate(names) if any(x in n for x in ("hand", "thumb", "index", "middle", "ring", "pinky"))]].sum(1)[t].mean(1)  # a hand beside the hip would leave its dent in a coat
        name = "drape_%02d_%03d" % (d.ref, round(k * 100))
        if pad:  # (height, how far out its edge lies): a jacket's shoulder pad, thick at the seam, gone a hand's breadth towards the neck, with a firm outer edge
            S = d.S; x = np.abs(d.soft[:, 0]); at = pad[1] * S; lift = pad[0] * S * step(at - .090 * S, at - .012 * S, x) * step(at + .034 * S, at + .008 * S, x) * step(.05, .45, normals(d.soft, d.tri0)[:, 1]) * (d.soft[:, 1] > d.J["clavicle_l"][1] - .09 * S); p = p + lift[:, None] * [0, 1.0, 0]; name += "_pad%d_%d" % (round(pad[0] * 1e4), round(pad[1] * 1e3))
        self.trunk = body_grid(*self.only(p, t[a < .62]), name + "_trunk", True); self.arms = body_grid(*self.only(p, t[(a > .30) & (hand < .6)]), name + "_limbs", True); self.p = p

    @staticmethod
    def only(p, t):
        u = np.unique(t); back = np.full(len(p), -1); back[u] = np.arange(len(u)); return p[u], back[t]


@njit(cache=True, fastmath=True)
def _near(D, low, x, y, z, g):
    n0, n1, n2 = D.shape; a, b, c = (x - low[0]) / CELL, (y - low[1]) / CELL, (z - low[2]) / CELL; i, j, k = int(a), int(b), int(c)
    if i < 0 or j < 0 or k < 0 or i > n0 - 2 or j > n1 - 2 or k > n2 - 2:
        return .06
    u, v, w = a - i, b - j, c - k; d000, d001, d010, d011, d100, d101, d110, d111 = D[i, j, k], D[i, j, k + 1], D[i, j + 1, k], D[i, j + 1, k + 1], D[i + 1, j, k], D[i + 1, j, k + 1], D[i + 1, j + 1, k], D[i + 1, j + 1, k + 1]
    x00, x01, x10, x11 = d000 + (d100 - d000) * u, d001 + (d101 - d001) * u, d010 + (d110 - d010) * u, d011 + (d111 - d011) * u; y0, y1 = x00 + (x10 - x00) * v, x01 + (x11 - x01) * v
    g[0] = (((d100 - d000) * (1 - v) + (d110 - d010) * v) * (1 - w) + ((d101 - d001) * (1 - v) + (d111 - d011) * v) * w); g[1] = (x10 - x00) * (1 - w) + (x11 - x01) * w; g[2] = y1 - y0; l = (g[0] ** 2 + g[1] ** 2 + g[2] ** 2) ** .5 + 1e-12; g[0] /= l; g[1] /= l; g[2] /= l; return y0 + (y1 - y0) * w


@njit(cache=True, fastmath=True)
def _apart(p, q0, thick, start, item, skip_at, skip, size):
    """Points of the cloth that come nearer to each other than its thickness go apart."""
    n = len(p); inv = 1 / thick; key = np.empty(n, np.int64); start[:] = 0
    for i in range(n):
        a, b, c = int(np.floor(p[i, 0] * inv)), int(np.floor(p[i, 1] * inv)), int(np.floor(p[i, 2] * inv)); key[i] = ((a * 73856093) ^ (b * 19349663) ^ (c * 83492791)) & (size - 1); start[key[i] + 1] += 1
    for i in range(size):
        start[i + 1] += start[i]
    fill = start.copy()
    for i in range(n):
        item[fill[key[i]]] = i; fill[key[i]] += 1
    for i in range(n):
        a, b, c = int(np.floor(p[i, 0] * inv)), int(np.floor(p[i, 1] * inv)), int(np.floor(p[i, 2] * inv))
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    k = (((a + da) * 73856093) ^ ((b + db) * 19349663) ^ ((c + dc) * 83492791)) & (size - 1)
                    for s in range(start[k], start[k + 1]):
                        j = item[s]
                        if j <= i:
                            continue
                        x, y, z = p[j, 0] - p[i, 0], p[j, 1] - p[i, 1], p[j, 2] - p[i, 2]; l2 = x * x + y * y + z * z
                        if l2 >= thick * thick or l2 < 1e-14:
                            continue
                        near = False
                        for m in range(skip_at[i], skip_at[i + 1]):
                            if skip[m] == j:
                                near = True; break
                        if near:
                            continue
                        l = l2 ** .5; f = .5 * (thick - l) / l * .8; p[i, 0] -= x * f; p[i, 1] -= y * f; p[i, 2] -= z * f; p[j, 0] += x * f; p[j, 1] += y * f; p[j, 2] += z * f


@njit(cache=True, fastmath=True)
def hang(p, v, e, rest, soft, b, brest, kb, D1, low1, D2, low2, gap, mu, gravity, steps, damp, pin, home, thick, skip_at, skip, size, most):
    """steps small steps. gravity: metres a point falls more in each step (vector); pin: how firmly a point stays at home."""
    n = len(p); g = np.zeros(3); old = p.copy(); start = np.zeros(size + 1, np.int64); item = np.zeros(n, np.int64)
    for s in range(steps):
        for i in range(n):
            for c in range(3):
                old[i, c] = p[i, c]; v[i, c] = min(max(v[i, c] * damp, -most), most); p[i, c] += v[i, c] + gravity[c]
        for k in range(len(e)):
            i, j = e[k, 0], e[k, 1]; x, y, z = p[j, 0] - p[i, 0], p[j, 1] - p[i, 1], p[j, 2] - p[i, 2]; l = (x * x + y * y + z * z) ** .5 + 1e-12; w = .5 * (l - rest[k]) / l * (1. if l > rest[k] else soft)
            p[i, 0] += x * w; p[i, 1] += y * w; p[i, 2] += z * w; p[j, 0] -= x * w; p[j, 1] -= y * w; p[j, 2] -= z * w
        for k in range(len(b)):
            i, j = b[k, 0], b[k, 1]; x, y, z = p[j, 0] - p[i, 0], p[j, 1] - p[i, 1], p[j, 2] - p[i, 2]; l = (x * x + y * y + z * z) ** .5 + 1e-12
            if l < brest[k]:
                w = .5 * (l - brest[k]) / l * kb[k]; p[i, 0] += x * w; p[i, 1] += y * w; p[i, 2] += z * w; p[j, 0] -= x * w; p[j, 1] -= y * w; p[j, 2] -= z * w
        if thick > 0 and s % 4 == 0:
            _apart(p, old, thick, start, item, skip_at, skip, size)
        for i in range(n):
            if pin[i] > 0:
                for c in range(3):
                    p[i, c] += (home[i, c] - p[i, c]) * pin[i]
            for D, low in ((D1, low1), (D2, low2)):
                d = _near(D, low, p[i, 0], p[i, 1], p[i, 2], g)
                if d < gap[i]:
                    q = gap[i] - d
                    if q > .01:
                        q = .01
                    p[i, 0] += g[0] * q; p[i, 1] += g[1] * q; p[i, 2] += g[2] * q; x, y, z = p[i, 0] - old[i, 0], p[i, 1] - old[i, 1], p[i, 2] - old[i, 2]; m = x * g[0] + y * g[1] + z * g[2]; x -= g[0] * m; y -= g[1] * m; z -= g[2] * m; l = (x * x + y * y + z * z) ** .5 + 1e-12; f = min(1., mu * (q + 2e-5) / l); p[i, 0] -= x * f; p[i, 1] -= y * f; p[i, 2] -= z * f
        for i in range(n):
            for c in range(3):
                v[i, c] = p[i, c] - old[i, c]
    return p


def settle(s, body, steps, cloth, g=1.0, thick=True, pin=None, home=None, most=.0012, damp=.985, seed=0):
    """cloth: bend 0..1 how stiff, soft: how much it gives when pushed together, gap: from the skin, mu: friction, weight."""
    if getattr(s, "pull", None) is None:
        e, rest, b, brest = s.lengths(); q = np.random.default_rng(seed); i, j = q.permutation(len(e)), q.permutation(len(b)); n = len(s.p); from scipy import sparse
        A = sparse.csr_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)); B = ((A + A @ A) > 0).tocsr(); s.pull = (e[i].astype(np.int64), rest[i], b[j].astype(np.int64), brest[j], B.indptr.astype(np.int64), B.indices.astype(np.int64), float(np.median(rest)))
    e, rest, b, brest, at, skip, h = s.pull; n = len(s.p); size = 1 << int(np.ceil(np.log2(n * 2))); zone = cloth.get("stiff", None); kb = np.full(len(b), cloth.get("bend", .05)) if zone is None else np.maximum(cloth.get("bend", .05), zone(s)[b].min(1)); gap = np.full(n, cloth.get("gap", .003)) if not callable(cloth.get("gap")) else cloth["gap"](s)
    if cloth.get("foot"):  # room for the shoe
        J = s.d.J; t = np.clip((J["foot_l"][1] + .105 * s.d.S - s.p[:, 1]) / .045, 0, 1); front = np.clip((s.p[:, 2] - J["foot_l"][2] + .02) / .05, 0, 1); gap = gap + cloth["foot"] * t * t * (3 - 2 * t) * (.45 + .55 * front)  # most over the instep, with its tongue and laces
    if cloth.get("rim"):  # bare armholes stand off the fold where chest and arm meet
        hole = np.concatenate([v for k, v in s.edge.items() if k[1] in ("arm_a", "arm_b")]); gap = gap + cloth["rim"] * np.clip(1 - cKDTree(s.p[hole]).query(s.p)[0] / .055, 0, 1)
    v = getattr(s, "v", None); v = np.zeros_like(s.p) if v is None or len(v) != n else v; way = np.array([0, -1.0, 0]) * 9.8 * (1 / 1100.) ** 2 * .45 * g * cloth.get("weight", 1.0)
    hang(s.p, v, e, rest, cloth.get("soft", .6), b, brest, kb, body.trunk[0], body.trunk[1], body.arms[0], body.arms[1], gap, cloth.get("mu", .35), way, steps, damp, np.zeros(n) if pin is None else pin, s.p.copy() if home is None else home, min(.9 * h, cloth.get("thick", .0055)) if thick else 0., at, skip, size, most); s.v = v; return s
