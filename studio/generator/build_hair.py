"""Grooms the haircuts on the neutral head: 640 guides of 20 points a cut, shared roots and 60,000 strands.

Everything lies in the scan's own frame (centimetres, face to +Z). A cut holds the guides of its default comb plus whole
alternatives (other partings, a fringe, more volume); page and game blend them, so every control stays live.
Usage: python3 build_hair.py [cut ...]"""
import json
import math
import os
import sys

import numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree

import pack
import paths

G, K, STRANDS = 640, 20, 60000
OUT = os.path.join(paths.PEOPLE, "hair")
CELL, LOW, SIZE = .6, np.array([-27.0, -46.0, -24.0]), (91, 111, 72)


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def line_height(a):
    """How high the hairline runs at an angle (degrees from straight ahead): measured on the pictures
    of eight of the faces: level over the whole forehead, round at its corner, then nearly upright down the temple to the ear."""
    return 10.3 - 3.6 * step(36, 62, a) - 5.6 * step(53, 78, a)


def inside(p):
    """Centimetres from the hairline into the hair, measured across the line; negative on bare skin."""
    ax = np.abs(p[:, 0]); a = np.degrees(np.arctan2(ax, np.maximum(p[:, 2], .01))); slope = (line_height(a + 1) - line_height(a - 1)) / .30
    d = (p[:, 1] - line_height(a)) / np.sqrt(1 + slope ** 2); u = p[:, 0] * 1.3 + p[:, 2] * .9 - p[:, 1] * .7
    return d + .16 * np.sin(u * 1.9) + .12 * np.sin(u * 5.1 + 1) + .08 * np.sin(u * 13.7 + 2 * np.sin(u * 3))


def scalp(p):
    """How much hair grows at a place of the head, 0..1."""
    ax = np.abs(p[:, 0]); front = step(-.45, 1.2, inside(p))
    t = step(-1.5, -4.5, p[:, 2])
    low = 1.9 - 4.3 * t - .4 * step(4, 0, ax) * t
    back = step(low - .7, low + .9, p[:, 1]); ear = (((ax > 7.6) & (p[:, 1] < 3.3)) | ((ax > 8.0) & (p[:, 1] < 4.9))) & (p[:, 2] > -3.2)
    return np.where(p[:, 2] > 0, front, back) * ~ear


class Head:
    def __init__(self):
        h, a = pack.read(os.path.join(paths.PEOPLE, "library", "core.people"))
        self.p, self.t = a["own"].astype(float), a["skin_triangles"].astype(int)
        q = self.p[self.t]
        n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        self.area = np.linalg.norm(n, axis=1) / 2
        self.n = np.zeros_like(self.p)
        for i in range(3):
            np.add.at(self.n, self.t[:, i], n)
        self.n = unit(self.n)
        self.middle = q.mean(1)
        self.grid()

    def grid(self):
        f = os.path.join(paths.CACHE, "hair_grid.npy")
        if os.path.exists(f):
            self.d = np.load(f)
            return
        r = np.random.default_rng(1)
        near = (self.middle[:, 1] > -52)
        t, a = self.t[near], self.area[near]
        pick = r.choice(len(t), 900000, p=a / a.sum())
        u = np.sort(r.random((len(pick), 2)), 1)
        w = np.stack([u[:, 0], u[:, 1] - u[:, 0], 1 - u[:, 1]], 1)
        p = (self.p[t[pick]] * w[..., None]).sum(1)
        n = unit((self.n[t[pick]] * w[..., None]).sum(1))
        g = np.stack(np.meshgrid(*[LOW[i] + CELL * np.arange(SIZE[i]) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
        d, i = cKDTree(p).query(g, k=8, workers=-1)
        s = np.sign(((g[:, None] - p[i]) * n[i]).sum(-1).mean(1))
        self.d = (d[:, 0] * s).reshape(SIZE)
        y = g[:, 1].reshape(SIZE)
        self.d -= 1.25 * step(-8.5, -13, y)  # room for a collar and the shoulders' cloth
        np.save(f, self.d.astype("f4"))


@njit(cache=True, inline='always')
def mix(x, y, t):
    return x + (y - x) * t


@njit(cache=True, fastmath=True)
def away(D, low, cell, p, out):
    """Distance to the skin at p; out takes its direction."""
    a, b, c = (p[0] - low[0]) / cell, (p[1] - low[1]) / cell, (p[2] - low[2]) / cell
    if a < 0 or b < 0 or c < 0 or a > D.shape[0] - 1.001 or b > D.shape[1] - 1.001 or c > D.shape[2] - 1.001:
        out[0] = out[1] = out[2] = 0
        return 9.0
    i, j, k = int(a), int(b), int(c)
    f, g, h = a - i, b - j, c - k
    m = mix
    x00, x10, x01, x11 = m(D[i + 0, j + 0, k + 0], D[i + 1, j + 0, k + 0], f), m(D[i + 0, j + 1, k + 0], D[i + 1, j + 1, k + 0], f), m(D[i + 0, j + 0, k + 1], D[i + 1, j + 0, k + 1], f), m(D[i + 0, j + 1, k + 1], D[i + 1, j + 1, k + 1], f)
    y0, y1 = m(x00, x10, g), m(x01, x11, g)
    out[0] = m(m(D[i + 1, j + 0, k + 0] - D[i + 0, j + 0, k + 0], D[i + 1, j + 1, k + 0] - D[i + 0, j + 1, k + 0], g), m(D[i + 1, j + 0, k + 1] - D[i + 0, j + 0, k + 1], D[i + 1, j + 1, k + 1] - D[i + 0, j + 1, k + 1], g), h)
    out[1] = m(x10 - x00, x11 - x01, h)
    out[2] = y1 - y0
    l = (out[0] ** 2 + out[1] ** 2 + out[2] ** 2) ** .5 + 1e-9
    out[0] /= l; out[1] /= l; out[2] /= l
    return m(y0, y1, h)


@njit(cache=True, parallel=True, fastmath=True)
def settle(D, low, cell, P, room, stiff, hold, rounds, gravity):
    """Weight, the hair's own stiffness and the hair below it, until it rests. hold: 0..1 pull to the combed place, a point."""
    n, k = P.shape[:2]
    R = P.copy(); V = P.copy()
    L = np.zeros((n, k))
    for i in range(n):
        for j in range(1, k):
            L[i, j] = ((P[i, j] - P[i, j - 1]) ** 2).sum() ** .5
    for i in prange(n):
        g = np.zeros(3)
        for r in range(rounds):
            for j in range(2, k):
                old = P[i, j].copy()
                x = old + (old - V[i, j]) * .90
                x[1] -= gravity
                x += (R[i, j] - x) * hold[i, j]
                V[i, j] = old; P[i, j] = x
            for v in range(3):
                for j in range(2, k):
                    # bending: stay near the straight line on from the last two, turned as combed
                    a = P[i, j - 1] - P[i, j - 2]; b = R[i, j - 1] - R[i, j - 2]; c = R[i, j] - R[i, j - 1]
                    want = P[i, j - 1] + c + (a - b) * .9
                    P[i, j] += (want - P[i, j]) * stiff
                    d = P[i, j] - P[i, j - 1]; l = (d ** 2).sum() ** .5 + 1e-9
                    P[i, j] = P[i, j - 1] + d * (L[i, j] / l)
                    m = room[i, j]
                    w = away(D, low, cell, P[i, j], g)
                    if w < m:
                        P[i, j] += g * (m - w)
                        V[i, j] += (P[i, j] - V[i, j]) * .35
    return P


CROWN = np.array([1.2, 12.6, -6.6])


@njit(cache=True, inline='always')
def ease(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


@njit(cache=True, fastmath=True)
def field(p, g, q, out):
    """Which way hair lies at p, whoever it belongs to: neighbours run side by side. q: sideways, back, down, from the whorl, fringe, outward at the ends."""
    top = ease(6.0, 13.0, p[1])
    x = q[0] * (.22 + .78 * top)
    y = -q[2] * (1 - .85 * top)
    z = -q[1] * (.30 + .70 * top)
    if q[3] > 0:
        a, b, c = p[0] - CROWN[0], p[1] - CROWN[1], p[2] - CROWN[2]
        l = (a * a + b * b + c * c) ** .5 + .6
        a /= l; b /= l; c /= l
        turn = .55 * q[3] * math.exp(-l / 5.0)
        x += q[3] * a + turn * (g[1] * c - g[2] * b)
        y += q[3] * b + turn * (g[2] * a - g[0] * c)
        z += q[3] * c + turn * (g[0] * b - g[1] * a)
    if q[4] > 0:
        f = q[4]
        x = x * (1 - f) + f * p[0] * .035
        y = y * (1 - f) - f * (1 - top) * .9
        z = z * (1 - f) + f * (.25 + .75 * top)
    t = x * g[0] + y * g[1] + z * g[2]
    x -= t * g[0]; y -= t * g[1]; z -= t * g[2]
    l = (x * x + y * y + z * z) ** .5 + 1e-6
    out[0] = x / l; out[1] = y / l; out[2] = z / l


@njit(cache=True, parallel=True, fastmath=True)
def walk(D, low, cell, root, normal, way, length, body, spread, raise_, follow, weight):
    """A guide's combed path. It rises from the skin with the hair that lies below it: the farther from its root, the more there is."""
    n = len(root); sub = 5
    P = np.zeros((n, K, 3))
    for i in prange(n):
        g = np.zeros(3); v = np.zeros(3)
        p = root[i].copy(); ds = length[i] / (K - 1) / sub; s = 0.0
        field(p, normal[i], way[i], v)
        d = v + normal[i] * raise_[i]
        d /= (d[0] ** 2 + d[1] ** 2 + d[2] ** 2) ** .5
        P[i, 0] = p
        for k in range(1, K):
            for _ in range(sub):
                s += ds
                w = away(D, low, cell, p, g)
                near = ease(5.0, 2.0, w) * ease(-1.5, 3.5, p[1])
                if near > 0:
                    field(p, g, way[i], v)
                    r = min(follow[i] * ds * near, .8)
                    m = .04 + body[i] * (1 - math.exp(-s / spread[i]))
                    h = min(max((m - w) * .55, -.6), .6)  # towards its own height
                    for e in range(3):
                        d[e] += (v[e] + g[e] * h - d[e]) * r
                d[1] -= weight[i] * ds * ease(0, 6, s)
                if weight[i] > 0 and p[1] < 1:  # what grows behind the temples falls behind the shoulders, the rest in front
                    e = ease(1, -5, p[1]) * ds
                    front = root[i, 2] > 4.5
                    d[2] += e * .35 * ((.18 if front else -.28) - d[2]); d[0] += e * .35 * ((-.010 if front else -.030) * p[0] - d[0])
                if weight[i] > 0 and way[i, 4] < .3 and p[2] > 3 and p[1] < 9.5 and abs(p[0]) < 8.2:  # hair keeps off the face
                    o = 1.0 if way[i, 0] > 0 else -1.0
                    d[0] += o * ds * .16 * (8.2 - o * p[0]) * ease(3, 6, p[2]); d[2] -= ds * .10 * ease(4, 8, p[2])
                d /= (d[0] ** 2 + d[1] ** 2 + d[2] ** 2) ** .5 + 1e-9
                p += d * ds
                w = away(D, low, cell, p, g)
                m = (.04 + body[i] * (1 - math.exp(-s / spread[i]))) * .85
                if w < m:
                    p += g * (m - w) * .7
            P[i, k] = p
    return P


def growth(p):
    """How thick strands stand: full eight millimetres behind the line, or the forehead looks bald."""
    d = inside(p); q = p.copy(); q[:, 1] += .30 * np.sin(p[:, 0] * 9.1 + 2 * np.sin(p[:, 0] * 3.7)) + .22 * np.sin(p[:, 0] * 23 + p[:, 2] * 7)
    return np.where(p[:, 2] > 0, (.30 * step(-.35, .15, d) + .70 * step(.0, .8, d)) * (scalp(p) > 0), np.clip(scalp(q), 0, 1))


LINES = (-2.3, 0.0, 2.3)  # where hair can be parted


def wobble(z):
    return .07 * np.sin(z * 1.3 + 1) + .05 * np.sin(z * 3.4)


def sector(p):
    """The strip between two partings a place belongs to; behind the whorl there is only one."""
    x = p[:, 0] - wobble(p[:, 2])
    return np.where((p[:, 2] > -6.8) & (p[:, 1] > 7), 1 + sum((x > l).astype(int) for l in LINES), 0)


class Roots:
    """Where hair grows: the same roots for every cut, so strands and guides are tied once. Locks and guides keep to their side of every parting."""

    def __init__(self, head):
        r = np.random.default_rng(7)
        w = scalp(head.middle) * (head.middle[:, 1] > -4) * head.area
        def draw(n, how=scalp):
            out = []
            while sum(len(o[0]) for o in out) < n:
                t = r.choice(len(w), n, p=w / w.sum())
                u = np.sort(r.random((n, 2)), 1)
                b = np.stack([u[:, 0], u[:, 1] - u[:, 0], 1 - u[:, 1]], 1)
                p = (head.p[head.t[t]] * b[..., None]).sum(1)
                ok = r.random(n) < how(p)
                out.append((t[ok], b[ok], p[ok]))
            return [np.concatenate(c)[:n] for c in zip(*out)]
        def even(n, pool, first=()):  # each new one where the last ones are farthest
            t, b, p = draw(pool); far = np.full(len(p), 1e9); pick = []
            for q in first:
                i = int(((p - q) ** 2).sum(1).argmin())
                if ((p[i] - q) ** 2).sum() < .3 and i not in pick:
                    pick.append(i); far = np.minimum(far, ((p - p[i]) ** 2).sum(1))
            while len(pick) < n:
                i = int(far.argmax()) if pick else 0
                pick.append(i); far = np.minimum(far, ((p - p[i]) ** 2).sum(1))
            return t[pick], b[pick], p[pick]
        # guides stand in pairs along the partings
        dt, db, dp = draw(20000); lines = []
        for l in LINES:
            for z in np.arange(-6.4, 9.6, .8):
                for e in (-.38, .38):
                    q = np.array([l + wobble(z) + e, 0, z]); d = np.hypot(dp[:, 0] - q[0], dp[:, 2] - z) + (dp[:, 1] < 7) * 9; i = int(d.argmin())
                    if d[i] < .3:
                        lines.append(dp[i])
        self.t, self.b, self.p = even(G, 14000, lines)
        self.n = unit((head.n[head.t[self.t]] * self.b[..., None]).sum(1))
        self.points = head.t[self.t]
        self.seed = r.random(G); gs = sector(self.p)
        def thick(q):  # hair stands closer where a parting may show the skin
            by = np.min([np.abs(q[:, 0] - l - wobble(q[:, 2])) for l in LINES], axis=0)
            return growth(q) * (1 - .70 * np.where((q[:, 2] > -7.2) & (q[:, 1] > 7), step(.25, .8, by), 1))
        st, sb, sp = draw(STRANDS, thick); ss = sector(sp)
        def nearest(p, s, q, t, extra=0):  # among those of the same strip; sizes differ
            size = extra * r.random(len(q)); out = np.zeros(len(p), int); d, i = cKDTree(q).query(p, k=24)
            d = d - size[i] + 99 * (t[i] != s[:, None]); return i[np.arange(len(p)), d.argmin(1)]
        _, _, lp = even(3600, 30000); ls = sector(lp); _, _, bp = even(460, 9000); bs = sector(bp)
        small = nearest(sp, ss, lp, ls, .16); big = nearest(lp, ls, bp, bs, .5)[small]
        self.st, self.sb, self.sp = st, sb, sp
        d, g = cKDTree(self.p).query(sp, k=9)
        far = d[:, 8:9]; k = np.maximum(1 - d[:, :8] / far, 0) ** 2 / (d[:, :8] + .08); g = g[:, :8]
        own = gs[g] == ss[:, None]; order = np.argsort(-(k + 1e3 * (own & (np.cumsum(own, 1) == 1))), axis=1)[:, :4]  # the nearest of its own strip comes first
        rows = np.arange(STRANDS)[:, None]; self.g = g[rows, order]; k = k[rows, order]; k = np.maximum(k, 1e-4)
        self.w = k / k.sum(1, keepdims=True)
        self.edge = np.clip(growth(sp) * 1.15, 0, 1)
        self.to_lock, self.to_big = lp[small] - sp, bp[big] - sp
        self.seeds = np.stack([r.random(STRANDS), r.random(len(lp))[small], r.random(STRANDS), self.edge], 1)
        self.big_seeds = np.stack([r.random(len(bp))[big], r.random(len(bp))[big], r.random(STRANDS), r.random(STRANDS)], 1)
        self.sn = unit((head.n[head.t[st]] * sb[..., None]).sum(1))
        o = r.permutation(STRANDS)
        for a in ("st", "sb", "sp", "g", "w", "to_lock", "to_big", "seeds", "big_seeds", "sn"):
            setattr(self, a, getattr(self, a)[o])
        self.spoints = head.t[self.st]
        # how far each guide stands from the lower edge of the hair (nape, ears, sideburns)
        q = head.middle[(scalp(head.middle) < .3) & (head.middle[:, 1] < 6.5) & (head.middle[:, 1] > -8) & ((np.abs(head.middle[:, 0]) > 5.9) | (head.middle[:, 2] < 0))]
        self.edge_low = cKDTree(q).query(self.p)[0]


# Centimetres. body: thickness of the hair where it has all come together; spread: how far from the root that takes; raise_: how it leaves the skin;
# follow: how closely it keeps to the comb; bind / clump: big and small locks; drift: how freely the big locks run.
BASE = dict(kind="fall", length=30, side_length=None, body=1.6, side_body=None, spread=7, raise_=.35, follow=.55, weight=.05, back=.35, across=1.0, down=1.0, whorl=0, part=0.0,
            stiff=.05, hold=.02, clump=.6, bind=.45, drift=.5, wave=0, wave_step=9, curl=0, curl_step=4, frizz=.05, points=20, share=1.0, taper=.55, width=1.0, firm=.05)
LEFT, RIGHT = LINES[2], LINES[0]
CUTS = {
    "long_straight": dict(name="Longo liso", length=42, body=1.5, part=0.0, back=.55, wave=.10, wave_step=17, clump=.42, bind=.35, drift=.45, partings=1, layers=.22),
    "long_wavy": dict(name="Longo ondulado", length=41, body=2.0, part=LEFT, back=.5, wave=.80, wave_step=9.5, clump=.66, bind=.55, drift=.8, frizz=.07, points=34, partings=1, layers=.35),
    "curly": dict(name="Cacheado", length=30, body=3.0, spread=5, raise_=.8, part=LEFT, back=.4, wave=.35, wave_step=8, curl=.62, curl_step=3.2, clump=.92, bind=.35, drift=1.0, frizz=.09, points=52, share=.75, partings=1, layers=.45, firm=.10),
    "afro": dict(name="Crespo redondo", kind="round", length=11.5, body=0, curl=.24, curl_step=1.05, clump=.55, bind=.12, drift=.25, frizz=.34, points=52, share=1.0, stiff=.5, hold=.4, firm=.55, width=1.0),
    "bob": dict(name="Chanel", length=24, body=1.7, part=LEFT, back=.30, wave=.05, clump=.40, bind=.25, drift=.25, frizz=.035, cut=-5.0, partings=1, firm=.10, taper=.12),
    "shoulder": dict(name="Médio repicado", length=31, body=1.9, part=0.0, back=.45, wave=.42, wave_step=11, clump=.62, bind=.6, drift=.8, frizz=.06, points=26, cut=-11.5, partings=1, layers=.45),
    "pixie": dict(name="Curtinho feminino", kind="short", length=7.5, side_length=3.4, low=(.9, .75), body=1.5, side_body=.6, spread=4, raise_=.55, back=.10, across=1.0, part=LEFT, wave=.10, wave_step=8, clump=.6, bind=.55, drift=.35, frizz=.05, stiff=.35, hold=.30, partings=1, firm=.35),
    "ponytail": dict(name="Rabo de cavalo", kind="tie", length=44, tie=[0, 8.6, -11.8], body=.55, wave=.20, wave_step=13, clump=.5, bind=.35, drift=.25, frizz=.05, points=26, firm=.05),
    "bun": dict(name="Coque", kind="bun", length=44, tie=[0, 6.6, -11.5], body=.50, wave=0, clump=.45, bind=.35, drift=.10, frizz=.05, points=34, firm=.95, stiff=1, hold=1),
    "side_part": dict(name="Social de lado", kind="short", length=7.8, side_length=2.2, low=(.45, .42), body=1.7, side_body=.35, spread=3.5, raise_=.6, back=.75, across=1.0, part=LEFT, clump=.5, bind=.5, drift=.22, frizz=.035, wave=.05, wave_step=9, stiff=.35, hold=.35, partings=1, firm=.45),
    "slick_back": dict(name="Para trás", kind="short", length=10.5, side_length=3.2, low=(.5, .50), body=1.5, side_body=.45, spread=4, raise_=.6, part=None, back=2.2, across=0, down=.8, clump=.5, bind=.55, drift=.20, frizz=.03, wave=.10, wave_step=9, stiff=.35, hold=.35, firm=.45),
    "fade": dict(name="Degradê com volume", kind="short", length=5.0, side_length=1.0, low=(.10, .16), body=2.6, side_body=.12, spread=2.6, raise_=2.6, follow=.16, part=None, back=.9, across=0, whorl=.45, clump=.62, bind=.6, drift=.35, frizz=.06, wave=.20, wave_step=6, stiff=.5, hold=.5, firm=.6),
    "curly_top": dict(name="Cachos curtos", kind="short", length=6.4, side_length=1.0, low=(.12, .20), body=2.8, side_body=.15, spread=2.6, raise_=1.6, follow=.25, part=None, back=0, across=0, whorl=1, clump=.88, bind=.35, drift=.5, curl=.38, curl_step=2.0, frizz=.12, points=40, share=.85, stiff=.5, hold=.5, firm=.55),
    "buzz": dict(name="Raspado", kind="short", length=.75, side_length=.55, low=(.25, .15), body=.5, side_body=.4, spread=1, raise_=1.0, part=None, back=0, across=0, whorl=1, clump=.03, bind=0, drift=0, frizz=.02, points=5, stiff=1, hold=1, firm=1, width=.9),
}


class Comb:
    def __init__(self, head, roots):
        self.head, self.r = head, roots
        self.D = head.d.astype("f8")

    def comb(self, c, part, fringe=0.0, volume=1.0):
        r = self.r
        p, n = r.p, r.n
        x, y, z = p.T
        top = step(7.5, 11.5, y)
        body_top = c["body"] * volume
        if c["kind"] == "round":
            # a ball of hair: longer where the head is flatter, so the outline is round
            out = unit(p - np.array([0, 4.2, -1.8]))
            ball = np.array([0, 5.6, -2.2]) + out * np.array([14.0, 15.2, 14.4]) * (.78 + .20 * (c["length"] / 11.5)) * (.9 + .1 * volume)
            t = np.linspace(0, 1, K)[None, :, None]
            a = p[:, None] + n[:, None] * (t * 3) * (1 - t)
            return a + (ball - p)[:, None] * t, np.full(G, 2, "u1")
        if c["kind"] in ("tie", "bun"):
            return self.tied(c, np.full(G, float(c["length"])), body_top), np.full(G, 2, "u1")
        short = c["kind"] == "short"
        whole = part is None
        line = 0 if whole else part
        d = x - line - wobble(z)
        group = np.full(G, 2, "u1") if whole else np.where((z < -6.8) | (y < 7), 2, (d > 0)).astype("u1")
        side = 0 * x if whole else np.where((z < -6.8) | (y < 7), np.tanh(x / 2.5), np.where(d > 0, 1.0, -1.0))
        way = np.zeros((G, 6))
        behind = step(-4.5, -9.0, z)  # at the back of the head hair falls straight
        way[:, 0] = side * c["across"] * (1 - .8 * behind); way[:, 1] = c["back"]; way[:, 2] = c["down"]; way[:, 3] = c["whorl"]
        length = np.full(G, float(c["length"])); body = np.full(G, body_top)
        if short:
            low = c["side_length"]; a, k = c["low"]  # clipped shorter and shorter towards nape and ears
            sides = np.minimum(low + 0 * x, a + k * r.edge_low)
            over = step(5.6, 11.6, y + .10 * np.maximum(z, 0)) * step(-10.0, -4.5, z)
            length = sides * (1 - over) + length * over
            body = c["side_body"] * volume * (1 - over) + body * over
        if c.get("layers"):
            length = length * (1 - c["layers"] * step(6, 14, y) * (1 - .35 * step(2, 8, z)))
        f = np.zeros(G)
        if fringe:
            f = fringe * step(2.5, 5.5, z) * step(6.8, 8.0, y) * step(6.4, 4.8, np.abs(x)); way[:, 4] = f
            body = np.where(f > .3, .9, body); group = np.where(f > .3, 2, group).astype("u1")
        raise_ = np.full(G, float(c["raise_"]))
        if short:
            raise_ = c["raise_"] * over + .45 * (1 - over)
        if not whole:  # by the parting hair lies down first and rises farther out
            by = step(3.5, .3, np.abs(d)) * (group < 2); raise_ = raise_ * (1 - .55 * by)
        P = walk(self.D, LOW, CELL, p, n, way, np.maximum(length, .1), np.minimum(body, .12 + length * .55), np.full(G, float(c["spread"])), raise_, np.full(G, float(c["follow"])), np.full(G, .0 if short else c["weight"]))
        s = np.cumsum(np.linalg.norm(np.diff(P, axis=1, prepend=P[:, :1]), axis=2), 1)
        room = (.04 + np.minimum(body, .12 + length * .55)[:, None] * (1 - np.exp(-s / c["spread"]))) * .85
        t = np.linspace(0, 1, K)[None]
        hold = np.maximum(c["hold"], .30 * np.exp(-t * 7)) * np.ones((G, 1))
        P = settle(self.D, LOW, CELL, P, room, c["stiff"], hold, 30 if short else 260, .001 if short else .022)
        if fringe:
            P = self.trim(P, np.full((G, 1), 5.3) + .02 * x[:, None] ** 2 * -1, only=f > .3)
        if "cut" in c:  # one straight cut all round, a little longer in front
            P = self.trim(P, c["cut"] + (-1.4 * step(-6, 6, P[:, :, 2]) if c["cut"] > -8 else 0) * np.ones((G, 1)), only=f <= .3)
        if not short:  # what falls in front of a shoulder and what falls behind it never blend
            group = group | np.where(P[:, -1, 1] > -9, 0, np.where(z > 4.5, 4, 8)).astype("u1")
        return P, group

    def trim(self, P, level, only=None):
        """Cuts every guide where it passes below the level and lays its points out again."""
        out = P.copy(); level = np.broadcast_to(level, P.shape[:2])
        for i in range(G):
            if only is not None and not only[i]:
                continue
            b = np.flatnonzero(P[i, :, 1] < level[i])
            if len(b) and b[0] > 1:
                j = b[0]; a = P[i, j - 1, 1] - level[i, j - 1]; e = level[i, j] - P[i, j, 1]
                t = np.linspace(0, j - 1 + max(a, 0) / max(a + e, 1e-6), K)
                out[i] = np.stack([np.interp(t, np.arange(K), P[i, :, k]) for k in range(3)], 1)
        return out

    def tied(self, c, length, body):
        r = self.r
        p, seed = r.p, r.seed
        tie = np.array(c["tie"], float)
        M = 8  # points from the root to the tie, the same on every guide, so strands meet there
        t = np.linspace(0, 1, M)[None, :, None]
        P = p[:, None] * (1 - t) + tie * t
        way = np.linalg.norm(p - tie, axis=1)[:, None] * t[..., 0]
        room = .04 + body * (1 - np.exp(-way / 5)) + .7 * step(.6, 1, t[..., 0])
        g = np.zeros(3)
        for _ in range(80):
            P[:, 1:-1] += .5 * (.5 * (P[:, :-2] + P[:, 2:]) - P[:, 1:-1])
            for i in range(G):
                for j in range(1, M - 1):
                    w = away(self.D, LOW, CELL, P[i, j], g)
                    P[i, j] += g * (room[i, j] - w) * (1 if w < room[i, j] else .5)
        rng = np.random.default_rng(3)
        a, q = rng.random(G) * 2 * np.pi, np.sqrt(rng.random(G))
        out = unit(np.array([0, .35, -1.0])); u = np.array([1.0, 0, 0]); v = np.cross(out, u)
        spread = (u[None] * np.cos(a)[:, None] + v[None] * np.sin(a)[:, None]) * q[:, None]
        P[:, -1] = tie + spread * .55
        N = K - M
        if c["kind"] == "bun":
            s = np.arange(1, N + 1)[None] / N
            turn = a[:, None] + s * 2 * np.pi * 1.15
            tube = rng.random(G)[:, None] * 2 * np.pi + s * 4.0
            R, rad = 2.0, 1.55 * np.sqrt(rng.random(G))[:, None] * .55 + .75
            grow = step(0, .25, s)
            ring = R * grow + rad * np.cos(tube) * grow + .5 * (1 - grow)
            c0 = tie + out * 1.7
            tail = c0 + (u * np.cos(turn)[..., None] + v * np.sin(turn)[..., None]) * ring[..., None] + out * ((rad * np.sin(tube)) * grow - 1.2 * (1 - grow))[..., None]
            return np.concatenate([P, tail], 1)
        L = np.maximum(length - np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1) * .6, 14) / N
        X = [P[:, -1]]
        d = unit(out + spread * .22)
        for j in range(N):
            d = unit(d + np.array([0, -.42, 0]) * (1.2 if j < 4 else .6) + spread * (.05 if j < 3 else -.035))
            X.append(X[-1] + d * L[:, None])
        P = np.concatenate([P, np.stack(X[1:], 1)], 1)
        s = np.arange(K)
        hold = np.where(s < M, 1.0, .03 + .3 * np.exp(-(s - M) * .8))[None] * np.ones((G, 1))
        room = np.where(s < M, -1.0, .4 + 1.5 * step(M, K, s))[None] * np.ones((G, 1)) * (1 + (seed[:, None] - .5))
        return settle(self.D, LOW, CELL, P, room, .10, hold, 160, .02)


def anchors(head, many=(230, 80)):
    """Well spread places of the head and of the shoulders; page and game read from them how a person differs from the neutral one."""
    out = []
    for n, on in zip(many, (head.middle[:, 1] > -8, (head.middle[:, 1] <= -8) & (head.middle[:, 1] > -42))):
        use = np.unique(head.t[on]); far = head.p[use]; pick = [int(far[:, 1].argmax())]; d = np.full(len(far), 1e9)
        for _ in range(n - 1):
            d = np.minimum(d, ((far - far[pick[-1]]) ** 2).sum(1)); pick.append(int(d.argmax()))
        out.append(use[pick])
    return np.concatenate(out).astype("u4")


def ties(head, anchor, P, reach=5.0, many=12):
    """What the smooth bend leaves over at the anchors is taken along by the hair near them, less with every centimetre."""
    d, i = cKDTree(head.p[anchor]).query(P.reshape(-1, 3), k=many); w = np.clip(1 - (d / reach) ** 2, 0, 1) ** 2; w = w / (w.sum(1, keepdims=True) + .25)
    return dict(anchor=anchor, tie=i.astype("u2"), tie_share=np.round(w * 255).astype("u1"))


def write_roots(head, r):
    side = lambda v, s: np.clip(np.round(v * s), -32767, 32767).astype("i2")
    pack.write(os.path.join(OUT, "roots.people"), dict(
        guide_point=r.points.astype("u4"), guide_share=r.b.astype("f4"), guide_seed=r.seed.astype("f4"),
        strand_guide=r.g.astype("u2"), strand_share=np.round(r.w * 65535).astype("u2"), strand_offset=side(r.sp - (r.p[r.g] * r.w[..., None]).sum(1), 2000),
        strand_lock=side(r.to_lock, 2000), strand_seed=np.round(r.seeds * 255).astype("u1"), strand_normal=np.round(r.sn * 127).astype("i1"),
        strand_big=side(r.to_big, 2000), big_seed=np.round(r.big_seeds * 255).astype("u1"),
        grid=np.clip(np.round(head.d.transpose(2, 1, 0) * 1000), -32000, 32000).astype("i2")),
        kind="hair_roots", guides=G, points=K, strands=STRANDS, offset_step=.0005, grid_low=LOW.tolist(), grid_cell=CELL, grid_size=list(SIZE), grid_step=.001)


def cut(head, comb, name):
    c = dict(BASE, **CUTS[name])
    P, group = comb.comb(c, c["part"])
    sets, tags = [P], [group]
    names = ["base"]
    def more(label, *a, **k):
        q, g = comb.comb(c, *a, **k)
        sets.append(q); tags.append(g); names.append(label)
    if c.get("partings"):
        for label, x in (("left", LEFT), ("middle", 0.0), ("right", RIGHT)):
            more(label, x)
    if c["kind"] == "fall":
        more("fringe", c["part"], fringe=1.0)
    if c["kind"] != "bun":
        more("full", c["part"], volume=1.8)
    q = np.stack(sets)
    keep = {k: c[k] for k in ("name", "kind", "clump", "wave", "wave_step", "curl", "curl_step", "frizz", "points", "share", "taper", "width", "firm", "body", "spread", "bind", "drift")}
    out = os.path.join(paths.CACHE, "combed"); os.makedirs(out, exist_ok=True)  # the tied ones are only the way for build_scan_hair.py
    size = pack.write(os.path.join(out, name + ".people"), dict(guides=np.clip(np.round(q * 500), -32767, 32767).astype("i2"), group=np.stack(tags).astype("u1"),
                      **ties(head, anchors(head), q[0])), step=.002, sets=names, tail_from=8 if c["kind"] in ("tie", "bun") else 0, style=keep, cut=name, **{"class": "hair"})
    print(name, names, size)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    head = Head()
    roots = Roots(head)
    write_roots(head, roots)
    comb = Comb(head, roots)
    for k in (sys.argv[1:] or CUTS):
        cut(head, comb, k)
