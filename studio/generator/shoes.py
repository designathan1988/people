"""Shoes built on each dummy's own foot: sole, upper, lining, laces, and their picture drawn seam by seam.

An upper is a sheet that runs from the sole's edge to the opening; its picture is that sheet laid flat. Left and right share one picture.
Soles are one to one and a half centimetres longer than the foot and hardly wider, those of dress shoes no wider at all.
Usage: python3 shoes.py [name ...]"""
import os
import sys

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import cloth
import headfit
import pack
from sewing import OUT, other
from tailor import step

SIZE, METRES = 1024, .80
N, UP = 52, 13  # points round the foot, rings from the sole to the opening
FITS = dict(f=0, m=8, g=6, b=14)


class Foot:
    """The left foot in its own frame: s along the length (0 heel, 1 toes), w across (towards the outside is positive), y up."""

    def __init__(self, d):
        self.d = d
        p = d.p[d.used]; J = d.J
        f = p[(p[:, 0] > 0) & (p[:, 1] < J["foot_l"][1] * 1.02) & (np.abs(p[:, 0] - J["foot_l"][0]) < .14)]
        z0, z1 = f[:, 2].min(), f[:, 2].max()
        a, b = f[f[:, 2] < z0 + .05 * (z1 - z0) + .01], f[np.abs(f[:, 2] - z0 - .72 * (z1 - z0)) < .01]
        o = np.array([(a[:, 0].min() + a[:, 0].max()) / 2, 0, z0]); t = np.array([(b[:, 0].min() + b[:, 0].max()) / 2, 0, z0 + .72 * (z1 - z0)])
        self.az = (t - o) / np.linalg.norm(t - o); self.ax = np.array([self.az[2], 0, -self.az[0]])
        self.o = o; q = f - o; s = q @ self.az; self.o = o + self.az * s.min(); self.L = np.ptp(s)
        s, w = self.to(f)[:, :2].T
        self.k = self.L / .247  # sizes in the patterns are those of an adult foot
        sole = f[:, 1] < .055 * self.k
        g = np.linspace(0, 1, 60); lo, hi = np.zeros(60), np.zeros(60)
        for i, x in enumerate(g):
            m = sole & (np.abs(s - x) < .03); lo[i], hi[i] = w[m].min(), w[m].max()
        self.g, self.lo, self.hi = g, ndimage.gaussian_filter1d(lo, 2.2), ndimage.gaussian_filter1d(hi, 2.2)
        self.grid, self.low = d.D, d.low

    def to(self, p):
        q = p - self.o
        return np.stack([q @ self.az / self.L if hasattr(self, "L") else q @ self.az, q @ self.ax, p[..., 1]], -1)

    def back(self, s, w, y):
        return self.o + np.asarray(s)[..., None] * self.L * self.az + np.asarray(w)[..., None] * self.ax + np.asarray(y)[..., None] * np.array([0, 1.0, 0])

    def away(self, p):
        sh = p.shape; p = p.reshape(-1, 3); g = np.zeros(3); d = np.zeros(len(p)); n = np.zeros_like(p)
        for i in range(len(p)):
            d[i] = cloth.away(self.grid, self.low, cloth.CELL, p[i], g); n[i] = g
        return d.reshape(sh[:-1]), n.reshape(sh)


def ring_even(c, n):
    c = np.concatenate([c, c[:1]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, c[:, i]) for i in range(c.shape[1])], 1)


def outline(f, room, toe, point, side=None):
    """The sole's outline (s, w), from the heel's back round the outside, the toes and the inside."""
    k = f.k
    c, h = (f.hi + f.lo) / 2, (f.hi - f.lo) / 2 + (room if side is None else side) * k
    s = np.linspace(0, 1, 90)
    L0, L1 = -room * k / f.L, 1 + toe * k / f.L
    x = L0 + (L1 - L0) * s
    half = np.interp(np.clip(x, .10, .80), f.g, h); mid = np.interp(np.clip(x, 0, .92), f.g, c)
    half = half * np.sqrt(np.clip(1 - ((.16 - s) / .16).clip(0) ** 2.2, 0, 1)) * np.clip(1 - ((s - .70) / .30).clip(0) ** point, 0, 1) ** (1 / 1.9)
    q = np.concatenate([np.stack([x, mid + half], 1), np.stack([x, mid - half], 1)[-2:0:-1]])
    q[:, 0] *= f.L; q = ring_even(q, N * 4)
    for _ in range(10):
        q = .5 * q + .25 * (np.roll(q, 1, 0) + np.roll(q, -1, 0))
    q = np.roll(q, -np.argmin(q[:, 0] + np.abs(q[:, 1] - np.interp(0, f.g, c)) * .2), 0); q = ring_even(q, N)
    q[:, 0] /= f.L
    return q


class Style:
    room, toe, point = .0045, .004, 2.6
    side = .0022  # how much wider than the foot the sole is, each side
    top = .020  # where the upper meets the sole
    front, y_front, y_side, y_back = .50, .090, .058, .082  # the opening
    gap, collar, snug = .0045, .003, .75
    heel, arch, spring, flare, welt = 0.0, 0.0, .006, .000, .0
    wedge = 0.0
    laces = 0; lace_from, lace_to, lace_w = .54, .74, .020
    bow = True
    box = .012
    look = {}

    def draw(self, D):
        pass


def height(st, f, s):
    """Ground side of the sole, and its upper side."""
    k = f.k
    low = st.heel * k * (step(.27, .30, s) * (1 - step(.44, .62, s))) + st.spring * k * step(.74, 1.03, s) ** 1.0
    high = st.top * k + st.wedge * k * (1 - step(.25, .75, s)) + st.spring * k * .8 * step(.74, 1.03, s)
    return low, high


def upper(st, f):
    """Rings (UP, N, 3) from the sole's edge to the opening, and the coordinates they stand for."""
    k = f.k
    q = outline(f, st.room, st.toe, st.point, st.side); _, y0 = height(st, f, q[:, 0])
    u = np.arange(N) / N * 2 * np.pi
    # the opening
    b = (1 - np.cos(u)) / 2
    leg = f.to(f.d.J["foot_l"][None] * [1, 0, 1])[0]
    s = .035 + (st.front - .035) * b; w = leg[1] * (1 - b) + np.interp(st.front, f.g, (f.lo + f.hi) / 2 + .002) * b + np.sin(u) * .034 * k
    y = (st.y_back * (1 - b) + st.y_front * b) * k - (st.y_back * .5 + st.y_front * .5 - st.y_side) * k * np.sin(b * np.pi) ** 1.0
    o = f.back(s, w, y)
    for _ in range(30):
        d, n = f.away(o); n[..., 1] *= .15 if st.y_front > .11 else .8
        o += n * (st.gap * .8 - d)[..., None] * .5; o = .8 * o + .1 * (np.roll(o, 1, 0) + np.roll(o, -1, 0))
        e = np.stack([y], -1); o[:, 1] += (e[:, 0] - o[:, 1]) * (.5 if st.y_front > .11 else .25 * (1 - b))
    if st.y_front < .11:  # the rim lies on the foot, also in the tight bow over the toes
        for _ in range(14):
            d, n = f.away(o); o += n * (st.gap * .8 - d)[..., None] * (.6 * step(.25, .6, b))[:, None]
    base = f.back(q[:, 0], q[:, 1], y0)
    h = np.linspace(0, 1, UP)
    x = base[None] * (1 - h)[:, None, None] + o[None] * h[:, None, None]
    rise = (np.sin(np.minimum(h, .5) * np.pi) * step(1.0, .65, h))[:, None] * .020 * k * step(.45, 1.0, q[:, 0])[None]
    x[..., 1] += rise
    toe = step(.72, .98, q[:, 0])[None] * (1 - h)[:, None]
    gap = (st.gap + st.box * k * toe * .5)
    for it in range(90):
        a = .5 * (x[2:] + x[:-2]); r = .5 * (np.roll(x, 1, 1) + np.roll(x, -1, 1))[1:-1]
        x[1:-1] += .55 * (.62 * a + .38 * r - x[1:-1])
        if it % 3 == 2 or it > 84:
            d, n = f.away(x[1:-1]); g = gap[1:-1]
            s_ = f.to(x[1:-1])[..., 0]
            pull = st.snug * (1 - step(.62, .85, s_)) * step(.05, .3, h[1:-1, None])
            x[1:-1] += n * np.where(d < g, g - d, (g - d) * pull)[..., None] * np.minimum(1, .9)
        x[1, :, 1] = np.maximum(x[1, :, 1], base[:, 1] + .004 * k)
        # walls stand upright on the sole
        c = f.to(x[1]); x[1] = f.back(c[:, 0] * .5 + q[:, 0] * .5, c[:, 1] * .4 + q[:, 1] * .6, c[:, 2])
    return x, q


def grid(rows, cols, shift=0, wrap=True):
    i = np.arange(rows * cols).reshape(rows, cols); j = np.roll(i, -1, 1) if wrap else i[:, 1:]; i = i if wrap else i[:, :-1]
    a, b, c, d = i[:-1], j[:-1], j[1:], i[1:]
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]) + shift


class Drawing:
    """What the sheets of the shoe look like: height in metres, distance to a seam, zone, metal, shade."""

    def __init__(self, shape, s, w, y, along, k):
        self.s, self.w, self.y, self.along, self.k = s, w, y, along, k
        self.h = np.zeros(shape); self.seam = np.full(shape, .025); self.zone = np.zeros(shape); self.metal = np.zeros(shape); self.shade = np.full(shape, .8)

    def panel(self, inside, raise_=.0007, zone=None, seam=True, double=False):
        """A layer sewn on: inside > 0 metres from its edge."""
        self.h += raise_ * step(-.0004, .0006, inside); self.shade -= .16 * np.exp(-((inside + .0010) / .0012) ** 2)
        if seam:
            self.stitch(inside - .0024)
            if double:
                self.stitch(inside - .0052)
        if zone is not None:
            self.zone = np.where(inside > 0, zone, self.zone)

    def stitch(self, d):
        self.h -= .00035 * np.exp(-(d / .0007) ** 2); run = (self.along * 330) % 1
        self.h += .0004 * np.exp(-(d / .0005) ** 2) * (run > .35); self.seam = np.minimum(self.seam, np.abs(d))

    def groove(self, d, deep=.0008, wide=.0009):
        self.h -= deep * np.exp(-(d / wide) ** 2); self.shade -= .25 * np.exp(-(d / wide) ** 2)


def build(name, st, fold=True):
    pos, first = {}, None
    for key, ref in FITS.items():
        f = Foot(other(ref)); x, q = upper(st, f); k = f.k
        low, high = height(st, f, q[:, 0])
        c = q.copy(); mid = np.stack([np.clip(q[:, 0], .12, .86), np.interp(np.clip(q[:, 0], .1, .9), f.g, (f.hi + f.lo) / 2)], 1)
        out = q - mid; out[:, 0] *= f.L; out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9); out[:, 0] /= f.L
        ring = lambda grow, y: f.back(q[:, 0] + out[:, 0] * grow * k, q[:, 1] + out[:, 1] * grow * k, y)
        fl = st.flare
        side = np.stack([ring(-.003 + fl, low + .0003), ring(.0008 + st.welt + fl, low + .0022 * k), ring(.0012 + st.welt + fl * .5, (low + high) / 2), ring(.0012 + st.welt, high - .0006), ring(-.0006, high + .0010 * k)])
        # the lining goes down inside the opening
        o = x[-1]; d, n = f.away(o); lip = o + n * (st.collar * .0) + [0, .0014 * k, 0]
        inn = []
        for deep, g_ in ((.004, .0005), (.022, .0002)):
            z = o - n * (d - g_)[:, None] + (x[-3] - o) * 0; z = z + np.array([0, -deep * k, 0]); dd, nn = f.away(z); inn.append(z + nn * (g_ - dd)[:, None])
        if st.collar:  # a padded edge
            for r_, a_ in ((-2, .8), (-3, 1.0), (-4, .5)):
                x[r_] += n * st.collar * a_ * (.4 + .6 * (1 - step(.3, .5, q[:, 0]))[:, None])
        bottom = np.concatenate([side[0], f.back(mid[:, 0], mid[:, 1], low + .0003)])
        parts = [("upper", x), ("side", side), ("lining", np.stack([x[-1], (x[-1] + inn[0]) / 2 + (lip - o), inn[0], inn[1]])), ("bottom", bottom.reshape(2, N, 3))]
        lace = laces(st, f, x) if st.laces else []
        if st.laces or getattr(st, "tongue", False):
            lace = [tongue(st, f, x)] + lace
        lace += st.extra(f, x) if hasattr(st, "extra") else []
        pos[key] = np.concatenate([p.reshape(-1, 3) for _, p in parts] + [p.reshape(-1, 3) for _, p in lace])
        if key == "f":
            first = (f, x, q, side, parts, lace)
    f, x, q, side, parts, lace = first
    return finish(name, st, f, parts, lace, pos)


def on_vamp(f, x):
    fine = ndimage.zoom(np.concatenate([x, x[:, :1]], 1), (6, 4, 1), order=1).reshape(-1, 3); c = f.to(fine); tree = cKDTree(c[:, :2] * [f.L, 1])
    # height of the shoe's top at (s, w)
    def g(s, w):
        _, i = tree.query(np.stack([np.asarray(s) * f.L, np.asarray(w)], -1), k=12)
        return np.sort(c[:, 2][i], -1)[..., -6:].mean(-1)
    return g


def middle(f, s):
    return np.interp(s, f.g, f.lo * .52 + f.hi * .48)


def strip(f, line, half, lift, cross, n=5):
    """A flat band along a line of points; cross: its direction across, unit."""
    u = np.linspace(-1, 1, n)
    return np.stack([line + cross * half * a + np.array([0, 1.0, 0]) * lift * (1 - a * a) for a in u], 1)


def tongue(st, f, x):
    k = f.k; g = on_vamp(f, x)
    s = np.linspace(st.front - .055, st.front + .035, 6); rows = []
    top = getattr(st, "tongue_up", .016)
    for i, a in enumerate(s):
        w = middle(f, a) + np.linspace(-1, 1, 7) * .024 * k; r = f.back(np.full(7, a), w, g(np.full(7, max(a, st.front + .004)), w) + .0015)
        t = 1 - i / 5
        r = r + (np.array([0, top * k, 0]) - f.az * .004 * k) * t; r[:, 1] -= .005 * k * np.linspace(-1, 1, 7) ** 2
        rows.append(r)
    p = np.stack(rows)
    return ("tongue", np.concatenate([p, (p[::-1] - [0, .003 * k, 0] - f.az * .003 * k)]))


def laces(st, f, x):
    k = f.k; g = on_vamp(f, x); out = []; n = st.laces; s = np.linspace(st.lace_from, st.lace_to, n); hw = st.lace_w * k
    band = .0030 * k
    def bar(s0, s1, up):
        u = np.linspace(-1, 1, 9); a = s0 + (s1 - s0) * (u + 1) / 2; w = middle(f, a) + u * hw
        l = f.back(a, w, g(a, w) + (.0014 + up * np.cos(u * np.pi / 2)) * k)
        return ("lace", strip(f, l, band, .0012 * k, f.az, 4))
    for i in range(n):
        out.append(bar(s[i], s[i], .0010))
        if i + 1 < n:
            out.append(bar(s[i], s[i + 1], .0016)); out.append(bar(s[i + 1], s[i], .0024))
    if st.bow:
        a = st.lace_from - .012; c = f.back(np.array([a]), np.array([middle(f, a)]), np.array([g(a, middle(f, a)) + .004 * k]))[0]
        for sx in (-1, 1):
            t = np.linspace(0, 1, 10)
            lo = np.stack([a + .02 * np.sin(t * 2 * np.pi) + .045 * np.sin(t * np.pi), middle(f, a) + sx * (.034 * k * np.sin(t * np.pi))], 1)
            l = f.back(lo[:, 0], lo[:, 1], np.maximum(g(lo[:, 0], lo[:, 1]) + .003 * k, c[1] * (1 - np.sin(t * np.pi)) + 0)); out.append(("lace", strip(f, l, band * .9, .001 * k, np.array([0, .75, .35]), 4)))
            t = np.linspace(0, 1, 7); en = np.stack([a + .11 * t, middle(f, a) + sx * (.004 + .030 * t ** .8) * k], 1)
            l = f.back(en[:, 0], en[:, 1], g(en[:, 0], en[:, 1]) + .003 * k + .002 * np.sin(t * np.pi)); out.append(("lace", strip(f, l, band * .8, .001 * k, f.ax * sx * .3 + f.az * .9, 4)))
        u = np.linspace(-1, 1, 5); l = c + f.ax * u[:, None] * .006 * k; out.append(("lace", strip(f, l, .0055 * k, .003 * k, f.az, 4)))
    return out


def finish(name, st, f, parts, lace, pos):
    k = f.k
    px = SIZE / METRES
    # --- sheets on the picture: (x, y, w, h) in metres
    x = parts[0][1]; per = np.linalg.norm(np.roll(x[0], -1, 0) - x[0], axis=1).sum(); tall = max(np.linalg.norm(np.diff(x, axis=0), axis=2).sum(0).max(), .10)
    per, tall = min(per * 1.0, METRES - .02), min(tall, .30)
    m = .006; yy = m
    P, T, UV = [], [], []; n = 0
    img = {k_: np.zeros((SIZE, SIZE)) for k_ in ("h", "zone", "metal")}; img["seam"] = np.full((SIZE, SIZE), .025); img["shade"] = np.full((SIZE, SIZE), .8); full = np.zeros((SIZE, SIZE), bool)

    def sheet(rows, wrap, x0, y0, w, h, draw, both=False, closed_=False):
        nonlocal n
        r, c = rows.shape[:2]; g = np.concatenate([rows, rows[:, :1]], 1) if wrap else rows; cc = g.shape[1]
        t_ = grid(r, cc, 0, False); gp = g.reshape(-1, 3)
        if closed_:  # a tube looks outward
            m_ = gp.reshape(r, cc, 3).mean(1)[np.arange(r)[:, None].repeat(cc, 1).reshape(-1)]; t_ = t_[:, ::-1] if (np.cross(gp[t_[:, 1]] - gp[t_[:, 0]], gp[t_[:, 2]] - gp[t_[:, 0]]) * (gp[t_].mean(1) - m_[t_].mean(1))).sum() < 0 else t_
        elif draw.__name__ == "d_l" and np.cross(gp[t_[:, 1]] - gp[t_[:, 0]], gp[t_[:, 2]] - gp[t_[:, 0]])[:, 1].sum() < 0:
            t_ = t_[:, ::-1]
        P.append(gp); T.append(t_ + n); n += r * cc
        if both:
            T.append(T[-1][:, ::-1])
        # even by length in both directions
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=1), axis=2).mean(0))]; b = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=2).mean(1))]
        a, b = a / max(a[-1], 1e-9), b / max(b[-1], 1e-9)
        U, V = np.meshgrid(x0 + a * w, y0 + b * h); UV.append(np.stack([U, V], -1).reshape(-1, 2) / METRES)
        X0, Y0, W, H = int(round((x0 - m / 2) * px)), int(round((y0 - m / 2) * px)), int(round((w + m) * px)), int(round((h + m) * px)); X0, Y0 = max(X0, 0), max(Y0, 0); W, H = min(W, SIZE - X0), min(H, SIZE - Y0)
        gx, gy = np.meshgrid((np.arange(W) + X0 + .5) / px, (np.arange(H) + Y0 + .5) / px)
        ia = np.interp(((gx - x0) / w), a, np.arange(cc)); ib = np.interp(((gy - y0) / h), b, np.arange(r))
        q = np.stack([ndimage.map_coordinates(g[..., i], [ib, ia], order=1, mode="nearest") for i in range(3)], -1); q = ndimage.gaussian_filter(q, (5, 5, 0))
        c3 = f.to(q); D = Drawing((H, W), c3[..., 0], c3[..., 1] - middle(f, c3[..., 0]), c3[..., 2] / k, gx, k); D.u, D.v = (gx - x0) / w, (gy - y0) / h
        draw(D)
        for k_ in img:
            img[k_][Y0:Y0 + H, X0:X0 + W] = getattr(D, k_ if k_ != "h" else "h")
        full[Y0:Y0 + H, X0:X0 + W] = True

    def crease(D):
        rng = np.random.default_rng(4)
        for i in range(5):
            at = .665 + .028 * i + .012 * np.sin(D.w * (60 + 20 * i) + i * 2); amp = getattr(st, "creases", .0005) * rng.uniform(.5, 1); m_ = np.exp(-((D.w - .01 * np.sin(i * 3)) / .035) ** 2) * step(.02, .035, D.y)
            D.h -= amp * m_ * np.exp(-((D.s - at) * f.L / .0016) ** 2); D.shade -= amp * 160 * m_ * np.exp(-((D.s - at) * f.L / .0022) ** 2)

    def d_upper(D):
        D.v_m = D.v * tall; D.edge = (1 - D.v) * tall
        crease(D); st.draw(D); D.shade -= .22 * np.exp(-(D.v_m / .004) ** 2)
    sheet(parts[0][1], True, m, yy, per, tall, d_upper); yy += tall + m
    def d_side(D):
        D.zone[:] = .5; st.sole(D)
    sh = max((st.top + st.wedge) * k * 1.4, .02); sheet(parts[1][1], True, m, yy, per, sh, d_side); yy += sh + m
    def d_lining(D):
        D.zone[:] = getattr(st, "lining", 1.0); D.shade -= .3 * step(.1, .8, D.v); D.stitch((D.v - .16) * .03)
    sheet(parts[2][1], True, m, yy, per, .030, d_lining); yy += .030 + m
    # tread
    b = parts[3][1]; o = b[0]; c2 = b[1]
    def d_flat(D):
        D.zone[:] = .5; D.shade -= .1; t = np.minimum(np.abs((D.u * per * 90) % 1 - .5), 1); D.h += .0012 * step(.15, .25, t)
    sheet(b, True, m, yy, per, .045, d_flat); yy += .045 + m
    xx = m; row = 0
    for kind, r in lace:
        w, h = np.linalg.norm(np.diff(r, axis=1), axis=2).mean(0).sum(), np.linalg.norm(np.diff(r, axis=0), axis=2).mean(1).sum(); w, h = max(w, .004), max(h, .004)
        if xx + w + m > METRES:
            xx = m; yy += row + m; row = 0
        assert yy + h < METRES, ("no room", name, yy)
        def d_l(D, kind=kind, w=w, h=h):
            D.zone[:] = getattr(st, "lace_zone", 1.0) if kind == "lace" else getattr(st, "%s_zone" % kind, 0.0)
            if kind == "lace":
                a, b_ = gx_gy(D, w, h); D.h += .0005 * (np.sin((a + b_) * 2600) + np.sin((a - b_) * 2600)); D.shade -= .10 * (np.abs(D.u - .5) > .38)
            else:
                D.stitch((np.minimum(D.u, 1 - D.u)) * w - .003)
        sheet(r, False, xx, yy, w, h, d_l, both=False, closed_=kind == "bow"); xx += w + m; row = max(row, h)
    P, T, UV = np.concatenate(P), np.concatenate(T), np.concatenate(UV)
    # --- points: the sheets above doubled the closing column; the same must be done for each body
    shapes = [(r.shape[:2], w) for (_, r), w in [(p, True) for p in parts] + [(p, False) for p in lace]]
    def doubled(x):
        o, i = [], 0
        for (r, c), w in shapes:
            g = x[i:i + r * c].reshape(r, c, 3); i += r * c; o.append((np.concatenate([g, g[:, :1]], 1) if w else g).reshape(-1, 3))
        return np.concatenate(o)
    left = {k_: doubled(v) for k_, v in pos.items()}
    low_faces = sum((r.shape[0] - 1) * N * 2 for _, r in parts)
    # outward faces: the upper must look away from the foot
    nr = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); c = P[T].mean(1); first = slice(0, 2 * (UP - 1) * N); ctr = f.back(np.clip(f.to(c[first])[:, 0], .15, .8), 0 * c[first][:, 0], np.full(len(c[first]), .03))
    if ((c[first] - ctr) * nr[first]).sum() < 0:
        T[:low_faces] = T[:low_faces, ::-1]
    # --- ties and bones
    d = f.d; body = d.body; foot = np.unique(headfit.body_quads()[0]); J = d.J
    a = body[foot]; foot = foot[(a[:, 0] > 0) & (a[:, 1] < .32) & (np.abs(a[:, 0] - J["foot_l"][0]) < .15)]
    dd, i = cKDTree(body[foot]).query(P, k=4); w = 1 / (dd + .004); w /= w.sum(1, keepdims=True); tie, share = foot[i], np.round(w * 65535).astype(int); share[:, 0] += 65535 - share.sum(1)
    mirror = cKDTree(body * [-1, 1, 1]).query(body[foot])[1]; back = dict(zip(foot.tolist(), mirror.tolist())); tie_r = np.vectorize(back.get)(tie)
    s, _, y = f.to(P).T; toe = step(.63, .78, s); calf = step(J["foot_l"][1] + .010, J["foot_l"][1] + .085, y) * .92
    ids = [d.names.index(z) for z in ("foot_l", "toe_l", "calf_l")]; idr = [d.names.index(z) for z in ("foot_r", "toe_r", "calf_r")]
    W = np.stack([(1 - toe) * (1 - calf), toe * (1 - calf), calf, 0 * toe], 1); W = np.round(W * 255).astype(int); W[:, 0] += 255 - W.sum(1)
    bl = np.tile(ids + [0], (len(P), 1)); br = np.tile(idr + [0], (len(P), 1))
    tie2, share2 = np.concatenate([tie, tie_r]), np.concatenate([share, share]); fits = {}
    for key, ref in FITS.items():
        B = other(ref).body; p = np.concatenate([left[key], left[key] * [-1, 1, 1]]); fits[key] = p - (B[tie2] * share2[..., None] / 65535).sum(1)
    index = np.concatenate([T, T[:, ::-1] + len(P)])
    # --- what of the foot is hidden
    quads, _ = headfit.body_quads(); c = body[quads].mean(1); m_ = c.copy(); m_[:, 0] = np.abs(m_[:, 0]); o = parts[0][1][-1]; co = f.to(o); cc = f.to(m_)
    ou = np.concatenate([o, o[:1]]); near = cKDTree(o).query(m_)[1]; hide = (m_[:, 1] < o[near][:, 1] - .010) & (m_[:, 1] < o[:, 1].max()) & (np.abs(m_[:, 0] - J["foot_l"][0]) < .15)
    inside = cv2.pointPolygonTest; poly = np.stack([co[:, 0] * f.L, co[:, 1]], 1).astype("f4").reshape(-1, 1, 2) * 1000; op = np.array([inside(poly, (float(a * f.L * 1000), float(b * 1000)), True) for a, b in cc[:, :2]])
    if st.y_front < .11:
        hide = (m_[:, 1] < J["foot_l"][1] * 1.4) & (np.abs(m_[:, 0] - J["foot_l"][0]) < .15) & (((op < -4) & (m_[:, 1] < o[near][:, 1] + .015)) | (m_[:, 1] < o[near][:, 1] - .012))
    save(name, st, fits, np.concatenate([UV, UV]), index, tie2, share2, np.concatenate([bl, br]), np.concatenate([W, W]), hide, img, full)


def gx_gy(D, w, h):
    return D.u * w, D.v * h


def save(name, st, fits, uv, index, tie, share, bones, shares, hide, img, full):
    px = METRES / SIZE
    hgt = ndimage.gaussian_filter(img["h"], .7)
    gx = np.gradient(hgt, axis=1) / px; gy = np.gradient(hgt, axis=0) / px
    n = np.stack([-gx, gy, np.ones_like(gx)], -1); n[~full] = [0, 0, 1]; n /= np.linalg.norm(n, axis=-1, keepdims=True)
    fold = np.round((n * .5 + .5) * 255).astype("u1")
    info = np.stack([np.clip(img["shade"], 0, 1), np.clip(img["seam"] / .025, 0, 1), img["zone"], np.clip(img["metal"], 0, 1)], -1); info = np.round(info * 255).astype("u1")
    # written aside and put in place at once: somebody may be looking
    there = [os.path.join(OUT, name + e) for e in (".people", "_fold.png", "_info.png")]; aside = [os.path.join(OUT, ".new_" + os.path.basename(a)) for a in there]
    cv2.imwrite(aside[1], fold[..., ::-1]); cv2.imwrite(aside[2], info[..., [2, 1, 0, 3]])
    uv = np.stack([uv[:, 0], 1 - uv[:, 1]], 1)
    step_ = max(np.abs(v).max() for v in fits.values()) / 32700
    arr = dict(uv=np.round(np.clip(uv, 0, 1) * 65535).astype("u2"), index=index.astype("u2"), tie=tie.astype("u2"), tie_share=share.astype("u2"), bones=bones.astype("u1"), shares=shares.astype("u1"), hides=np.packbits(hide, bitorder="little"), zone_part=np.array([0], "u1"))
    for k, v in fits.items():
        arr["fit_" + k] = np.round(v / step_).astype("i2")
    b = pack.write(aside[0], arr, kind="garment", garment=name, slot="shoes", step=float(step_), metres=METRES, look=dict(st.look, shoe=1))
    for a, there_ in zip(aside, there):
        os.replace(a, there_)
    print(name, "points", len(uv), "faces", len(index), "hides", int(hide.sum()), "bytes", b, flush=True)


# ---- styles: draw() lays the panels on the upper; s along the foot, w across, y up (adult metres), edge = metres from the opening, v_m = metres from the sole
class Sneaker(Style):
    laces, lace_zone, top, wedge = 6, 1.0, .019, .003
    look = dict(name="Tênis casual", colour="#e9e7e1", tint2="#f3f1ea", tint3="#f6f5f0", weave="leather", rough=.55, fuzz=.03)

    def draw(self, D):
        L = .247 * D.k; stay = .031 * D.k - np.abs(D.w); s = D.s
        D.panel(np.minimum((s - .80) * L, 9) * 1.0 + 0 * s, .0006)
        D.panel(np.minimum(np.minimum(stay, (.775 - s) * L), (s - .40) * L), .0009, double=True)
        D.panel(np.minimum((.22 - s) * L, .075 * D.k - D.y * D.k + .0), .0008); D.panel((D.y * -1 + .046 - .10 * (s - .2) ** 2) * D.k * 1.0 * (s < .82) - 9 * (s >= .82), .0005)
        D.groove(np.where(s < .74, np.abs(D.w) - .0125 * D.k, .05), .0014, .0012)
        eyelets(D, self); vents(D, .82, .90)

    def sole(self, D):
        D.groove((D.v - .52) * .05, .0006); D.h += .0004 * (np.abs((D.u * 230) % 1 - .5) < .25) * (D.v < .42) * (D.v > .15); D.stitch((D.v - .72) * .05)


class Runner(Style):
    laces, lace_zone, top, wedge, flare, spring = 6, 1.0, .021, .010, .002, .010
    toe, point, y_back, collar = .002, 2.3, .088, .005
    look = dict(name="Tênis de corrida", colour="#2b4a7e", tint2="#f1f0ec", tint3="#e7692f", weave="mesh", rough=.62, fuzz=.05)

    def draw(self, D):
        L = .247 * D.k; s = D.s; stay = .029 * D.k - np.abs(D.w)
        # a window of open lattice on each side, held in a welded frame
        u, v = (s - .53 + (D.y - .04) * 1.2) * L / (.052 * D.k), (D.y - .044) / .017; r_ = (1 - (np.abs(u) ** 2.6 + np.abs(v) ** 2.6) ** (1 / 2.6)) * .017 * D.k; side = np.abs(D.w) > .026 * D.k
        D.panel(np.where(side, np.minimum(r_ + .0035, .0035 - r_), -1), .0010, 1.0, seam=False)
        for q in (u * .052 + v * .017, u * .052 - v * .017):
            D.h += .0006 * np.exp(-((((q * 95) % 1) - .5) / .16) ** 2) * (side & (r_ > 0)); D.shade -= .20 * (np.abs(((q * 95) % 1) - .5) > .3) * (side & (r_ > 0))
        D.panel(np.minimum(np.minimum(stay, (.775 - s) * L), (s - .40) * L), .0007, seam=False)
        D.panel(np.minimum((.17 + .9 * (.05 - D.y).clip(0) - s) * L, .9), .0010, seam=False); D.panel((s - .90 - 1.2 * (D.y - .045).clip(0)) * L, .0009, seam=False)
        D.groove(np.where(s < .74, np.abs(D.w) - .012 * D.k, .05), .0012, .0012); eyelets(D, self, metal=False)

    def sole(self, D):
        D.zone[:] = .5; D.groove((D.v - .30 - .05 * np.sin(D.u * 25)) * .06, .0012, .0012); D.groove((D.v - .55 - .06 * np.sin(D.u * 19 + 1)) * .06, .0010, .0012); D.zone[(D.v < .16)] = 0


class Oxford(Style):
    laces, lace_zone, bow, top, heel, welt, toe, point, front, y_side, y_back = 4, 1.0, True, .011, .011, .0018, .007, 1.95, .47, .054, .066
    lace_from, lace_to, lace_w, box, collar, creases = .50, .62, .012, .008, .0008, .0005
    side = -.0004
    look = dict(name="Sapato social", colour="#2a1a12", tint2="#17100c", tint3="#1b120d", weave="leather", rough=.46, fuzz=0)

    def draw(self, D):
        L = .247 * D.k; s = D.s
        D.panel((s - .765 + .35 * (np.abs(D.w) / D.k) ** 1.0 * .0) * L, .0005, double=True)
        D.panel((.655 - s - 3.0 * (np.abs(D.w) / D.k - .012).clip(0)) * L, .0008, double=True); D.panel((.20 - s + 1.0 * (.045 - D.y)) * L, .0006)
        D.groove(np.where(s < .635, np.abs(D.w) - .0030 * D.k, .05), .0014, .0010); eyelets(D, self, metal=False)
        run = ((D.w / D.k) * 260) % 1; D.h -= .0006 * np.exp(-(((s - .752) * L) / .0008) ** 2) * (np.abs(run - .5) < .28)

    def sole(self, D):
        D.groove((D.v - .82) * .03, .0008); D.stitch((D.v - .93) * .03)


class Loafer(Style):
    top, heel, welt, toe, point, front, y_front, y_side, y_back, collar, creases = .011, .009, .0014, .004, 2.1, .53, .078, .050, .062, .0006, .0006
    box, tongue, side = .009, False, -.0004
    look = dict(name="Mocassim", colour="#6b3f24", tint2="#2a1b12", tint3="#c9a47a", weave="leather", rough=.42, fuzz=0)

    def draw(self, D):
        L = .247 * D.k; s = D.s; a = np.hypot(D.w / .031 / D.k, ((s - .62) / .27)); d = (1 - a) * .031 * D.k
        D.h += .0011 * np.exp(-((d) / .0011) ** 2) * (s > .5) * (.6 + .4 * np.sin(D.along * 1500)); D.groove(np.where(s > .5, d - .0024, .05), .0008)
        D.panel(np.minimum(np.minimum((s - .545) * L, (.635 - s) * L), .040 * D.k - np.abs(D.w)), .0014); D.groove(np.where(np.abs(D.w) < .012 * D.k, (s - .590) * L, .05), .0018, .0016)
        D.panel((.17 - s) * L, .0005); D.stitch(D.edge - .004)

    def sole(self, D):
        D.groove((D.v - .80) * .03, .0008); D.stitch((D.v - .93) * .03)


class Flats(Style):
    top, welt, toe, point, front, y_front, y_side, y_back, gap, collar, creases, room, box = .009, .0006, .004, 2.3, .775, .046, .032, .050, .0026, .0004, .0003, .003, .006
    side = -.0008
    look = dict(name="Sapatilha", colour="#8d2f3c", tint2="#221a17", tint3="#d9bfa3", weave="leather", rough=.40, fuzz=0)

    def draw(self, D):
        D.panel(.0035 - D.edge, .0009, seam=False); D.stitch(D.edge - .0050)

    def sole(self, D):
        D.groove((D.v - .8) * .02, .0005)

    def extra(self, f, x):
        # a small flat bow at the front: two loops of ribbon, pinched by a knot
        k = f.k; g = on_vamp(f, x); a = .815; w0 = middle(f, a); out = []; top = lambda s, w: g(np.atleast_1d(s), np.atleast_1d(w))
        for sx in (-1, 1):
            u = np.linspace(0, 1, 8); long = .024 * k; wide = (.0024 + .0068 * np.sin(np.clip(u * .62 + .02, 0, 1) * np.pi) ** 1.2 * step(1.04, .86, u) ** .5) * k; high = (.0014 + .0026 * np.sin(u * np.pi) ** .8) * k; v = np.linspace(0, 2 * np.pi, 9); rows = []
            for u_, w_, h_ in zip(u, wide, high):
                w = w0 + sx * long * u_; c = f.back(np.array([a - .010 * u_]), np.array([w]), top(a - .010 * u_, w) + h_ + .0016)[0]; rows.append(c + (f.az * np.cos(v)[:, None] * w_ + np.array([0, 1.0, 0]) * np.sin(v)[:, None] * h_))
            r = np.array(rows); out.append(("bow", r if sx > 0 else r[::-1]))
        c = f.back(np.array([a]), np.array([w0]), top(a, w0) + .0034 * k)[0]; v = np.linspace(0, 2 * np.pi, 9)
        out.append(("bow", np.array([c + f.ax * u_ * .0030 * k + (f.az * np.cos(v)[:, None] * .0036 + np.array([0, 1.0, 0]) * np.sin(v)[:, None] * .0026) * k for u_ in (-1, -.5, .5, 1)]))); return out


class Boot(Style):
    laces, lace_zone, bow, top, heel, welt, toe, point = 7, 1.0, True, .019, .011, .0024, .002, 2.4
    front, y_front, y_side, y_back, collar, snug, creases = .33, .165, .155, .165, .003, .45, .0010
    gap = .0062
    lace_from, lace_to, lace_w, tongue_up = .40, .66, .017, .004
    look = dict(name="Bota", colour="#7a5230", tint2="#2a211b", tint3="#c9a35c", weave="leather", rough=.58, fuzz=.05)

    def draw(self, D):
        L = .247 * D.k; s = D.s; stay = .028 * D.k - np.abs(D.w)
        D.panel((s - .79) * L, .0008, double=True); D.panel(np.minimum(stay, np.minimum((.70 - s) * L, (s - .24) * L)), .0010, double=True); D.panel((.20 - s + .8 * (.05 - D.y)) * L, .0008, double=True); D.panel(.022 - D.edge, .0012)
        D.groove(np.where(s < .68, np.abs(D.w) - .009 * D.k, .05), .0014, .0012); eyelets(D, self)

    def sole(self, D):
        D.h += .0016 * (np.abs((D.u * 60) % 1 - .5) < .27) * (D.v < .45); D.stitch((D.v - .90) * .045); D.groove((D.v - .5) * .045, .0008)


class HighTop(Sneaker):
    front, y_front, y_side, y_back, collar, snug, laces, wedge = .33, .150, .138, .150, .002, .45, 7, .002
    gap = .0062
    lace_from, lace_to, lace_w, tongue_up = .40, .73, .018, .010
    look = dict(name="Tênis cano alto", colour="#1f2126", tint2="#efece4", tint3="#f3f1ea", weave="poplin", rough=.80, fuzz=.15)

    def draw(self, D):
        L = .247 * D.k; s = D.s
        D.panel((s - .87 - 1.4 * (D.y - .05).clip(0)) * L, .0022, .5, seam=False)
        D.panel(np.minimum(.029 * D.k - np.abs(D.w), np.minimum((.79 - s) * L, (s - .24) * L)), .0007, double=True); D.panel((.055 - s) * L, .0009); D.stitch(D.edge - .003)
        D.groove(np.where(s < .76, np.abs(D.w) - .0105 * D.k, .05), .0014, .0012); eyelets(D, self)


def eyelets(D, st, metal=True):
    f_L = .247 * D.k
    for s in np.linspace(st.lace_from, st.lace_to, st.laces):
        r = np.hypot((D.s - s) * f_L, np.abs(D.w) - (st.lace_w + .0010) * D.k); D.h -= .0014 * step(.0020, .0012, r); D.shade -= .45 * step(.0020, .0012, r)
        if metal:
            on = (r > .0017) & (r < .0032); D.metal = np.where(on, .9, D.metal); D.h += .0008 * np.exp(-((r - .0024) / .0007) ** 2)


def vents(D, a, b):
    L = .247 * D.k
    for i in range(4):
        for j in range(-3 + i % 2, 4 - i % 2):
            r = np.hypot((D.s - a - (b - a) * i / 3) * L, D.w - j * .0062 * D.k - (i % 2) * .0); D.h -= .0009 * step(.0014, .0007, r); D.shade -= .4 * step(.0014, .0007, r)


STYLES = dict(sneaker=Sneaker, runner=Runner, oxford=Oxford, loafer=Loafer, flats=Flats, boot=Boot, hightop=HighTop)
if __name__ == "__main__":
    for key in sys.argv[1:] or STYLES:
        build(key, STYLES[key]())
