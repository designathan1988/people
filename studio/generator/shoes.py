"""Shoes built on each dummy's own foot: sole, upper, lining, tongue, laces and sock, and their picture drawn seam by seam.

An upper is a sheet that runs from the sole's edge to the opening; behind the ball it lies on the foot, before it on a last, which is longer than the foot
as shoes are: 15 mm in trainers, 20 mm in dress shoes. Its picture is that sheet laid flat in two halves. Left and right share one picture.
Laces come out of an eyelet, cross the tongue and go under the other side; the bow is laid along the shoe the way it would fall.
Socks belong to the shoe: they take the colour of its sole (tint2) and are marked in the picture by a trace of metal (.12).
Usage: python3 shoes.py [name ...], then build_levels.py [name ...]"""
import functools
import os
import sys

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import cloth
import headfit
import pack
import paths
from sewing import OUT, other
from tailor import step

SIZE = 1024
N, UP = 52, 14  # points round the foot, rings from the sole to the opening
FITS = dict(f=0, m=8, g=6, b=14)
SOCK = .12  # what marks a sock in the picture's fourth channel
unit = cloth.unit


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
        s, w, y = self.to(f).T
        self.k = self.L / .247  # sizes in the patterns are those of an adult foot
        sole = f[:, 1] < .055 * self.k
        g = np.linspace(0, 1, 60); lo, hi, top = np.zeros(60), np.zeros(60), np.zeros(60)
        for i, x in enumerate(g):
            m = sole & (np.abs(s - x) < .03); lo[i], hi[i] = w[m].min(), w[m].max(); top[i] = y[np.abs(s - x) < .03].max()
        self.g, self.lo, self.hi = g, ndimage.gaussian_filter1d(lo, 2.2), ndimage.gaussian_filter1d(hi, 2.2); self.top = ndimage.gaussian_filter1d(top, 2.0)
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

    @functools.cached_property
    def skin(self):
        P, M, _ = self.d.skin; near = (P[:, 1] < .40) & (P[:, 0] > 0); return Over(P[near], M[near])


class Over:
    """A surface as close-lying places with the way out: what lies on it asks here."""

    def __init__(self, p, n):
        self.p, self.n, self.tree = p, n, cKDTree(p)

    def on(self, x, k=8):
        d, i = self.tree.query(x, k=k); w = 1 / (d + .0008); w /= w.sum(-1, keepdims=True); n = unit((self.n[i] * w[..., None]).sum(-2)); c = (self.p[i] * w[..., None]).sum(-2)
        return x - n * ((x - c) * n).sum(-1, keepdims=True), n


def sheet_over(f, x):
    g = np.concatenate([x, x[:, :1]], 1); p = ndimage.zoom(g, ((4 * UP - 3) / UP, (6 * N + 1) / (N + 1), 1), order=1); n = unit(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)))
    c = f.back(np.clip(f.to(p)[..., 0], .15, .8), 0 * p[..., 0], np.full(p.shape[:2], .03)); n *= np.sign(((p - c) * n).sum()); a = Over(p.reshape(-1, 3), n.reshape(-1, 3)); t = unit(np.gradient(p, axis=1)).reshape(-1, 3); t = unit(t - a.n * (t * a.n).sum(1)[:, None]); a.frame = np.stack([t, np.cross(a.n, t), a.n], 1); return a


def carried(rows, a, b, k):
    """What lies on the first foot's upper, laid on another's at the very same places of the sheet: only so do laces meet the eyelets of the shared picture."""
    x = rows.reshape(-1, 3); i = a.tree.query(x)[1]; return (b.p[i] + np.einsum("nij,ni->nj", b.frame[i], np.einsum("nij,nj->ni", a.frame[i], x - a.p[i])) * k).reshape(rows.shape)


def ring_even(c, n):
    c = np.concatenate([c, c[:1]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, c[:, i]) for i in range(c.shape[1])], 1)


def even(c, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, c[:, i]) for i in range(c.shape[1])], 1)


def outline(st, f, like=None):
    """The sole's outline (s, w), from the heel's back round the outside, the toes and the inside. like: how the points of the first foot are spread, taken over by the others,
    so that a place of the picture is the same place of the shoe on all of them."""
    k, side = f.k, st.room if st.side is None else st.side
    c, h = (f.hi + f.lo) / 2, (f.hi - f.lo) / 2 + side * k
    s = np.linspace(0, 1, 90)
    L0, L1 = -st.room * k / f.L, 1 + st.toe * k / f.L
    x = L0 + (L1 - L0) * s
    half = np.interp(np.clip(x, .10, .80), f.g, h); mid = np.interp(np.clip(x, 0, .78), f.g, c) - .0050 * k * step(.72, 1.02, x)  # the tip lies a little towards the big toe
    half = half * np.sqrt(np.clip(1 - ((.16 - s) / .16).clip(0) ** 2.2, 0, 1)) * np.clip(1 - ((s - st.turn) / (1 - st.turn)).clip(0) ** st.point, 0, 1) ** (1 / 1.9)
    q = np.concatenate([np.stack([x, mid + half], 1), np.stack([x, mid - half], 1)[-2:0:-1]])
    q[:, 0] *= f.L; q = ring_even(q, N * 4)
    for _ in range(10):
        q = .5 * q + .25 * (np.roll(q, 1, 0) + np.roll(q, -1, 0))
    q = np.roll(q, -np.argmin(q[:, 0] + np.abs(q[:, 1] - np.interp(0, f.g, c)) * .2), 0); j = int(q[:, 0].argmax()); out = []; spread = []
    for n, c in enumerate((q[:j + 1], np.concatenate([q[j:], q[:1]]))):
        d = np.diff(c, axis=0); l = np.linalg.norm(d, axis=1); t = np.r_[0, np.cumsum(l)] / l.sum(); where = c[:, 0] / f.L
        if like:
            u, e = like[n]; u = u.copy()
        else:  # closer where it turns: at the toes and round the heel
            a = unit(d); turn = np.r_[0, np.arccos(np.clip((a[1:] * a[:-1]).sum(1), -1, 1))]; turn = ndimage.gaussian_filter1d(turn / l, 4, mode="nearest"); u = np.r_[0, np.cumsum(l * (1 + 1.5 * np.minimum(turn / turn.mean(), 3)))]; u = np.interp(np.linspace(0, u[-1], N // 2 + 1), u, t)
            at = np.interp(u, t, where) - .287; e = int(np.flatnonzero(at[:-1] * at[1:] <= 0)[0])
        if st.heel:  # two rows of points where the heel ends, so that it ends sharply
            u[e:e + 2] = np.interp([.284, .2895], where, t) if n == 0 else np.interp([-.2895, -.284], -where, t)
        spread.append((u, e)); out.append(np.stack([np.interp(u[:-1], t, c[:, i]) for i in range(2)], 1))
    q = np.concatenate(out); q[:, 0] /= f.L
    return q, spread


class Style:
    room, toe, point, turn = .0045, .015, 2.5, .66  # turn: from where on the outline runs together to the toe
    side = .0022  # how much wider than the foot the sole is, each side
    top = .020  # where the upper meets the sole
    front, y_front, y_side, y_back = .50, .090, .058, .082  # the opening
    gap, collar, snug = .0045, .003, .75
    heel, arch, spring, flare, welt, bevel = 0.0, 0.0, .006, .000, .0, 0.0
    wedge, lined, shown = 0.0, .022, .008  # how far down the lining goes, and the skin is kept, inside the opening
    laces = 0; lace_from, lace_to, eyelet, open_ = .010, .066, .0175, .0110  # metres down from the opening along the middle, and across
    lace, lace_thick = .0028, .0011  # half the width of a lace, and its height
    bow = tongue = True; tongue_up = .030
    tight = 0.0  # how much lower than bare toes the toe of a thin shoe is
    box, blunt, arch_toe, full = .047, None, 2.3, 2.3  # height of the toe above the ground, over how many metres it rounds off, and how round it is seen from the side and from the front
    sock = None
    look = {}

    def draw(self, D):
        pass


def height(st, f, s):
    """Ground side of the sole, and its upper side. A heel stands upright; before it the sole is lifted as far as `heel` says, and comes down again at the ball."""
    k = f.k; rise = st.spring * k * step(.70, 1.08, s) ** 1.3
    low = st.heel * k * step(.2845, .289, s) * (1 - step(.42, .62, s)) + rise + st.bevel * k * step(.10, -.03, s) ** 1.5
    high = st.top * k + st.wedge * k * (1 - step(.25, .75, s)) + rise * .8
    return low, high


def last(st, f, q):
    """The front of the shoe as a solid: how high it is at (s, w). Its ridge falls from the instep to the toe box and rounds off to the edge of the sole."""
    k = f.k; j = int(q[:, 0].argmax()); a, b = q[:j + 1], np.concatenate([q[j:], q[:1]])[::-1]; s1 = q[j, 0]; g = np.linspace(.35, s1, 140)
    need = np.interp(np.minimum(g, 1.0), f.g, f.top) + st.gap + .001 - st.tight * k * step(.62, .90, g); line = st.box * k + (np.interp(.56, f.g, f.top) + st.gap - st.box * k) * step(.86, .52, g) + st.spring * k * .7 * step(.70, 1.08, g) ** 1.3
    ridge = ndimage.gaussian_filter1d(np.where(g < .66, need, np.maximum(line, need)), 9, mode="nearest"); y0 = height(st, f, g)[1]; a_ = .72 if st.blunt is None else s1 - st.blunt * k / f.L; t = ((g - a_) / (s1 - a_)).clip(0, 1); ridge = y0 + (ridge - y0) * (1 - t ** st.arch_toe).clip(0) ** (1 / st.arch_toe)
    def high(s, w):
        hi, lo = np.interp(s, a[:, 0], a[:, 1]), np.interp(s, b[:, 0], b[:, 1]); r = (np.abs(w - (hi + lo) / 2) / np.maximum((hi - lo) / 2, 1e-5)).clip(0, 1); y = np.interp(s, g, y0); return y + (np.interp(s, g, ridge) - y) * (1 - r ** st.full).clip(0) ** (1 / st.full)
    high.half = lambda s: (np.interp(s, a[:, 0], a[:, 1]), np.interp(s, b[:, 0], b[:, 1])); return high


def upper(st, f, like=None):
    """Rings (UP, N, 3) from the sole's edge to the opening, and the coordinates they stand for."""
    k = f.k
    q, spread = outline(st, f, like and like[0]); _, y0 = height(st, f, q[:, 0])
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
            d, n = f.away(o); o += n * (st.gap * .8 - d)[..., None] * (.6 * step(.25, .6, b))[:, None]; o += (.5 * (np.roll(o, 1, 0) + np.roll(o, -1, 0)) - o) * (.35 * step(.75, .95, b))[:, None]
    base = f.back(q[:, 0], q[:, 1], y0)
    h = np.linspace(0, 1, UP)
    x = base[None] * (1 - h)[:, None, None] + o[None] * h[:, None, None]
    rise = (np.sin(np.minimum(h, .5) * np.pi) * step(1.0, .65, h))[:, None] * .020 * k * step(.45, 1.0, q[:, 0])[None]
    x[..., 1] += rise
    # the front goes over the last: straight in plan from the sole's edge to the opening
    high = last(st, f, q); t = np.linspace(0, 1, 120) ** 1.8; co = f.to(o); front = np.zeros_like(x)
    for j in range(N):
        a, c = q[j, 0] + (co[j, 0] - q[j, 0]) * t, q[j, 1] + (co[j, 1] - q[j, 1]) * t; up, lo = high.half(a); r = np.abs(co[j, 1] - (up[-1] + lo[-1]) / 2) / ((up[-1] - lo[-1]) / 2); r = 1 - (1 - min(r, .97)) * t; aside = (up + lo) / 2 + np.sign(q[j, 1] - (up[0] + lo[0]) / 2) * r * (up - lo) / 2
        # from the sides straight in from the edge: a line drawn slantwise would run along it and hang through
        c = c + (aside - c) * step(.96, .80, q[j, 0]); y_ = high(a, c); y_ = y_ + (co[j, 2] - y_[-1]) * step(.55, 1.0, t); y_[0] = y0[j]; front[:, j] = even(f.back(a, c, y_), 241)[np.round(np.linspace(0, 1, UP) ** 1.2 * 240).astype(int)]
    w_ = step(.46, .62, f.to(front)[..., 0])[..., None] * step(.50, .68, q[:, 0])[None, :, None]; x = x * (1 - w_) + front * w_
    for it in range(90):
        a = .5 * (x[2:] + x[:-2]); r = .5 * (np.roll(x, 1, 1) + np.roll(x, -1, 1))[1:-1]; free = 1 - w_[1:-1]
        x[1:-1] += .55 * (.62 * a + .38 * r - x[1:-1]) * free
        if it % 3 == 2 or it > 84:
            d, n = f.away(x[1:-1]); g = st.gap
            s_ = f.to(x[1:-1])[..., 0]
            pull = st.snug * (1 - step(.62, .85, s_)) * step(.05, .3, h[1:-1, None]) * free[..., 0]
            keep = np.maximum(np.maximum(free[..., 0], step(.016 * k, .006 * k, np.linalg.norm(x[1:-1] - o, axis=-1))), step(.78, .68, s_) if st.y_front < .06 else 0); least = g * .8 * keep - (.0015 + 1.6 * st.tight * k) * (1 - keep); push = (least - d).clip(0); push = np.maximum(ndimage.gaussian_filter(ndimage.maximum_filter(push, 3, mode=("nearest", "wrap")), .9, mode=("nearest", "wrap")), push * keep * .5); x[1:-1] += n * np.where(d < least + 1e-9, push, np.maximum(push, 0) + (g - d) * pull * (push < 1e-5))[..., None]  # what the last holds is hidden: toes make no dents in it
        x[1, :, 1] = np.maximum(x[1, :, 1], base[:, 1] + .004 * k)
        # walls stand upright on the sole
        c = f.to(x[1]); up_ = f.back(c[:, 0] * .5 + q[:, 0] * .5, c[:, 1] * .4 + q[:, 1] * .6, c[:, 2]); x[1] += (up_ - x[1]) * free[0]
    for _ in range(3):  # where the last gives way to the foot
        a = .25 * (x[2:] + x[:-2] + np.roll(x, 1, 1)[1:-1] + np.roll(x, -1, 1)[1:-1]); x[1:-1] += .5 * (a - x[1:-1]) * (4 * w_ * (1 - w_))[1:-1]
    for _ in range(80):  # a face that leans back over its neighbour is drawn out flat, just there
        w = np.concatenate([x, x[:, :1]], 1); m = np.cross(w[1:, :-1] - w[:-1, :-1], w[:-1, 1:] - w[:-1, :-1]); m = unit(m); bad = np.zeros((UP, N)); up_ = (m[1:] * m[:-1]).sum(-1) < .45; bad[1:-1][up_] = 1; bad[:-1][(m * np.roll(m, 1, 1)).sum(-1) < .45] = 1
        if not bad.any():
            break
        bad = ndimage.maximum_filter(bad, 3, mode=("nearest", "wrap")); bad = ndimage.gaussian_filter(bad, .8, mode=("nearest", "wrap"))[1:-1, :, None].clip(0, 1); x[1:-1] += .5 * bad * (.25 * (x[2:] + x[:-2] + np.roll(x, 1, 1)[1:-1] + np.roll(x, -1, 1)[1:-1]) - x[1:-1])
    # each row at the same share of its way up as on the first foot
    way = np.linalg.norm(np.diff(x, axis=0), axis=2); way = np.concatenate([np.zeros((1, N)), np.cumsum(way, axis=0)]); way /= way[-1:]; share = like[1] if like else way
    if like:
        x = np.stack([np.stack([np.interp(share[:, j], way[:, j], x[:, j, i]) for i in range(3)], -1) for j in range(N)], 1)
    return x, q, (spread, share)


def grid(rows, cols):
    i = np.arange(rows * cols).reshape(rows, cols); a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    return np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])


class Drawing:
    """What the sheets of the shoe look like: height in metres, distance to a seam, zone, metal, shade. gx, gy: metres on the picture."""

    def __init__(self, gx, gy, s, w, y, k):
        self.gx, self.gy, self.s, self.w, self.y, self.k = gx, gy, s, w, y, k; shape = gx.shape; self.fine = 1.0
        self.h = np.zeros(shape); self.seam = np.full(shape, .025); self.zone = np.zeros(shape); self.metal = np.zeros(shape); self.shade = np.full(shape, .8)

    def true(self, d):
        """Metres on the sheet from a line, whatever d counts in: else a seam would grow broad where d hardly changes. And how far along the line."""
        px = self.gx[0, 1] - self.gx[0, 0]; y, x = np.gradient(d, px); y, x = [ndimage.gaussian_filter(v, 1.5) for v in (y, x)]; return d / np.clip(np.hypot(x, y), .2, 4), np.where(np.abs(x) > np.abs(y), self.gy, self.gx)

    def panel(self, inside, raise_=.0007, zone=None, seam=True, double=False, only=1.0):
        """A layer sewn on: inside > 0 metres from its edge. only: where it is, 0 to 1."""
        d = self.true(inside)[0]; self.h += raise_ * step(-.0004, .0006, d) * only; self.shade -= only * .20 * np.exp(-((d + .0008) / .0010) ** 2) - only * .06 * np.exp(-((d - .0008) / .0007) ** 2)
        if seam:
            self.stitch(inside, .0022, only)
            if double:
                self.stitch(inside, .0046, only)
        if zone is not None:
            self.zone = np.where(inside > 0, zone, self.zone)

    def stitch(self, d, at=0.0, only=1.0):
        """Thread along a line, or beside it."""
        d, along = self.true(d); d = np.where(np.broadcast_to(only, d.shape) > .5, d - at, 1); line, run = np.exp(-(d / .0006) ** 2), step(.30, .42, np.abs((along * 330) % 1 - .5) + .05); self.h += (.0004 * run - .0003) * line * self.fine; self.shade -= .12 * line * (1 - run); self.seam = np.minimum(self.seam, np.abs(d))

    def groove(self, d, deep=.0008, wide=.0009):
        d = self.true(d)[0]; self.h -= deep * np.exp(-(d / wide) ** 2); self.shade -= .25 * np.exp(-(d / wide) ** 2)

    def ridge(self, d, high=.0010, wide=.0010):
        d = self.true(d)[0]; self.h += high * np.exp(-(d / wide) ** 2); return d


def middle(f, s):
    return np.interp(s, f.g, f.lo * .52 + f.hi * .48)


class Front:
    """The middle line of a laced shoe, from the opening down to the toes, and its eyelets."""

    def __init__(self, st, f, x):
        self.line = even(x[::-1, N // 2], 160); self.at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.line, axis=0), axis=1))]; self.over = sheet_over(f, x); self.f, k = f, f.k
        self.l = np.linspace(st.lace_from, st.lace_to, max(st.laces, 1)) * k; self.eye = np.stack([[self.over.on(self.mid(l) + f.ax * sx * st.eyelet * k)[0] for sx in (-1, 1)] for l in self.l])

    def mid(self, l):
        return np.stack([np.interp(l, self.at, self.line[:, i]) for i in range(3)], -1)

    def where(self, p):
        """How far down the line and how far beside it."""
        i = cKDTree(self.line).query(p)[1]; return self.at[i], (p - self.line[i]) @ self.f.ax


def band(line, n, half, thick):
    """A flat lace lying on what is under it: line and way out for every row."""
    t = unit(np.gradient(line, axis=0)); b = unit(np.cross(n, t)); half = np.broadcast_to(half, len(line))[:, None]; return np.stack([line + b * half * a + n * thick * c for a, c in ((-1, -.6), (-.72, 1), (.72, 1), (1, -.6))], 1), np.repeat(n[:, None], 4, 1)


def tube(line, n, half, thick, m=6):
    t = unit(np.gradient(line, axis=0)); b = unit(np.cross(n, t)); v = np.linspace(0, 2 * np.pi, m + 1); half, thick = np.broadcast_to(half, len(line)), np.broadcast_to(thick, len(line))
    o = b[:, None] * (np.cos(v)[None, :, None] * half[:, None, None]) + n[:, None] * (np.sin(v)[None, :, None] * thick[:, None, None]); return line[:, None] + o, o


def laces(st, f, fr):
    k = f.k; out = []; n = st.laces; hw, th = st.lace * k, st.lace_thick * k; down = np.array([0, -1.0, 0])
    def across(l0, w0, l1, w1, t, up):  # up: height of the row's middle over the shoe
        t = np.array(t); p, m = fr.over.on(fr.mid(l0 + (l1 - l0) * t) + f.ax * (w0 + (w1 - w0) * t)[:, None]); out.append(("lace", *band(p + m * (np.array(up) * k)[:, None], m, hw, th)))
    # the lowest lies across under both sides, then each comes out of its eyelet, crosses and goes under the other side one pair higher
    across(fr.l[-1], -st.open_ * k * 1.1, fr.l[-1], st.open_ * k * 1.1, [0, .15, .5, .85, 1], [-.0020, .0006, .0008, .0006, -.0020])
    for i in range(n - 1, 0, -1):
        for sx in (-1, 1):
            e = .0009 if (sx > 0) == (i % 2 > 0) else 0; across(fr.l[i], sx * st.eyelet * k, fr.l[i - 1] + .2 * (fr.l[i] - fr.l[i - 1]), -sx * st.open_ * k * 1.12, [0, .05, .11, .30, .52, .74, .93, 1], [-.0026, .0004, .0014, .0016 + e, .0017 + 2 * e, .0012 + e, .0005, -.0022])
    if not st.bow:
        return out
    c, m = fr.over.on(fr.mid(max(fr.l[0] - .004 * k, 0))); c = c + m * .0034 * k
    for sx in (-1, 1):
        p = np.stack([fr.over.on(fr.mid(fr.l[0] + (fr.l[0] * 0 - .004 * k) * t) + f.ax * sx * st.eyelet * k * (1 - t))[0] for t in (0, .10, .25, .6, 1)]); m_ = fr.over.on(p)[1]; out.append(("lace", *band(p + m_ * (np.array([-.0026, .0004, .0015, .0022, .0030]) * k)[:, None], m_, hw, th)))
    def walk(sx, start, long, side, n_):
        """Along the shoe the way a lace falls: first aside, then down."""
        p, way, P, M = c.copy(), None, [], []
        for i in range(n_):
            q, m_ = fr.over.on(p); g = down - m_ * (down @ m_); w = unit(unit(f.ax * sx - m_ * (f.ax @ m_) * sx) * side + unit(g) * (1 - side + .55 * i / n_)); way = w if way is None else unit(way * .6 + w * .4); P.append(q); M.append(m_); p = q + way * long / (n_ - 1)
        return np.array(P), np.array(M)
    for sx in (-1, 1):
        P, M = walk(sx, c, .034 * k, .72, 9); t = np.linspace(0, 1, 9); T = unit(np.gradient(P, axis=0)); B = np.cross(M, T); wide = (.0058 * np.sin(np.clip(t * 1.08, 0, 1) * np.pi) ** .8 * (.45 + .55 * t) + .0022 * step(.6, 1, t))[:, None] * k; lift = (.0016 + .0042 * np.sin(np.clip(t * .9 + .1, 0, 1) * np.pi) ** .8)[:, None] * k
        go, come = P + B * wide + M * lift, P - B * wide + M * (lift * .8); tip = P[-1:] + T[-1:] * .0042 * k + M[-1:] * lift[-1:] * .9; l = np.concatenate([go[:-1], tip, come[:-1][::-1]]); m_ = np.concatenate([M[:-1], M[-1:], M[:-1][::-1]]); out.append(("lace", *tube(l, m_, hw * .92, th * .9)))
        P, M = walk(sx, c, .052 * k, .30, 9); t = np.linspace(0, 1, 9); w = np.where(t > .84, .55, .92); out.append(("lace", *tube(P + M * ((.0024 + .0012 * np.sin(t * np.pi)) * k)[:, None], M, hw * w, th * np.where(t > .84, 1.2, .9), 5)))
    t = np.linspace(-1, 1, 5); r = np.sqrt(1 - .75 * t ** 2); out.append(("lace", *tube(c + f.ax * (t * .0052 * k)[:, None], np.repeat(m[None], 5, 0), .0044 * k * r, .0032 * k * r)))
    return out


def tongue(st, f, fr):
    """It lies on the instep under the laces and stands out of the opening, along the shin."""
    k = f.k; rows, ways = [], []; p = fr.mid(np.array(.026 * k)); q, _ = f.skin.on(p); long = .026 * k + st.tongue_up * k; m = 9; w0 = .0205 * k; up = np.array([0, 1.0, 0]); way = unit(fr.mid(np.array(0.0)) - p)
    for i in range(m):
        q, n = f.skin.on(p); u = np.linspace(-1, 1, 7); t = np.float64(i / (m - 1)); half = w0 * (.94 + .10 * t) * (1 - ((t - .70) / .30).clip(0) ** 3 * .42); r, nr = f.skin.on(q + f.ax * (u * half)[:, None]); rows.append(r + nr * (st.gap * .55 + .0012 + .0010 * k * step(.45, .8, t))); ways.append(nr)
        w = unit(up - n * (up @ n)); way = unit(way * .55 + w * .45); p = q + way * long / (m - 1)
    a, n = np.stack(rows), np.stack(ways); back = (a - n * .0021 * k)[::-1][:4]; edge = a[-1:] * .5 + back[:1] * .5 + way * .0014 * k; return ("tongue", np.concatenate([a, edge, back]), np.concatenate([n, way[None, None] + 0 * edge, -n[::-1][:4]]))


def sock(st, f, x, kind):
    """A tube from inside the shoe up the leg, on the skin itself; the band at its top is a little thicker and turned in."""
    k = f.k; J = f.d.J; o = x[-1][::2]; n0 = len(o); high = dict(ankle=.040, low=.052, short=.108, crew=.142, dress=.185)[kind]  # over the ankle's joint; the long ones end just above a row of the body's points, so that all skin beneath can go
    fine = kind in ("low", "dress"); rows, ways = [], []
    y1 = J["foot_l"][1] + high * k
    if st.y_front > .11:
        y1 = max(y1, x[-1][:, 1].max() + .034 * k)
    a, b = J["foot_l"], J["calf_l"]; c = a + (b - a) * (y1 - a[1]) / (b[1] - a[1]); d0 = f.to(o); ang = np.arctan2((o - a) @ f.ax, (o - a) @ f.az); top = c + (np.sin(ang)[:, None] * f.ax + np.cos(ang)[:, None] * f.az) * .045 * k; top[:, 1] = y1; ts = np.r_[-.10, np.linspace(0, 1, 10)]
    start = o.copy(); start[:, 1] -= .004 * k
    for i, t in enumerate(ts):
        p = start + (top - start) * max(t, 0) + np.array([0, .10 * k * min(t, 0) , 0]); y = p[:, 1].copy()
        for _ in range(3):
            q, n = f.skin.on(p); p = q + n * .0016; p = .5 * p + .25 * (np.roll(p, 1, 0) + np.roll(p, -1, 0)); p[:, 1] += (y - p[:, 1]) * .5
        q, n = f.skin.on(p, 5); cuff = y1 - y.mean() < (.026 if kind == "ankle" else .036) * k; rows.append(q + n * (.0004 if i < 2 else (.0021 if not fine else .0014) if cuff else (.0015 if not fine else .0011))); ways.append(n)
    q = rows[-1] - ways[-1] * (.0019 if not fine else .0012) - np.array([0, .0012, 0]); rows.append(q); ways.append(np.repeat([[0, 1.0, 0]], n0, 0))
    a, n = np.stack(rows), np.stack(ways); return ("sock", np.concatenate([a, a[:, :1]], 1), np.concatenate([n, n[:, :1]], 1))


def build(name, st):
    """The pieces for each of the four feet; where they lie on the picture is worked out on the first."""
    pos, first, like = {}, None, None; H = N // 2
    for key, ref in FITS.items():
        f = Foot(other(ref)); x, q, like = upper(st, f, like); k = f.k
        low, high = height(st, f, q[:, 0])
        mid = np.stack([np.clip(q[:, 0], .12, .86), np.interp(np.clip(q[:, 0], .1, .9), f.g, (f.hi + f.lo) / 2)], 1)
        out = q - mid; out[:, 0] *= f.L; out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9); out[:, 0] /= f.L
        ring = lambda grow, y: f.back(q[:, 0] + out[:, 0] * grow * k, q[:, 1] + out[:, 1] * grow * k, y)
        fl = st.flare * (1 - .75 * step(.12, .45, q[:, 0])); W = st.welt
        side = np.stack([ring(-.0035 + fl, low + .0003), ring(.0006 + W + fl, low + .0020 * k), ring(.0016 + W + fl * .75, low + (high - low) * .38), ring(.0018 + W + fl * .35, low + (high - low) * .70), ring(.0012 + W, high - .0010), ring(-.0010, high + .0008 * k)])
        o = x[-1]; d, n = f.away(o); bare = sheet_over(f, x)
        if st.laces or st.tongue:
            fr = Front(st, f, x)
        inn = []  # the lining goes down inside the opening
        for deep, g_ in ((.004, .0005), (st.lined, .0002)):
            z = o - n * (d - g_)[:, None] + np.array([0, -deep * k, 0]); dd, nn = f.away(z); inn.append(z + nn * (g_ - dd)[:, None])
        if st.collar:  # a padded edge, thinner where the shoe is low
            pad = st.collar * np.clip((o[:, 1] - x[0][:, 1]) / (.066 * k), .25, 1)[:, None] ** 1.5
            for r_, a_ in ((-2, .8), (-3, 1.0), (-4, .5)):
                x[r_] += n * pad * a_ * (.4 + .6 * (1 - step(.2, .5, q[:, 0]))[:, None])
        bottom = np.stack([side[0], f.back(mid[:, 0], mid[:, 1], low + .0003)]); core = f.back(np.clip(f.to(x)[..., 0], .15, .8), 0 * x[..., 0], np.full(x.shape[:2], .03)); hint = x - core
        inner = np.stack([o, (o + inn[0]) / 2 + [0, .0014 * k, 0], inn[0], inn[1]]); parts = []
        for kind, r, way in (("upper", x, hint), ("side", side, None), ("lining", inner, None), ("bottom", bottom, None)):  # in two halves, outer and inner side, from the heel to the toes
            r = np.concatenate([r, r[:, :1]], 1); way = None if way is None else np.concatenate([way, way[:, :1]], 1)
            parts += [(kind + "_a", r[:, :H + 1], None if way is None else way[:, :H + 1]), (kind + "_b", r[:, H:], None if way is None else way[:, H:])]
        if st.sock:
            parts.append(sock(st, f, x, st.sock if isinstance(st.sock, str) else st.sock[key]))
        if st.tongue and st.y_front < .11:  # in a closed shaft nobody sees it
            parts.append(tongue(st, f, fr))
        if key == "f":
            lying = laces(st, f, fr) if st.laces else []; base = (bare, k)
        parts += lying if key == "f" else [(kind, carried(r, base[0], bare, k / base[1]), None) for kind, r, _ in lying]
        pos[key] = np.concatenate([p.reshape(-1, 3) for _, p, _ in parts])
        if key == "f":
            first = (f, fr if st.laces else None, parts)
    return finish(name, st, *first, pos)


def places(parts, room=.004):
    """Where each sheet lies on the picture, metres: shelves from the bottom up. Laces share one strip; a sock is stored squeezed, its ribs run straight up."""
    size = {}
    for kind, r, _ in parts:
        w, h = np.linalg.norm(np.diff(r, axis=1), axis=2).sum(1).max(), np.linalg.norm(np.diff(r, axis=0), axis=2).sum(0).max(); kind = kind if kind != "sock" else "sock"
        w, h = {"sock": (.150, .060), "lace": (.012, .060)}.get(kind, (w, h * (.5 if kind[:6] == "bottom" else 1))); a = size.get(kind, (0, 0)); size[kind] = (max(w, a[0], .004), max(h, a[1], .004))
    for wide in np.arange(.40, .90, .01):
        at, x, y, row, order = {}, room, room, 0, sorted(size, key=lambda k_: -size[k_][1])
        free = []  # gaps right of what stands on a shelf
        for k_ in order:
            w, h = size[k_]; g = next((g for g in free if g[2] >= w + room and g[3] >= h + room), None)
            if g:
                at[k_] = (g[0], g[1], w, h); free.remove(g); free += [(g[0] + w + room, g[1], g[2] - w - room, h + room), (g[0], g[1] + h + room, g[2], g[3] - h - room)]; continue
            at[k_] = (room, y, w, h); free.append((room * 2 + w, y, wide - 2 * room - w, h + room)); y += h + room
        if y <= wide and max(a[0] + a[2] for a in at.values()) <= wide - room:
            return at, float(wide)
    raise SystemExit("no room")


def finish(name, st, f, fr, parts, pos):
    k = f.k; at, metres = places(parts); px = SIZE / metres; m = .004
    P, T, UV = [], [], []; n = 0; flip = None; done = set(); spans = {}
    img = {k_: np.zeros((SIZE, SIZE)) for k_ in ("h", "zone", "metal")}; img["seam"] = np.full((SIZE, SIZE), .025); img["shade"] = np.full((SIZE, SIZE), .8); full = np.zeros((SIZE, SIZE), bool)
    for kind, g, way in parts:
        r, cc = g.shape[:2]; t_ = grid(r, cc); gp = g.reshape(-1, 3)
        if way is not None:  # which side is out
            nr = np.cross(gp[t_[:, 1]] - gp[t_[:, 0]], gp[t_[:, 2]] - gp[t_[:, 0]]); turn = (nr * way.reshape(-1, 3)[t_].mean(1)).sum() < 0
            flip = turn if kind == "upper_a" else flip
        else:
            turn = flip
        P.append(gp); T.append((t_[:, ::-1] if turn else t_) + n); spans.setdefault(kind, []).append((n, n + r * cc)); n += r * cc
        x0, y0, w, h = at[kind]
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=1), axis=2).mean(0))]; b = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=2).mean(1))]; a, b = a / max(a[-1], 1e-9), b / max(b[-1], 1e-9)  # even by length in both directions
        U, V = np.meshgrid(x0 + a * w, y0 + b * h); UV.append(np.stack([U, V], -1).reshape(-1, 2) / metres)
        if kind in done:
            continue
        done.add(kind); X0, Y0, W, H = max(int(round((x0 - m / 2) * px)), 0), max(int(round((y0 - m / 2) * px)), 0), int(round((w + m) * px)), int(round((h + m) * px)); W, H = min(W, SIZE - X0), min(H, SIZE - Y0)
        gx, gy = np.meshgrid((np.arange(W) + X0 + .5) / px, (np.arange(H) + Y0 + .5) / px)
        ia = np.interp((gx - x0) / w, a, np.arange(cc)); ib = np.interp((gy - y0) / h, b, np.arange(r))
        p = np.stack([ndimage.map_coordinates(g[..., i], [ib, ia], order=1, mode="nearest") for i in range(3)], -1); p = ndimage.gaussian_filter(p, (5, 5, 0), mode="nearest")
        c3 = f.to(p); D = Drawing(gx, gy, c3[..., 0], c3[..., 1] - middle(f, c3[..., 0]), c3[..., 2] / k, k); D.fine = getattr(st, "fine", 1.0); D.u, D.v, D.p, D.wide = (gx - x0) / w, (gy - y0) / h, p, w
        what = kind.split("_")[0]
        if what == "upper":
            D.v_m, D.edge = D.v * h, (1 - D.v) * h
            if fr:
                fl, fw = fr.where(p.reshape(-1, 3)); D.fl, D.fw = fl.reshape(H, W) / k, np.abs(fw).reshape(H, W) / k
            crease(D, st, f); st.draw(D); D.shade -= .22 * np.exp(-(D.v_m / .003) ** 2)
            if fr:
                eyelets(D, st, fr)
        elif what == "side":
            D.zone[:] = .5; st.sole(D)
        elif what == "lining":
            D.zone[:] = st.lining if hasattr(st, "lining") else 1.0; D.shade -= .3 * step(.1, .8, D.v); D.stitch((D.v - .16) * .03)
        elif what == "bottom":
            D.zone[:] = .5; D.shade -= .1; t = np.abs((D.u * w * 90) % 1 - .5); D.h += .0012 * step(.15, .25, t)
        elif what == "sock":
            knitted(D)
        elif what == "lace":
            D.zone[:] = getattr(st, "lace_zone", 1.0); a_, b_ = D.u * .008, D.v * h; much = float(np.clip(st.lace / .0025, .3, 1)) ** 1.5; D.h += .00018 * much * (np.sin((a_ + b_) * 3000) + np.sin((a_ - b_) * 3000)); D.shade -= .05 * much * (1 + np.sin((a_ + b_) * 3000) * np.sin((a_ - b_) * 3000)) + .22 * step(.36, .5, np.abs(D.u - .5))
        elif what == "tongue":
            D.stitch(np.minimum(np.minimum(D.u, 1 - D.u) * w, np.abs(.66 - D.v) * h) - .003); D.zone[:] = getattr(st, "tongue_zone", 0.0)
        for k_ in img:
            img[k_][Y0:Y0 + H, X0:X0 + W] = getattr(D, k_)
        full[Y0:Y0 + H, X0:X0 + W] = True
    P, T, UV = np.concatenate(P), np.concatenate(T), np.concatenate(UV); left = pos
    # --- ties and bones
    d = f.d; body = d.body; foot = np.unique(headfit.body_quads()[0]); J = d.J
    a = body[foot]; foot = foot[(a[:, 0] > 0) & (a[:, 1] < .36) & (np.abs(a[:, 0] - J["foot_l"][0]) < .15)]
    dd, i = cKDTree(body[foot]).query(P, k=4); w = 1 / (dd + .004); w /= w.sum(1, keepdims=True); tie, share = foot[i], np.round(w * 65535).astype(int); share[:, 0] += 65535 - share.sum(1)
    mirror = cKDTree(body * [-1, 1, 1]).query(body[foot])[1]; back = dict(zip(foot.tolist(), mirror.tolist())); tie_r = np.vectorize(back.get)(tie)
    s, _, y = f.to(P).T; toe = step(.63, .78, s); calf = step(J["foot_l"][1] + .010, J["foot_l"][1] + .085, y) * .92
    ids = [d.names.index(z) for z in ("foot_l", "toe_l", "calf_l")]; idr = [d.names.index(z) for z in ("foot_r", "toe_r", "calf_r")]
    W = np.stack([(1 - toe) * (1 - calf), toe * (1 - calf), calf, 0 * toe], 1); W = np.round(W * 255).astype(int); W[:, 0] += 255 - W.sum(1)
    bl = np.tile(ids + [0], (len(P), 1)); br = np.tile(idr + [0], (len(P), 1))
    for a, b in spans.get("sock", []):  # goes with the skin, exactly
        core = pack.read(os.path.join(paths.PEOPLE, "library", "core.people"))[1]
        for bones, ties in ((bl, tie), (br, tie_r)):
            for v in range(a, b):
                q = np.bincount(core["bones"][ties[v]].reshape(-1), (core["shares"][ties[v]] / 65535 * share[v][:, None] / 65535).reshape(-1), 53); e = np.argsort(-q)[:4]; z = np.round(q[e] / q[e].sum() * 255).astype(int); z[0] += 255 - z.sum(); bones[v] = np.where(z > 0, e, 0); W[v] = z
    tie2, share2 = np.concatenate([tie, tie_r]), np.concatenate([share, share]); fits = {}
    for key, ref in FITS.items():
        B = other(ref).body; p = np.concatenate([left[key], left[key] * [-1, 1, 1]]); fits[key] = p - (B[tie2] * share2[..., None] / 65535).sum(1)
    index = np.concatenate([T, T[:, ::-1] + len(P)])
    # which point of the upper a lace lies on: where a trouser leg presses the shoe in, both go together
    lies = np.arange(len(P)); base = np.concatenate([np.arange(a, b) for k_ in ("upper_a", "upper_b") for a, b in spans[k_]])
    for a, b in spans.get("lace", []):
        lies[a:b] = base[cKDTree(P[base]).query(P[a:b])[1]]
    lies = np.concatenate([lies, lies + len(P)])
    # --- what of the foot is hidden
    x = np.concatenate([parts[0][1], parts[1][1][:, 1:-1]], 1); quads, _ = headfit.body_quads(); c = body[quads].mean(1); m_ = c.copy(); m_[:, 0] = np.abs(m_[:, 0]); o = x[-1]; co = f.to(o); cc = f.to(m_)
    near = cKDTree(o).query(m_)[1]; hide = (m_[:, 1] < o[near][:, 1] - .010) & (m_[:, 1] < o[:, 1].max()) & (np.abs(m_[:, 0] - J["foot_l"][0]) < .15)
    inside = cv2.pointPolygonTest; poly = np.stack([co[:, 0] * f.L, co[:, 1]], 1).astype("f4").reshape(-1, 1, 2) * 1000; op = np.array([inside(poly, (float(a * f.L * 1000), float(b * 1000)), True) for a, b in cc[:, :2]])
    if st.y_front < .11:
        hide = (m_[:, 1] < J["foot_l"][1] * 1.4) & (np.abs(m_[:, 0] - J["foot_l"][0]) < .15) & (((op < (-3 if st.y_front > .06 else -6)) & (m_[:, 1] < o[near][:, 1] + .015)) | (m_[:, 1] < o[near][:, 1] - st.shown))
    if st.sock:  # all that lies under the sock on each of the four bodies
        a, b = spans["sock"][0]; under = np.abs(m_[:, 0] - J["foot_l"][0]) < .15
        for key, ref in FITS.items():
            under &= other(ref).body[quads][:, :, 1].max(1) < left[key][a:b, 1].max() - .003
        hide |= under
    save(name, st, fits, np.concatenate([UV, UV]), index, tie2, share2, np.concatenate([bl, br]), np.concatenate([W, W]), hide, img, full, metres, lies)


def crease(D, st, f):
    """Leather and cloth break across the ball of the foot."""
    rng = np.random.default_rng(4)
    for i in range(5):
        at = .665 + .028 * i + .012 * np.sin(D.w * (60 + 20 * i) + i * 2); amp = getattr(st, "creases", .0005) * rng.uniform(.5, 1); m_ = np.exp(-((D.w - .01 * np.sin(i * 3)) / .035) ** 2) * step(.02, .035, D.y)
        D.h -= amp * m_ * np.exp(-((D.s - at) * f.L / .0016) ** 2); D.shade -= amp * 160 * m_ * np.exp(-((D.s - at) * f.L / .0022) ** 2)


def eyelets(D, st, fr, rim=True):
    """Holes, most with a ring of metal, where the laces come out."""
    for e in fr.eye.reshape(-1, 3):
        r = np.linalg.norm(D.p - e, axis=-1) / fr.f.k; D.h -= .0014 * step(.0019, .0012, r); D.shade -= .50 * step(.0021, .0013, r)
        if getattr(st, "rings", True):
            on = step(.0014, .0018, r) * step(.0034, .0030, r); D.metal = np.maximum(D.metal, on * .9); D.h += .0008 * np.exp(-((r - .0024) / .0006) ** 2); D.shade = np.maximum(D.shade, .8 * on)
        else:
            D.h += .0004 * np.exp(-((r - .0026) / .0006) ** 2)


def stays(D, st, end, width, **k):
    """The two sides that carry the eyelets, and the tongue that shows between them."""
    gap = st.open_; deep = getattr(st, "deep", .0022); D.panel(np.minimum(np.minimum(width * D.k - D.fw * D.k, (end - D.fl) * D.k), .9), deep * .45, only=step(st.front - .22, st.front - .10, D.s), **k)
    inside = np.minimum((gap - D.fw) * D.k, (end - .010 - D.fl) * D.k); D.h -= deep * step(-.0006, .0006, inside); D.shade -= .30 * np.exp(-((inside - .0004) / .0012) ** 2) + .06 * step(-.0003, .0003, inside); D.stitch(-inside, .0024)


def knitted(D):
    """Ribs up the sock, closer and higher in its band, a few courses across."""
    D.zone[:] = .5; D.metal[:] = SOCK; n = np.round(D.wide / .0021); a = np.abs(np.sin(D.u * n * np.pi)); top = step(.63, .66, D.v); D.h += (a ** .7) * (.00020 + .00026 * top); D.shade -= .20 * (1 - a) ** 2 * (.6 + .4 * top) + .05 * np.exp(-((D.v - .645) / .008) ** 2)


def save(name, st, fits, uv, index, tie, share, bones, shares, hide, img, full, metres, lies):
    px = metres / SIZE
    hgt = ndimage.gaussian_filter(img["h"], .6)
    gx = np.gradient(hgt, axis=1) / px; gy = np.gradient(hgt, axis=0) / px
    n = np.stack([-gx, gy, np.ones_like(gx)], -1); n[~full] = [0, 0, 1]; n /= np.linalg.norm(n, axis=-1, keepdims=True)
    fold = np.round((n * .5 + .5) * 255).astype("u1")
    info = np.stack([np.clip(img["shade"], 0, 1), np.clip(img["seam"] / .025, 0, 1), img["zone"], np.clip(img["metal"], 0, 1)], -1); info = np.round(info * 255).astype("u1")
    # written aside and put in place at once: somebody may be looking
    there = [os.path.join(OUT, name + e) for e in (".people", "_fold.png", "_info.png")]; aside = [os.path.join(OUT, ".new_" + os.path.basename(a)) for a in there]
    cv2.imwrite(aside[1], fold[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 9]); cv2.imwrite(aside[2], info[..., [2, 1, 0, 3]], [cv2.IMWRITE_PNG_COMPRESSION, 9])
    uv = np.stack([uv[:, 0], 1 - uv[:, 1]], 1)
    step_ = max(np.abs(v).max() for v in fits.values()) / 32700
    arr = dict(uv=np.round(np.clip(uv, 0, 1) * 65535).astype("u2"), index=index.astype("u2"), tie=tie.astype("u2"), tie_share=share.astype("u2"), bones=bones.astype("u1"), shares=shares.astype("u1"), hides=np.packbits(hide, bitorder="little"), zone_part=np.array([0], "u1"), **(dict(lies=lies.astype("u2")) if st.laces else {}))
    for k, v in fits.items():
        arr["fit_" + k] = np.round(v / step_).astype("i2")
    b = pack.write(aside[0], arr, kind="garment", garment=name, slot="shoes", step=float(step_), metres=metres, look=dict(st.look, shoe=1), tongue=True)
    for a, there_ in zip(aside, there):
        os.replace(a, there_)
    print(name, "points", len(uv), "faces", len(index), "hides", int(hide.sum()), "picture %.2f m" % metres, "bytes", b, [os.path.getsize(t) for t in there[1:]], flush=True)


# ---- styles: draw() lays the panels on the upper; s along the foot, w across, y up (adult metres), edge = metres from the opening, v_m = metres from the sole,
# fl and fw = metres down and beside the middle line from the opening
class Sneaker(Style):
    laces, lace_zone, top, wedge, sock = 6, 1.0, .019, .003, "ankle"
    look = dict(name="Tênis casual", colour="#e9e7e1", tint2="#f3f1ea", tint3="#f6f5f0", weave="leather", rough=.55, fuzz=.03)

    def draw(self, D):
        L = .247 * D.k; s = D.s
        D.panel((s - .80 - 2.0 * (D.w / D.k) ** 2 * 20 * .2) * L, .0008); vents(D, .815, .885)
        stays(D, self, .074, .031, double=True)
        D.panel((.215 - s + .9 * (.05 - D.y)) * L, .0010, double=True); D.panel((.040 - s) * L, .0007, seam=False); D.stitch(D.edge, .0035)

    def sole(self, D):
        D.groove((D.v - .52) * .05, .0006, .0005); D.h += .0004 * (np.abs((D.u * D.wide / .0026) % 1 - .5) < .25) * (D.v < .44) * (D.v > .18); D.stitch((D.v - .80) * .05)


class Runner(Style):
    laces, lace_zone, top, wedge, flare, spring, bevel, rings = 6, 1.0, .0235, .0085, .0045, .018, .006, False
    toe, point, y_back, collar, box, full, sock = .015, 2.2, .092, .0042, .050, 2.1, "crew"
    creases = .0002
    look = dict(name="Tênis de corrida", colour="#2b4a7e", tint2="#f1f0ec", tint3="#e7692f", weave="mesh", rough=.62, fuzz=.05)

    def draw(self, D):
        L = .247 * D.k; s = D.s; y = D.y
        # welded layers: bumper, heel counter, and a wing from the arch to the laces with cuts in it
        D.panel((s - .885 - 1.6 * (y - .046).clip(0)) * L, .0011, seam=False)
        a, b = s - .44 - 1.9 * (y - .032), s - .60 - .55 * (y - .032); wing = np.minimum(np.minimum(a, -b) * L, (D.fw - .0155) * D.k); D.panel(np.where(y < .10, wing, -1), .0009, 1.0, seam=False)
        for i in range(4):  # it breathes through small holes
            for j in range(3):
                c = np.hypot((s - (.498 + .030 * j + .5 * (.5 - .5 * (i % 2)) * .030 + 1.25 * (.046 + .0085 * i - .032))) * L, (y - .046 - .0085 * i) * D.k); on = step(.0021, .0015, c); D.h -= .0010 * on; D.shade -= .45 * on; D.zone = np.where(on > .5, 0, D.zone)
        D.panel(np.minimum((.185 + 1.1 * (.05 - y).clip(-.02) - s) * L, (.072 - y) * D.k), .0016, 1.0, seam=False); D.panel(.012 - D.edge, .0008, seam=False, only=step(.16, .08, s))
        stays(D, self, .074, .026, seam=False); D.stitch(D.edge - .0035); D.groove(np.where(s < .42, D.edge - .013, .05), .0009, .0016)

    def sole(self, D):
        D.zone[:] = .5; u = D.s * .30
        for at, a, f_, p in ((.34, .05, 34, 0), (.52, .06, 27, 1), (.70, .035, 21, 2.1)):
            D.groove((D.v - at - a * np.sin(u * f_ + p)) * .06, .0009, .0008)
        D.zone[D.v < .17] = 0; D.groove((D.v - .175) * .06, .0006, .0005); D.h -= .0016 * (np.abs((u / .017) % 1 - .5) < .07) * (D.v < .30)


class Dress(Style):
    """What dress shoes share: a thin welted sole on a heel of two centimetres, and a round toe."""
    top, wedge, heel, welt, spring, side, layer = .0095, .0100, .0118, .0016, .0030, -.0004, .0060
    turn, blunt, arch_toe, fine, creases = .70, .043, 2.15, .6, .00022

    def sole(self, D):
        edge = self.top + self.wedge * (1 - step(.25, .75, D.s)); D.groove(np.where(D.s < .30, (D.y - edge + self.layer) * D.k, .05), .0007, .0005)  # where the heel is nailed on
        D.stitch((D.v - .93) * .03); D.shade -= .12 * step(.30, .28, D.s) * step(-.0005, -.0015, (D.y - edge + self.layer) * D.k)


class Oxford(Dress):
    laces, bow, toe, point, front, y_side, y_back, rings = 4, True, .0150, 2.2, .47, .056, .070, False
    lace_from, lace_to, eyelet, open_, lace, lace_thick, box, full, collar, tongue_up = .008, .036, .0120, .0036, .0013, .0011, .043, 2.3, .0008, .004
    sock, deep = "dress", .0007
    look = dict(name="Sapato social", colour="#2a1a12", tint2="#17100c", tint3="#1b120d", weave="leather", rough=.46, fuzz=0)

    def draw(self, D):
        L = .247 * D.k; s = D.s
        D.panel((s - .785) * L, .0006, double=True)
        D.panel((.665 - s - 3.0 * (np.abs(D.w) / D.k - .014).clip(0)) * L, .0005, double=True); D.panel((.20 - s + 1.0 * (.045 - D.y)) * L, .0006)
        stays(D, self, .050, .0200, seam=False); D.stitch(D.edge, .0026)


class Loafer(Dress):
    toe, point, front, y_front, y_side, y_back, collar = .0130, 2.35, .53, .078, .052, .066, .0006
    box, tongue, full, lined = .0435, False, 2.25, .014
    sock = dict(f="low", g="low", m="dress", b="dress")
    look = dict(name="Mocassim", colour="#6b3f24", tint2="#2a1b12", tint3="#c9a47a", weave="leather", rough=.42, fuzz=0)

    def draw(self, D):
        L = .247 * D.k; s = D.s; w = np.abs(D.w)
        # the apron: its seam is a raised U round the toe, puckered on the outside; it begins under the strap
        b = .0300 * D.k; e = (s - .66).clip(0) * L / (.242 * L); d = (1 - np.hypot(w / b, e)) * b; on = step(.641, .650, s); inner, along = D.true(d); D.h += on * .0016 * np.exp(-(inner / .0011) ** 2); D.shade -= on * (.30 * np.exp(-((inner - .0022) / .0009) ** 2) + .22 * np.exp(-((inner + .0022) / .0009) ** 2))
        pucker = np.abs(np.sin(along * np.pi / .0042)); D.h -= on * .0007 * (1 - pucker) * np.exp(-((inner + .0026) / .0018) ** 2); D.shade -= on * .16 * (1 - pucker) ** 2 * np.exp(-((inner + .0026) / .0018) ** 2)
        # the strap goes straight across, from sole to sole, with a slot in its middle
        D.panel(np.minimum((s - .552) * L, (.640 - s) * L), .0011)
        slot = np.minimum(.0125 * D.k - w, 1) ; lens = (.0021 * (1 - (w / (.0125 * D.k)).clip(0, 1) ** 2.5) * D.k - np.abs(s - .597) * L); hole = step(-.0003, .0005, lens) * (slot > 0); D.h -= .0016 * hole; D.shade -= .52 * hole; D.h += .0004 * np.exp(-((lens + .0010) / .0006) ** 2) * (w < .0150 * D.k)
        D.panel((.17 - s) * L, .0005); D.stitch(D.edge, .0032)


class Flats(Style):
    top, spring, welt, toe, turn, point, front, y_front, y_side, y_back, gap, collar, creases, room, fine = .0085, 0.0, .0006, .0090, .71, 2.4, .775, .046, .032, .050, .0026, .0004, .0002, .003, .6
    side, tongue, box, blunt, full, arch_toe, lined, shown = .0030, False, .0300, .036, 2.6, 2.0, .009, .0085
    tight = .004
    look = dict(name="Sapatilha", colour="#8d2f3c", tint2="#221a17", tint3="#d9bfa3", weave="leather", rough=.40, fuzz=0)

    def draw(self, D):
        D.panel(.0035 - D.edge, .0009, seam=False); D.stitch(D.edge, .0050)

    def sole(self, D):
        D.groove((D.v - .8) * .02, .0004, .0005)


class Boot(Style):
    laces, top, wedge, heel, welt, spring, toe, point, turn, blunt, arch_toe = 8, .019, .007, .012, .0024, .005, .0140, 2.5, .69, .038, 2.2
    front, y_front, y_side, y_back, collar, snug, creases = .33, .165, .155, .165, .003, .45, .0010
    gap, box, sock, full = .0062, .057, "crew", 2.4
    lace_from, lace_to, eyelet, open_, lace, lace_thick = .014, .150, .0165, .0095, .0021, .0016
    look = dict(name="Bota", colour="#7a5230", tint2="#2a211b", tint3="#c9a35c", weave="leather", rough=.58, fuzz=.05)

    def draw(self, D):
        L = .247 * D.k; s = D.s
        D.panel((s - .79 - 30 * (D.w / D.k) ** 2 * .3) * L, .0010, double=True); stays(D, self, .162, .028, double=True); D.panel((.21 - s + .8 * (.05 - D.y)) * L, .0009, double=True); D.panel(.020 - D.edge, .0014)

    def sole(self, D):
        D.h += .0016 * (np.abs((D.u * D.wide / .0085) % 1 - .5) < .27) * (D.v < .42); D.stitch((D.v - .93) * .045); D.groove((D.v - .5) * .045, .0008)


class HighTop(Sneaker):
    front, y_front, y_side, y_back, collar, snug, laces, wedge, sock = .33, .150, .138, .150, .002, .45, 8, .002, "short"
    gap, box, toe = .0062, .047, .015
    lace_from, lace_to, eyelet, open_ = .012, .140, .0165, .0100
    look = dict(name="Tênis cano alto", colour="#1f2126", tint2="#efece4", tint3="#f3f1ea", weave="poplin", rough=.80, fuzz=.15)

    def draw(self, D):
        L = .247 * D.k; s = D.s
        cap = (s - .862 - 1.0 * (D.y - .040).clip(0) - .10 * (D.w / D.k / .04) ** 2) * L; D.panel(cap, .0016, .5, seam=False); D.panel(np.minimum((.037 + .008 * step(.62, .88, s) - D.y) * D.k, .0002 - cap), .0010, .5, seam=False)
        stays(D, self, .150, .027, double=True); D.panel((.058 - s) * L, .0006); D.stitch(D.edge - .003); D.stitch(D.edge - .0055)


def vents(D, a, b):
    L = .247 * D.k
    for i in range(4):
        for j in range(-3 + i % 2, 4 - i % 2):
            r = np.hypot((D.s - a - (b - a) * i / 3) * L, D.w - j * .0062 * D.k); D.h -= .0009 * step(.0013, .0007, r); D.shade -= .45 * step(.0014, .0007, r)


STYLES = dict(sneaker=Sneaker, runner=Runner, oxford=Oxford, loafer=Loafer, flats=Flats, boot=Boot, hightop=HighTop)
if __name__ == "__main__":
    for key in sys.argv[1:] or STYLES:
        build(key, STYLES[key]())
