"""groom.py : the haircuts as a hairdresser leaves them. The strands that were measured and combed (build_scan_hair.py, comb.py, sleek.py, pony.py) get what they lacked: a hairline that thins out,
height at the crown, a tail and a bun that are seen from the front, waves and curls where the cut is called so, clippers' work at the sides, braids that begin at the skin.

Once a file (it marks what it has done), after pony.py and before build_crowd.py. Usage: python3 groom.py [cut ...]"""
import os
import sys

import numpy as np
from numba import njit, prange
from scipy.spatial import cKDTree

import build_hair as bh
import build_scan_hair as bs
import comb
import pack
import paths
from build_hair import step, unit

HAIR = os.path.join(paths.PEOPLE, "hair"); C = np.array([0, 4.5, -.5])  # the middle of the head, centimetres


@njit(parallel=True, cache=True)
def _away(D, low, cell, X, d, n):
    for i in prange(len(X)):
        g = np.zeros(3); d[i] = bh.away(D, low, cell, X[i], g); n[i] = g


def away(D, X):
    """How far points are from the skin, and the way out."""
    Y = X.reshape(-1, 3).astype("f8"); d, n = np.empty(len(Y)), np.empty((len(Y), 3)); _away(D, bh.LOW, bh.CELL, Y, d, n); return d.reshape(X.shape[:-1]), n.reshape(X.shape)


def length(X):
    return np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1)


def way(X):
    """Centimetres from the root, at every point."""
    return np.concatenate([np.zeros((len(X), 1)), np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=2), 1)], 1)


def spaced(X, m, upto=None):
    """The same paths told by m points at even steps, as far as upto (centimetres a strand)."""
    s = way(X); L = s[:, -1] if upto is None else np.minimum(upto, s[:, -1]); out = np.empty((len(X), m, 3)); t = np.linspace(0, 1, m)
    for i in range(len(X)):
        for e in range(3):
            out[i, :, e] = np.interp(t * L[i], s[i], X[i, :, e])
    return out


def smooth(X, rounds):
    for _ in range(rounds):
        X[:, 1:-1] = X[:, 1:-1] * .5 + (X[:, :-2] + X[:, 2:]) * .25
    return X


def standing(D, X, least):
    """No point nearer to the skin than this (a number, or one a point); the roots stay."""
    root = X[:, 0].copy()
    for _ in range(3):
        d, n = away(D, X); X = X + n * np.maximum(least - d, 0)[..., None]
    X[:, 0] = root; return X


def lying(D, X, high):
    """No point farther from the skin than high (a number, or one a point)."""
    root = X[:, 0].copy()
    for _ in range(3):
        d, n = away(D, X); X = X - n * np.maximum(d - high, 0)[..., None]
    X[:, 0] = root; return X


def locks(X, many, r, at=(.0, .35, .7, 1.0)):
    """Which of so many locks each strand belongs to: those whose paths are alike."""
    m = X.shape[1]; F = np.concatenate([X[:, int(a * (m - 1))] * w for a, w in zip(at, (1.0, .8, .7, .6))], 1); return cKDTree(F[r.choice(len(X), many, replace=len(X) < many)]).query(F)[1]


# ---- the hairline

def line(p):
    """Centimetres behind the front hairline, as straight and as uneven as it is on people: no waves of one size."""
    u = p[:, 0] * 1.3 + p[:, 2] * .9 - p[:, 1] * .7; old = .16 * np.sin(u * 1.9) + .12 * np.sin(u * 5.1 + 1) + .08 * np.sin(u * 13.7 + 2 * np.sin(u * 3)); return bh.inside(p) - old + .16 * np.sin(u * .83 + 1.1) * np.sin(u * .31 + 4) + .10 * np.sin(u * 2.7 + 3 * np.sin(u * .71))


def thick(d):
    """How much of the hair stands so far behind the line: single hairs, then more, all of it after thirteen millimetres."""
    return .03 * step(-.5, -.1, d) + .37 * step(-.2, .4, d) + .60 * step(.2, 1.15, d)


def shell(p):
    """The ear, on which no hair of the head grows."""
    a = np.abs(p[:, 0]); return (a > 7.5) & (p[:, 1] < 3.8) & (p[:, 2] > -2.7) & (p[:, 2] < 1.7) | bs.bare_ear(p)


def roots(head, many, r, dense):
    """Places on the skin where hair grows, as thick as dense(points) says (0..1), with the way out."""
    p, t = head.middle, head.t; w = head.area * dense(p) * (p[:, 1] > -9) * ~shell(p); q, n = np.zeros((0, 3)), np.zeros((0, 3))
    while len(q) < many:
        i = r.choice(len(p), many * 2, p=w / w.sum()); a = r.random((len(i), 2)); a = np.where(a.sum(1, keepdims=True) > 1, 1 - a, a); s = np.stack([1 - a.sum(1), a[:, 0], a[:, 1]], 1); x = (head.p[t[i]] * s[..., None]).sum(1); ok = (r.random(len(i)) < np.clip(dense(x) / np.maximum(dense(p[i]), 1e-6), 0, 1.5) / 1.5) & ~shell(x)
        q, n = np.concatenate([q, x[ok]]), np.concatenate([n, unit((head.n[t[i]] * s[..., None]).sum(1))[ok]])
    return q[:many], n[:many]


def grown(p):
    """How thick hair stands all over the head: the front line, the temples, the nape, whose line runs out in single hairs."""
    front = thick(line(p)); t = step(-1.5, -4.5, p[:, 2]); low = 1.9 - 4.3 * t - .4 * step(4, 0, np.abs(p[:, 0])) * t + .25 * np.sin(p[:, 0] * 2.1 + np.sin(p[:, 0] * .9)); back = .05 * step(low - .9, low, p[:, 1]) + .95 * step(low - .2, low + 1.6, p[:, 1])
    return np.where(p[:, 2] > 0, front, back) * ~shell(p)


def burn(p):
    """Before the ear: 0 above, 1 where a sideburn grows, which is never drawn back."""
    return step(4.2, 2.6, p[:, 1]) * step(-1.2, -.4, p[:, 2]) * (np.abs(p[:, 0]) > 5)


def down_of(q, n, m, r, long, lean=(0, -1.0, -.25), turn=.18, off=.10):
    """Short hairs that lie on the skin and point down, or as lean says."""
    w = np.broadcast_to(np.asarray(lean, float), q.shape) + r.normal(size=q.shape) * turn; w = unit(w - (w * n).sum(1, keepdims=True) * n); s = np.linspace(0, 1, m)[None, :, None] * long[:, None, None]; side = np.cross(w, n) * (r.normal(size=(len(q), 1)) * .10); return q[:, None] + w[:, None] * s + side[:, None] * s * s + n[:, None] * (np.minimum(s * .35, off + s * .06) - s * s / 20)


def drawn_back(D, q, T, k, layer, r, many, height):
    """Paths over the head from every root to the knot at T: many points; height(places on the head as directions): centimetres the hair stands off there; layer 0 inner to 1 outer."""
    r0 = np.linalg.norm(q - C, axis=1); u0 = (q - C) / r0[:, None]; w = np.arccos(np.clip(u0 @ k, -1, 1)); t = np.linspace(0, 1, many)[None, :, None]; sw = np.maximum(np.sin(w), 1e-3)[:, None, None]
    U = (np.sin((1 - t) * w[:, None, None]) * u0[:, None] + np.sin(t * w[:, None, None]) * k) / sw; side = unit(np.cross(u0, k)); lock = locks(np.stack([u0, unit(u0 + k)], 1) * 9, 520, r, (0, 1.0)); bow = (r.normal(size=520) * .016)[lock] + r.normal(size=len(q)) * .006
    U = unit(U + side[:, None] * (bow[:, None] * np.sin(np.pi * t[0, :, 0])[None])[..., None]); X = C + U * r0[:, None, None]; s = np.clip(t[0, :, 0], 0, 1); rise = step(0, .30, s) * step(1.0, .80, s) + 1e-3; lift = .05 + (.10 + .90 * layer[:, None]) * (.32 + height(U)) * rise[None] + (r.normal(size=520) * .05)[lock][:, None] * rise
    for _ in range(4):
        d, g = away(D, X); X = X + g * (lift - d)[..., None]; X[:, 0] = q
    return X


def ringed(q, T, k):
    """Where round the knot each hair comes in: from above at its top, from below at its foot. As an angle, and the two ways across the knot."""
    a_ = np.array([1.0, 0, 0]); b_ = unit(np.cross(k, a_)); b_ = b_ * np.sign(b_[1]); v = q - C; v = v - (v @ k)[:, None] * k; return np.arctan2(v @ b_, v @ a_), a_, b_


def on_skin(D, k):
    s = np.linspace(8, 16, 800); d, _ = away(D, C + s[:, None] * k); return C + k * s[np.argmin(np.abs(d))]


def tied(name, head, D, n_all, m, r):
    """A tail or a bun, high at the back of the crown, where it is seen from the front too; hair drawn there loosely, with height over the crown; fine hairs along the line, a few loose locks before the ears."""
    tail = name.startswith("ponytail"); up = np.radians(57 if tail else 52); k = np.array([0, np.sin(up), -np.cos(up)]); T = on_skin(D, k); loose = sum(l[3] for v in LOOSE.values() for l in v); fine, wound, side_ = 3400, 460 if tail else 0, 700; many = n_all - fine - loose - wound - side_
    q, n = roots(head, many, r, lambda p: grown(p) * (1 - .97 * burn(p))); layer = r.random(many) ** .8; ang, a_, b_ = ringed(q, T, k); deep = np.sqrt(np.clip(.15 + .85 * layer * r.random(many) ** .15, 0, 1)); crown = unit(np.array([0, 1.0, -.15]))
    X = drawn_back(D, q, T, k, layer, r, 60, lambda U: (1.15 if tail else 1.0) * np.exp(-(np.arccos(np.clip(U @ crown, -1, 1)) / .62) ** 2) + .22 * np.exp(-((np.abs(U[..., 0]) - .75) / .3) ** 2)); neck = 1.0  # half the width where it is tied
    disc = np.stack([np.cos(ang), np.sin(ang)], 1) * deep[:, None]; end = T + k * 1.15 + (disc[:, :1] * a_ + disc[:, 1:] * b_) * neck; e = step(.70, 1, np.linspace(0, 1, 60))[None, :, None]; X = X + (end[:, None] - X[:, -1:]) * e; X = standing(D, X, .04)
    lock = locks(np.stack([disc * 3, disc * 3], 1), 90, r, (0, 1.0)); g = np.random.default_rng(11)
    if tail:
        long = 41.0; s = np.linspace(0, 1, 70) * long; tilt = np.radians(70 - 162 * (1 - np.exp(-s / 6.6))); d = np.stack([0 * s, np.sin(tilt), -np.cos(tilt)], 1); p = np.concatenate([np.zeros((1, 3)), np.cumsum((d[1:] + d[:-1]) * .5 * np.diff(s)[:, None], 0)]); over = np.stack([0 * s, np.cos(tilt), np.sin(tilt)], 1)
        wide = neck * (1 + 2.5 * (1 - np.exp(-np.maximum(s - .7, 0) / 2.9)) - 1.5 * step(.5, 1, s / long)); flat = .78; q2 = disc * (1 + .16 * r.normal(size=(many, 1))); lx, ly = g.normal(size=(2, 90)) * .55; ph = g.random((2, 90)) * 6.28; f = step(3, 14, s)
        Y = T + k * 1.15 + p[None] + (q2[:, :1] * wide[None] + (lx[lock][:, None] + .55 * np.sin(s[None] / 15 * 6.28 + ph[0][lock][:, None])) * f[None])[..., None] * a_ + (q2[:, 1:] * wide[None] * flat + (ly[lock][:, None] + .45 * np.sin(s[None] / 17 * 6.28 + ph[1][lock][:, None])) * f[None])[..., None] * over[None]
        mid = np.zeros((90, 70, 3)); np.add.at(mid, lock, Y); mid /= np.maximum(np.bincount(lock, minlength=90), 1)[:, None, None]; Y = Y + (mid[lock] - Y) * ((.12 + .5 * g.random(90))[lock][:, None] * step(8, 34, s)[None])[..., None]; Y = Y + (r.normal(size=(many, 1, 3)) * .22) * f[None, :, None] * np.linspace(.2, 1, 70)[None, :, None]
        reach = long * (1 - .08 * deep - .22 * g.random(90)[lock] - .40 * r.random(many) ** .85); Z = np.concatenate([X, Y[:, 1:]], 1); base = way(X)[:, -1]; upto = base + reach
    else:
        turns, R, thin = 1.70, 2.6, 1.62; f = np.linspace(0, 1, 90); fi = 2 * np.pi * turns * f; ring = R * step(-.05, .22, f) * (1 + .10 * f); hi = 1.15 + 3.3 * step(0, .16, f) - 2.9 * step(.16, 1.0, f); c = T + k * hi[:, None] + (np.cos(fi)[:, None] * a_ + np.sin(fi)[:, None] * b_) * ring[:, None]; tg = unit(np.gradient(c, axis=0)); A = unit(np.cross(tg, k + 1e-3)); B = np.cross(A, tg); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]); fat = thin * (.72 + .28 * step(0, .2, f)) * (1 - .45 * step(.80, 1, f)); lay = ang[:, None] + s[None] / 8.5 * 2 * np.pi + (g.normal(size=90) * .25)[lock][:, None]; rad = np.sqrt(np.clip(deep ** 2 + .03 * r.normal(size=many), 0, 1.15))[:, None] * fat[None]
        Y = c[None] + (A[None] * np.cos(lay)[..., None] + B[None] * np.sin(lay)[..., None]) * rad[..., None] + (r.normal(size=(many, 1, 3)) * .06 + (g.normal(size=(90, 1, 3)) * .10)[lock]) * step(.05, .2, f)[None, :, None]; stray = r.random(many) < .012; Y += (r.normal(size=(many, 1, 3)) * .55 * stray[:, None, None]) * (f ** 2)[None, :, None]
        Z = np.concatenate([X, Y[:, 4:]], 1); upto = way(Z)[:, -1] * (1 - .20 * r.random(many) ** 1.5)
    Z = smooth(Z, 3); sZ = way(Z); base = sZ[:, 59]; out = np.empty((many, m, 3)); h = np.linspace(0, 1, m); near = 1 + 1.5 * np.exp(-((h - .40) / .10) ** 2) if tail else np.ones(m)  # points stand closer where it turns at the knot
    for i in range(many):
        L = min(upto[i], sZ[i, -1]); at = base[i] / L; w = np.interp(np.linspace(0, 1, 200), [0, 1], [1, 1]) + (1.6 * np.exp(-((np.linspace(0, 1, 200) - at - .05) / .07) ** 2) if tail else 0); c_ = np.concatenate([[0], np.cumsum((w[1:] + w[:-1]) / 2)]); u = np.interp(h, c_ / c_[-1], np.linspace(0, 1, 200)) * L
        for e_ in range(3):
            out[i, :, e_] = np.interp(u, sZ[i], Z[i, :, e_])
    out = standing(D, smooth(out, 1), .05); parts, normals, tags = [out], [n], [np.zeros(many, int)]
    if wound:  # the tie: an elastic wound round the hair where it leaves the head
        a = np.linspace(0, 1, m)[None] * 2 * np.pi * 1.25 + r.random((wound, 1)) * 6.28; v = r.random((wound, 2)) * 2 - 1; rr = neck * 1.02 + .26 + .20 * v[:, :1] * np.sqrt(np.clip(1 - v[:, 1:] ** 2, 0, 1)); hh = 1.35 + .42 * v[:, 1:]; W = T + (np.cos(a) * rr)[..., None] * a_ + (np.sin(a) * rr)[..., None] * b_ + hh[..., None] * k; parts.append(W); normals.append(np.repeat(k[None], wound, 0)); tags.append(np.full(wound, 1))
    A_, an, at_ = aside(head, D, m, r); P, N = zip(*[small(head, D, q, k, fine, m, r), (A_, an), sideburns(head, side_, m, r)]); parts += P; normals += N; tags += [np.zeros(fine, int), at_, np.zeros(side_, int)]
    return np.concatenate(parts), np.concatenate(normals), np.concatenate(tags)


def small(head, D, q0, k, many, m, r, curl=1.0):
    """New hair along the whole line: fine, short, each its own way, most of it lying back with the rest, some of it curling out at the temples and the nape."""
    def where(p):
        d = np.where(p[:, 2] > 0, line(p), 9); low = 1.9 - 4.3 * step(-1.5, -4.5, p[:, 2]); e = np.where(p[:, 2] <= 0, p[:, 1] - low, 9); return np.exp(-((d - .15) / .42) ** 2) + .5 * np.exp(-((e - .3) / .8) ** 2) * (p[:, 1] < 6) + 1e-9
    q, n = roots(head, many, r, lambda p: where(p) * (1 - .8 * burn(p))); d = np.where(q[:, 2] > 0, line(q), .5); v = k * 12 + C - q; v = unit(v - (v * n).sum(1, keepdims=True) * n); temple = step(3.5, 6, np.abs(q[:, 0])) * (q[:, 2] > 0); v = unit(v + r.normal(size=v.shape) * (.30 + .30 * curl * temple[:, None]) + np.array([0, -1.0, 0]) * (curl * temple * .55 * r.random(many) + .5 * (q[:, 2] <= 0) * r.random(many))[:, None]); v = unit(v - (v * n).sum(1, keepdims=True) * n * .92)
    L = (.35 + 1.7 * r.random(many) ** 1.8) * (.55 + .75 * step(-.5, .7, d)) * (1 + (.7 * curl - .4) * temple); s = np.linspace(0, 1, m)[None, :, None] * L[:, None, None]; side = np.cross(v, n) * (r.normal(size=(many, 1)) * .16); X = q[:, None] + v[:, None] * s + side[:, None] * s * s + n[:, None] * (np.minimum(s * .30, .06 + s * .07) - s * s / 22); return smooth(lying(D, standing(D, X, .03), .06 + .13 * s[..., 0]), 1), n


LOOSE = {1: ((7.5, 4.7, 12.0, 38, .55), (6.2, 3.7, 6.5, 24, .40), (6.9, 4.3, 9.0, 8, 1.6)), -1: ((7.0, 4.4, 9.5, 30, .50), (5.6, 3.3, 5.5, 18, .45), (7.7, 4.8, 12.5, 10, 1.7), (6.4, 3.9, 7.0, 8, 1.3))}  # where each grows, how long, how many hairs, how far they stray


def aside(head, D, m, r):
    """The loose hair that frames the face: a few thin locks from the temple down before the ear, not alike left and right, close to the cheek in a slight wave, each hair as long as it is; and single ones. With them the side each is on."""
    out, nor, tag = [], [], []; F = head.middle; front = np.flatnonzero((np.abs(F[:, 0]) > 4.6) & (F[:, 2] > .2) & (F[:, 1] < 9) & (F[:, 1] > -9)); g = np.random.default_rng(3)
    for sign, all_ in LOOSE.items():
        for y0, z0, long, many, free in all_:
            p, n = roots(head, many, r, lambda x: np.exp(-(np.linalg.norm(x[:, 1:] - np.array([y0, z0]), axis=1) / (.22 + .2 * free)) ** 2) * (x[:, 0] * sign > 4) + 1e-12); L = long * (.30 + .70 * r.random(many) ** .65); drop = np.linspace(0, 1, m)[None] * L[:, None]; near_ = step(0, 3, drop); a, b = g.random(2) * 6.28; own = r.normal(size=(4, many, 1)); swing = 2 * np.pi * drop / (7.5 + 1.2 * own[2])
            y = p[:, 1:2] - drop * .97; z = p[:, 2:3] * (1 - near_) + near_ * (z0 - .3 - .05 * drop + (.38 + .16 * own[2]) * np.sin(swing + a) + free * (.10 + .035 * drop) * own[0]); near = cKDTree(F[front][:, 1:]).query(np.stack([y, z], -1).reshape(-1, 2), k=6)[1]; same = np.where(np.sign(F[front][near][:, :, 0]) == sign, np.abs(F[front][near][:, :, 0]), 0).max(1).reshape(y.shape); same = np.where(same > 0, same, 6.2)
            x = np.maximum(same, np.maximum.accumulate(same - .02, 1) - .17 * drop) + .07 + near_ * (.10 + .13 * (1 + np.sin(swing * .9 + b)) + free * .10 * np.abs(own[1]) + .02 * drop * free * np.abs(own[3])); X = np.stack([sign * x, y, z], -1); X = X + (p - X[:, 0])[:, None] * np.exp(-drop / 1.2)[..., None]; X[:, 0] = p; out.append(standing(D, smooth(X, 3), .08)); nor.append(n); tag.append(np.full(many, 2 if sign > 0 else 3))
    return np.concatenate(out), np.concatenate(nor), np.concatenate(tag)


def sideburns(head, many, m, r, low=-.6, full=2.6, long=1.0):
    """Short fine hair before the ear that runs out in single hairs. low: how far down the last of it grows, full: from where on there is all of it."""
    q, n = roots(head, many, r, lambda p: burn(p) * step(-.35, .7, line(p)) * step(low, full, p[:, 1]) + 1e-9); return down_of(q, n, m, r, long * (.5 + .9 * r.random(many)) * np.clip(.45 + (q[:, 1] - low - .6) / 5, .35, 1.2), (0, -1.0, -.12)), n


def nape(D, X, r, low=-5.0, high=.30):
    """Behind the ears and down the neck cut hair is shorn into the skin: it lies closer the lower it is, and ends by single hairs in no straight line."""
    y, z = X[..., 1], X[..., 2]; back = (z < -1.0) & (y < 2.5); cap = np.where(back, high + 3.2 * step(-3.5, 2.5, y), 9.0); root = X[:, 0].copy(); d, n = away(D, X); X = X - n * np.maximum(d - cap, 0)[..., None]; X[:, 0] = root; g = np.random.default_rng(2)
    end = low + .10 * np.abs(X[..., 0]) ** 1.4 + (g.normal(size=160) * .45)[locks(X, 160, r)][:, None] + (1.9 * r.random(len(X)) ** 1.7)[:, None]; return bs.above(X, (z < -1.0) & (y < end) & (np.arange(X.shape[1]) > 0)[None], X.shape[1])


def kept(h, a):
    """The strands of a cut as they are drawn, their ways out of the skin."""
    _, P = comb.strands(h, a); return P.astype("f8"), a["strand_normal"] / 127.0


def relined(head, D, X, n, r, fine, k, short=None, front=1.5):
    """The same cut with a hairline that thins out: what grows within a centimetre and a half of it is planted anew, as thick as hair stands there, each hair going the way of those beside it; short fine hairs among them.
    k: which way the fine hairs lie; short(places): how long hair is there at most. As many strands as before."""
    many, m = X.shape[:2]; q = X[:, 0]; t = step(-1.5, -4.5, q[:, 2]); low = 1.9 - 4.3 * t; edge = np.where(q[:, 2] > 0, line(q) < front, q[:, 1] - low < 1.7) | shell(q); S = X[~edge]; L = length(S); full = S[L > np.percentile(L, 20)]
    ref = roots(head, 40000, r, lambda p: np.ones(len(p)))[0]; w = grown(ref) * (ref[:, 1] > -6); t = step(-1.5, -4.5, ref[:, 2]); near = np.where(ref[:, 2] > 0, line(ref) < front, ref[:, 1] - 1.9 + 4.3 * t < 1.7); inner = cKDTree(q[~edge]).query_ball_point(ref[~near & (w > .9)][:2000], 1.0, return_length=True).mean() / np.pi; area = head.area[(head.middle[:, 1] > -30)].sum()
    want = int(np.clip(inner * area * (w * near).sum() / len(ref), 200, .5 * many)); p, pn = roots(head, want, r, lambda x: grown(x) * np.where(x[:, 2] > 0, line(x) < front, x[:, 1] - 1.9 + 4.3 * step(-1.5, -4.5, x[:, 2]) < 1.7) + 1e-12); N = p[:, None] + bs.between(full if len(full) > 500 else S, p, r, .9)
    if short is not None:
        N = spaced(N, m, np.minimum(short(p) * (.8 + .4 * r.random(want)), length(N)))
    d = np.where(p[:, 2] > 0, line(p), 9); some = np.flatnonzero((d < 1.2) & (r.random(want) < .55 * step(1.2, .1, d))); N[some] = spaced(N[some], m, length(N[some]) * (.25 + .6 * r.random(len(some)))); N = standing(D, N, np.minimum(.04 + .05 * way(N), .15)); Y, yn = small(head, D, None, k, fine, m, r, 0.0); spare = len(S) + want + fine - many; stay = np.ones(len(S), bool)
    if spare > 0:  # what is hidden goes first
        deep = bs.covered(head, S)[:, m // 3:].mean(1); stay[r.choice(len(S), min(spare, len(S) - 1), replace=False, p=(lambda z: z / z.sum())(step(np.percentile(deep, 30), np.percentile(deep, 90), deep) + .02))] = False
    return np.concatenate([S[stay], N, Y])[:many], np.concatenate([n[~edge][stay], pn, yn])[:many]


# ---- what is done to which cut: (strands, ways out, tags or none, how many guides each tag has, what changes in the cut's description)

def tie_up(name, head, D, h, a, r):
    X, n, tag = tied(name, head, D, h["strands"], h["shape_points"], r)
    if name.endswith("fringe"):  # over the forehead lies the fringe this cut had, running out at both temples into longer hair
        F, fn = kept(h, a); on = (F[:, -1, 2] > 5) & (F[:, -1, 1] > 1.5) & (F[:, 0, 2] > -1) & (length(F) > 3); F, fn = F[on], fn[on]; g = np.abs(F[:, -1, 0]); e = np.flatnonzero((g > 3.6) & (r.random(len(g)) < .75)); more = step(3.4, 5.6, g[e]) * (.6 + .6 * r.random(len(e))); t = np.linspace(0, 1, F.shape[1])[None]; way_ = np.stack([np.sign(F[e, -1, 0]) * .95, -1.7 * np.ones(len(e)), -.75 * np.ones(len(e))], 1); F[e] += way_[:, None] * (more[:, None] * t ** 1.6)[..., None]; F[e] = standing(D, F[e], np.minimum(.25, .05 + .05 * way(F[e])))
        out = r.choice(np.flatnonzero(tag == 0), len(F), replace=False); X[out], n[out] = F, fn; print("fringe", len(F))
    return X, n, (tag, {0: None, **({1: 6} if (tag == 1).any() else {}), 2: 12, 3: 12}), dict(bends=28)


BACK = unit(np.array([0, .75, -.66]))


def barbered(head, D, X, n, r, fine=2600, k=BACK, side=1500, low=-1.2, full=.8, end=-5.0, short=None):
    """What all short cuts share: the soft line in front, sideburns that point down and run out, the nape shorn into the skin."""
    many, m = X.shape[:2]; far = burn(X[:, 0]) > .5; X, n = relined(head, D, X[~far], n[~far], r, fine, k, short); X = nape(D, X, r, end); far = burn(X[:, 0]) > .5; X, n = X[~far], n[~far]; side = max(side, many - len(X)); Y, yn = sideburns(head, side, m, r, low, full); stay = r.permutation(len(X))[:many - side]; return np.concatenate([X[stay], Y]), np.concatenate([n[stay], yn])


def slick(name, head, D, h, a, r):
    X, n = barbered(head, D, *kept(h, a), r); return X, n, None, {}


def quiffed(name, head, D, h, a, r):
    """The hair over the forehead stands up and is laid back from there: highest in front, lower towards the crown, close at the sides."""
    X, n = kept(h, a); m = X.shape[1]; q = X[:, 0]; w = step(6.5, 9.5, q[:, 1]) * step(-7, 3.5, q[:, 2]) * step(7.2, 4.6, np.abs(q[:, 0])) * step(3.0, 8.0, length(X)); t = np.linspace(0, 1, m)[None]; g = np.random.default_rng(6); lock = locks(X, 150, r, (0, .5, .8, 1)); u = step(0, .42, t) * (1 - .62 * step(.45, 1, t))
    front = step(-2.0, 6.5, q[:, 2]); rise = (1.0 + 2.3 * front) * (.88 + .24 * g.random(150)[lock]) * (.70 + .30 * r.random(len(X)) ** .5); X = X + (np.array([0, 1.0, 0])[None, None] * (rise * w)[:, None, None] + np.array([0, 0, 1.0])[None, None] * ((1.5 * front - .2) * w)[:, None, None] + np.array([1.0, 0, 0])[None, None] * ((g.normal(size=150) * .28)[lock] * w)[:, None, None]) * u[..., None]
    u = r.random((len(X), 1)); y, z = X[..., 1], X[..., 2]; back = step(1.0, -5.5, z); X = lying(D, X, 9 - back * (8.7 - 1.5 * step(2, 11, y) - .3 * u)); X = bs.above(X, ((np.abs(X[..., 0]) > 6.0) & (X[..., 1] < 6.2 + 2.0 * u) | (X[..., 2] < -6.0) & (X[..., 1] < 3.2 + 2.6 * u)) & (np.arange(m) > 0)[None], m); X = smooth(X, 1)
    X, n = barbered(head, D, X, n, r, 1400); top = lambda p: step(6.4, 8.4, p[:, 1] + .12 * np.maximum(p[:, 2], 0)); X, n = clippers(head, D, X, n, r, lambda p: .30 + 1.9 * step(1.0, 8.0, p[:, 1]), top, 32000, 1200, (0, -1.0, -.60)); return X, n, None, {}


def clippers(head, D, X, n, r, long, top, many, fine=1500, lean=(0, -1.0, -.45), low=-1.6, full=.6):
    """The sides and the back shorn: long(places): what the clippers leave there, none of it where top(places) is 1. Cut anew, as thick as the skin has it; the top stays as it was."""
    all_, m = X.shape[:2]; keep = r.random(len(X)) < top(X[:, 0]); X, n = X[keep], n[keep]; q, qn = roots(head, many, r, lambda p: np.where(p[:, 1] < 4, np.maximum(grown(p), burn(p) * step(low, full, p[:, 1]) * step(-.35, .7, line(p))), grown(p)) * (1 - top(p)) + 1e-12); L = long(q) * (.75 + .5 * r.random(many)); lift = step(.4, 1.6, L)
    Y = down_of(q, qn, m, r, L, lean, .20, .06); Y = Y + qn[:, None] * (np.linspace(0, 1, m)[None] * (L * .42 * (1 - .5 * lift))[:, None])[..., None]; Z, zn = small(head, D, None, BACK, fine, m, r, 0.0); room = all_ - many - fine; stay = r.permutation(len(X))[:room]; return np.concatenate([X[stay], Y, Z]), np.concatenate([n[stay], qn, zn])


def faded(name, head, D, h, a, r):
    """A fade: next to nothing at the ears and the nape, then longer and longer up to the hair on top, which lies forward."""
    X, n = kept(h, a)
    u = r.random((len(X), 1)) ** 1.4; X = bs.above(X, ((np.abs(X[..., 0]) > 5.9) & (X[..., 1] < 7.4 + 1.7 * u) | (X[..., 2] < -6.0) & (X[..., 1] < 6.4 + 2.0 * u)) & (np.arange(X.shape[1]) > 0)[None], X.shape[1])  # what is long ends where the clippers begin
    X = smooth(lying(D, X, .12 + (1.25 + 1.0 * step(3.5, 8, X[..., 2])) * step(0, 2.5, way(X))), 1); top = lambda p: step(8.6, 10.6, p[:, 1] + .12 * np.maximum(p[:, 2], 0)); long = lambda p: .10 + 2.3 * step(1.5, 10.0, p[:, 1] + .10 * np.maximum(p[:, 2], 0)) ** 1.7; X, n = relined(head, D, X, n, r, 400, np.array([0, .3, .95]), None, 1.2)
    X, n = clippers(head, D, X, n, r, long, top, 36000); return X, n, None, {}


def buzzed(name, head, D, h, a, r):
    """Clipped alike all over, a little shorter at the sides, the line in front straight and soft."""
    X, n = kept(h, a); many, m = X.shape[:2]; long = lambda p: .30 + .50 * step(2, 9, p[:, 1]); q, qn = roots(head, many - 1500, r, lambda p: np.where(p[:, 1] < 4, np.maximum(grown(p), burn(p) * step(-1.2, .8, p[:, 1]) * step(-.35, .7, line(p))), grown(p)) + 1e-12); f = q - np.array([.8, 13.5, -6.5]); lean = unit(f * [1, .6, 1]) + np.array([0, -.8, 0]) * step(8, 3, q[:, 1])[:, None]; L = long(q) * (.75 + .5 * r.random(len(q))) * np.where(q[:, 2] > 0, .55 + .45 * step(0, 1.2, line(q)), 1)
    Y = down_of(q, qn, m, r, L, lean, .22, .05); Y = Y + qn[:, None] * (np.linspace(0, 1, m)[None] * (L * .55)[:, None])[..., None]; Z, zn = small(head, D, None, np.array([0, .3, .95]), 1500, m, r, 0.0); return np.concatenate([Y, spaced(Z, m, np.minimum(length(Z), .7))]), np.concatenate([qn, zn]), None, {}


def of(source, name):
    """The strands of another cut, as they were before this."""
    return kept(*pack.read(os.path.join(source, name + ".people")))


def closed_sides(X):
    """Between what falls before the shoulder and what falls behind it hair leaves the neck bare from the ear down: both are drawn towards each other there, and part only on the shoulder."""
    X = X.copy(); y, z = X[..., 1], X[..., 2]; j = np.argmin(np.abs(y + 13), 1); reach = y.min(1) < -11; front = np.where(reach, z[np.arange(len(X)), j] > -1.0, False); behind = reach & ~front; heights = np.arange(3, -20, -1.0)
    for sign in (1, -1):
        gap = []; edge = []
        for v in heights:
            on = (np.abs(y - v) < .8) & (X[..., 0] * sign > 3.0); f, b = z[on & front[:, None]], z[on & behind[:, None]]; f, b = (np.percentile(f, 2) if len(f) > 40 else 0, np.percentile(b, 98) if len(b) > 40 else 0); gap.append(max(f - b, 0)); edge.append((f, b))
        gap = np.convolve(np.pad(np.array(gap), 2, mode="edge"), np.ones(5) / 5, "valid"); edge = np.array(edge); h = -heights; g = np.interp(-y, h, gap) * step(3.5, .5, y) * step(-24, -15, y) * (X[..., 0] * sign > 1.5); f, b = np.interp(-y, h, edge[:, 0]), np.interp(-y, h, edge[:, 1])
        X[..., 2] += np.where(front[:, None], -g * .62 * np.exp(-np.maximum(z - f, 0) / 2.6), np.where(behind[:, None], g * .50 * np.exp(-np.maximum(b - z, 0) / 2.6), 0))
    return X


def rested(D, X, r, high=1.5):
    """What falls before the shoulders lies on the chest, and behind them on the back, instead of hanging before them: as deep as there is hair, no farther."""
    layer = r.random(len(X))[:, None]; y = X[..., 1]; cap = .15 + high * layer + 9 * step(-13.5, -8.0, y); root = X[:, 0].copy(); L = np.linalg.norm(np.diff(X, axis=1), axis=2)
    for _ in range(12):
        d, n = away(D, X); n[..., 1] *= .3; n = unit(n); pull = np.clip(d - cap, 0, 1.1) * (d < 8.9); X = X - n * pull[..., None]; X[:, 1:-1] = X[:, 1:-1] * .6 + (X[:, :-2] + X[:, 2:]) * .2
    for j in range(1, X.shape[1]):  # as long as it was
        v = X[:, j] - X[:, j - 1]; X[:, j] = X[:, j - 1] + v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6) * L[:, j - 1:j]
    X[:, 0] = root; return standing(D, X, np.minimum(.12, .02 + .05 * way(X)))


def filled(head, D, X, n, r, many, least=1.0):
    """Where little hair lies over the skin, along partings and at the crown, more of it grows: as much is taken from what is hidden."""
    q, qn = roots(head, 24000, r, lambda p: grown(p) * (p[:, 1] > 5)); thin = np.clip(least - bs.cover(X, q), 0, 1) ** 1.2 * (np.where(q[:, 2] > 0, line(q) > .6, True)); k = r.choice(len(q), many, replace=False, p=(thin + 1e-9) / (thin + 1e-9).sum()); S = X[length(X) > np.percentile(length(X), 30)]; Y = q[k][:, None] + bs.between(S, q[k], r, .6); Y = standing(D, Y, np.minimum(.05 + .05 * way(Y), .12))
    deep = bs.covered(head, X)[:, X.shape[1] // 3:].mean(1); p = step(np.percentile(deep, 40), np.percentile(deep, 95), deep) + .01; out = r.choice(len(X), many, replace=False, p=p / p.sum()); stay = np.ones(len(X), bool); stay[out] = False; return np.concatenate([X[stay], Y]), np.concatenate([n[stay], qn[k]])


def across(X):
    """Two ways across each strand: along the head or body it lies on, and out from it."""
    T = unit(np.gradient(X, axis=1)); mid = np.array([0, 4.0, -1.0]); o = X - mid; o[..., 1] = np.where(X[..., 1] < 4, 0, o[..., 1]); A = unit(np.cross(T, unit(o))); return T, A, np.cross(A, T)


def tide(q, r, wide=5.0):
    """A number between 0 and 1 for each place of the head that differs little from place to place."""
    k = r.normal(size=(6, 3)) / wide; a = r.random(6) * 6.28; return (np.sin(q @ k.T + a).sum(1) / 4.4 + .5)


def over_brow(X):
    """0 where hair still crosses the forehead: it lies flat there, and turns only when it falls beside the face."""
    return 1 - step(5.0, 8.5, X[..., 1]) * step(1.5, 4.5, X[..., 2])


def waved(X, r, high, long, start, many=110):
    """Waves: a lock swings as one, from side to side and a little in and out, its neighbours nearly with it. high, long: centimetres a wave swings and measures; start: how far from the root it begins."""
    n, m = X.shape[:2]; g = np.random.default_rng(21); lock = locks(X, many, r); q = X[:, 0]; count = np.maximum(np.bincount(lock, minlength=many), 1); mid = np.zeros((many, 3)); np.add.at(mid, lock, q); mid /= count[:, None]; C_ = np.zeros((many, m, 3)); np.add.at(C_, lock, X); C_ = smooth(C_ / count[:, None, None], 4); T, A, B = across(C_); A, B = unit(smooth(A, 6)), unit(smooth(B, 6)); s = way(C_)
    phase = tide(mid, g, 8.0) * .9 + g.normal(size=many) * .06; step_ = long * (.90 + .22 * g.random(many)); ramp = step(start, start + long * .9, s) * over_brow(C_); a = 2 * np.pi * (s / step_[:, None] + phase[:, None]); amp = (high * (.75 + .5 * g.random(many)))[:, None] * ramp; W = A * (np.sin(a) * amp)[..., None] + B * ((np.cos(a + .5) * .45 + .25) * amp)[..., None]
    loose = 1 + .22 * r.normal(size=(n, 1, 1)); X = X + (C_[lock] - X) * (.34 * ramp[lock])[..., None]; return X + W[lock] * loose


def ringlets(X, r, wide, turn, start, many=430, thick=.34):
    """Curls: every lock winds round the way it falls. wide: its radius, turn: how far down one turn goes."""
    n, m = X.shape[:2]; g = np.random.default_rng(22); lock = locks(X, many, r); s = way(X); C_ = np.zeros((many, m, 3)); count = np.maximum(np.bincount(lock, minlength=many), 1); np.add.at(C_, lock, X); C_ = smooth(C_ / count[:, None, None], 3); T, A, B = across(C_); sL = way(C_)
    sense = np.where(g.random(many) < .5, 1, -1); step_ = turn * (.82 + .4 * g.random(many)); a = 2 * np.pi * sense[lock][:, None] * (sL[lock] / step_[lock][:, None] + g.random(many)[lock][:, None] + r.normal(size=(n, 1)) * .035); w = (wide * (.72 + .5 * g.random(many)))[lock][:, None] * step(start, start + 7, s) * over_brow(X)
    own = X - C_[lock]; near = np.linalg.norm(own, axis=2, keepdims=True); limit = thick * (.6 + .8 * g.random(many))[lock][:, None, None]; tight = own * np.minimum(1, limit / np.maximum(near, 1e-6)); k = step(start * .5, start + 7, s)[..., None]; stray = (r.random(n) < .05)[:, None, None]; base = X * (1 - k) + (C_[lock] + tight) * k; X = np.where(stray, X * .5 + base * .5, base)
    return X + A[lock] * (np.cos(a) * w)[..., None] + B[lock] * (np.sin(a) * w)[..., None]


def fuller(X, by, r):
    """Volume: the whole of it stands off the head by so much more from the ears down."""
    s = way(X); T, A, B = across(X); return X + B * (by * step(2, 14, s) * (.4 + .6 * r.random((len(X), 1))))[..., None]


def ended(X, r, hem, uneven=2.2):
    """Cut at one height, each lock a little higher or lower, single hairs much."""
    lock = locks(X, 170, r); g = np.random.default_rng(23); return bs.above(X, X[..., 1] < hem + ((g.random(170) - .4) * uneven)[lock][:, None] + (r.random(len(X)) ** 2.2 * uneven * 1.6)[:, None], X.shape[1])


def long_cut(name, head, D, h, a, r, source=HAIR):
    """The long cuts: one length whatever the parting, partings without bare places, hair that lies on chest and back; waves and curls in those that are called so."""
    kind, _, comb_ = name.rpartition("_") if name.endswith(("_side", "_fringe", "_middle")) else (name, "", ""); base = dict(curly="long_wavy", shoulder="long_wavy", blowout="blowout" if comb_ != "side" else "long_straight").get(kind, kind); base = "long_straight" if comb_ == "side" and kind in ("curly", "shoulder", "long_wavy") else base
    X, n = of(source, base + ("_" + comb_ if comb_ in ("side", "fringe") else "")); many = h["strands"]; m = dict(long_wavy=32, shoulder=30, blowout=32, curly=48).get(kind, h["shape_points"]); room = int(many * h["shape_points"] / m); pick = r.permutation(len(X))[:room]; X, n = X[pick], n[pick]
    X = ended(X, r, -15.0 if kind == "shoulder" else -29.0); X, n = filled(head, D, X, n, r, int(.05 * len(X))); X = spaced(X, m); X = closed_sides(X); X = rested(D, X, r, dict(curly=2.6, blowout=2.4, long_wavy=2.0).get(kind, 1.5)); keep = X.copy(); brow = (X[:, -1, 1] > 1.5) & (X[:, -1, 2] > 5) & (X[:, 0, 1] > 6)  # a fringe stays straight
    if kind == "long_wavy":
        X = waved(fuller(X, .5, r), r, 1.35, 11.5, 6)
    elif kind == "shoulder":
        X = waved(fuller(X, .5, r), r, 1.05, 8.5, 5)
    elif kind == "blowout":
        X = waved(fuller(X, .7, r), r, 1.2, 17, 9, 110)
    elif kind == "curly":
        X = ringlets(fuller(X, .9, r), r, 1.0, 4.6, 4.5)
    X[brow] = keep[brow]; X = standing(D, X, np.minimum(.12, .02 + .05 * way(X))); stay = brow | bs.tamed(X, r, .3); X, n = X[stay], n[stay]; return X, n, None, dict(bends=dict(curly=42, long_wavy=28, shoulder=26, blowout=26).get(kind, 19), width=1.2 * (many / room) ** .5)


def parted_side(name, head, D, h, a, r):
    """Parted at the side: both halves rise from the parting without a step, the longer one sweeps over, sides and back are cut short; the long hair comes down on them close to the head and thins out there, so that no wing stands off over the ears."""
    X, n = kept(h, a); q = X[:, 0]; m = X.shape[1]; row = (q[:, 2] > 0) & (q[:, 1] > 8.5); move = X[:, 5, 0] - q[:, 0]; c = np.linspace(-4.6, 4.6, 93); at = c[np.argmin([((move[row] > 0) != (q[row, 0] > x)).mean() for x in c])]; print("parted at %.1f" % at)
    u = r.random((len(X), 1)); uneven = (np.random.default_rng(25).random(220) * 1.5)[locks(X, 220, r)][:, None]; X = bs.above(X, (np.abs(X[..., 0]) > 5.6) & (X[..., 1] < 5.0 + uneven + 3.6 * u ** 1.2) & (np.arange(m) > 1)[None], m); near = step(0, 5.0, np.abs(X[..., 0] - at)) + step(-4, -9, X[..., 2]); s = way(X); X = lying(D, X, .10 + (.16 + 1.70 * step(6.0, 11.8, X[..., 1])) * np.clip(.16 + .84 * near, 0, 1) * step(0, 2.2, s) * (1 - .52 * ((q[:, 0] - at) * np.sign(at) > 0) * step(-7, -3, q[:, 2]))[:, None] + .22 * u * step(5, 9, X[..., 1])); X = smooth(X, 2)
    X, n = relined(head, D, X, n, r, 900, BACK, None, 1.3); X, n = filled(head, D, X, n, r, 2500, 1.2)
    # what was planted at the line sweeps over with the rest: only now all of it is laid down, close to the head from the temples on, and ends there by single hairs
    u = r.random((len(X), 1)); X = bs.above(X, (np.abs(X[..., 0]) > 5.4) & ((X[..., 1] < 5.2 + 4.0 * u ** 1.2) | (X[..., 2] > 0) & (X[..., 1] < 8.8) & (line(X.reshape(-1, 3)).reshape(X.shape[:2]) < .5 - 1.5 * r.random((len(X), 1)) ** 1.6)) & (np.arange(m) > 1)[None], m); X = bs.above(X, (X[..., 2] < -5.0) & (X[..., 1] < 2.6 + 5.0 * u ** .8) & (np.arange(m) > 1)[None], m); side = step(8.2, 11.2, X[..., 1]); X = lying(D, X, np.minimum(.10 + .30 * way(X), .16 + .14 * u + 1.55 * side)); X = smooth(X, 1); X = standing(D, lying(D, X, .20 + .14 * u + 1.6 * side), np.minimum(.03 + .05 * way(X), .10)); top = lambda p: step(6.6, 8.4, p[:, 1] + .15 * np.maximum(p[:, 2], 0)); X, n = clippers(head, D, X, n, r, lambda p: .40 + 2.0 * step(1.0, 8.0, p[:, 1] + 3.6 * step(-2.0, -6.5, p[:, 2])), top, 30000, 1200, (0, -1.0, -.55), -1.6, .8)
    # no ledge where the long hair ends on the short: on people's heads the long comes to stand some millimetres higher than here, so its ends lie low, and the short is fuller under them and thinner towards the ear
    y, long, u = X[..., 1], (length(X) > 3.6)[:, None], r.random((len(X), 1)); X = lying(D, X, np.where(long, .05 + .10 * u + 1.75 * step(7.8, 11.2, y), .12 + (.18 + .34 * u) * step(3.2, 6.2, y + 3.6 * step(-2.0, -6.5, X[..., 2])) + 1.4 * step(8.2, 11.2, y))); return X, n, None, {}


def cropped(name, head, D, h, a, r):
    """A pixie: short all over, close at the nape and before the ears, longer on top, swept to the side over the forehead in fine points."""
    X, n = kept(h, a); m = X.shape[1]; q = X[:, 0]; g = np.random.default_rng(24); lock = locks(X, 300, r, (0, .2, .4, .6)); top = step(5.5, 9.5, q[:, 1]); front = step(3.0, 7.5, q[:, 2]) * top; long = (1.6 + 2.9 * top + 4.4 * front + .5 * step(1, 5, q[:, 1])) * (.70 + .40 * g.random(300)[lock]) * (.55 + .50 * r.random(len(X)) ** .7); X = spaced(X, m, long); s = way(X)
    X = lying(D, X, .08 + (.42 + .85 * step(6, 11, X[..., 1])) * step(0, 1.8, s) + .35 * r.random((len(X), 1)) * step(5, 9, X[..., 1])); mid = np.zeros((300, m, 3)); np.add.at(mid, lock, X); mid /= np.maximum(np.bincount(lock, minlength=300), 1)[:, None, None]; X = X + (mid[lock] - X) * (.62 * step(.45, 1, s / np.maximum(s[:, -1:], .1)) * step(1.5, 3.5, s[:, -1:]))[..., None]; X = smooth(X, 1)
    X, n = relined(head, D, X, n, r, 1800, np.array([.3, .2, .9]), None, 1.2); X, n = clippers(head, D, X, n, r, lambda p: .5 + 1.9 * step(-1, 6.5, p[:, 1]), lambda p: step(4.5, 7.5, p[:, 1]), 24000, 1500, (0, -1.0, -.20), -2.6, .2); return X, n, None, {}


def braided(name, head, D, h, a, r, source=HAIR):
    """Box braids: the scalp in small fields, the hair of each drawn flat over the skin into a braid that begins right there; none starts on the forehead, those in front hang beside the face."""
    many, m = h["strands"], h["shape_points"]; fringe = name.endswith("fringe"); S, _ = of(source, "long_straight" + ("_fringe" if fringe else "")); S = S[length(S) > 12] if not fringe else S; apart, pitch, thick_, hairs = 1.42, 2.1, .27, 9
    p, pn = roots(head, 14000, r, lambda x: step(.55, .8, grown(x)) * (x[:, 1] > -2.5) + 1e-9); ok = grown(p) > .55; p, pn = p[ok], pn[ok]; side = np.abs(p[:, 0]); pick = [int(np.argmin(np.where(p[:, 0] * z_ > 0, np.abs(side - .55) * 3 + np.abs(p[:, 2] - z), 99))) for z in np.arange(p[side < 1][:, 2].max() - .3, -5, -apart) for z_ in (1, -1)]; far = np.linalg.norm(p[:, None] - p[pick][None], axis=2).min(1)
    while far.max() > apart * .92:  # one more where it is widest, nearest first
        k = np.flatnonzero(far > apart * .92); k = int(k[far[k].argmin()]); pick.append(k); far = np.minimum(far, np.linalg.norm(p - p[k], axis=1))
    q0, qn = p[pick], pn[pick]; S = spaced(S, 48); key = lambda x: np.concatenate([x, np.sign(x[:, :1]) * 5 * ((x[:, 1:2] > 7) & (x[:, 2:] > -4))], 1); d, j = cKDTree(key(S[:, 0])).query(key(q0), k=12); O = S - S[:, :1]; w = np.exp(-(np.linalg.norm(O[j][:, :, 16] - np.median(O[j][:, :, 16], 1)[:, None], axis=2) / 2) ** 2) + 1e-6; w /= w.sum(1, keepdims=True); C_ = q0[:, None] + (O[j] * w[..., None, None]).sum(1)
    if not fringe:  # nothing across the face: what would hang there goes round it
        for _ in range(8):
            x, y, z = np.moveaxis(C_, -1, 0); inside = (z > 2.0) & (y < 9.6) & (y > -9) & (np.abs(x) < 8.3); C_[..., 0] += np.where(inside, np.sign(x + 1e-9) * np.minimum(8.3 - np.abs(x), .5), 0); C_[..., 2] -= np.where(inside & (y < 9.0), .28, 0); C_[:, 0] = q0; C_ = smooth(C_, 2); C_ = standing(D, C_, thick_ * 1.05)
    hem = C_[..., 1] < -13.0 + r.normal(size=(len(C_), 1)) * .9
    if fringe:
        hem |= (C_[..., 1] < 6.2 + r.normal(size=(len(C_), 1)) * .25) & (C_[..., 2] > 5.5) & (np.abs(C_[..., 0]) < 6.4)
    C_ = bs.above(C_, hem, 48); C_ = closed_sides(C_)
    for _ in range(40):  # none lies in another
        P = C_[:, 4:].reshape(-1, 3); who = np.repeat(np.arange(len(C_)), 44); pair = cKDTree(P).query_pairs(thick_ * 2.1, output_type="ndarray"); pair = pair[who[pair[:, 0]] != who[pair[:, 1]]]
        if not len(pair):
            break
        v = P[pair[:, 0]] - P[pair[:, 1]]; l = np.linalg.norm(v, axis=1, keepdims=True) + 1e-6; mv = np.zeros_like(P); c_ = np.zeros(len(P)); push = v / l * (thick_ * 2.1 - l) * .5; np.add.at(mv, pair[:, 0], push); np.add.at(mv, pair[:, 1], -push); np.add.at(c_, pair.reshape(-1), 1); C_[:, 4:] += (mv / np.maximum(c_, 1)[:, None]).reshape(len(C_), 44, 3); C_[:, 2:-1] = C_[:, 2:-1] * .7 + (C_[:, 1:-2] + C_[:, 3:]) * .15; C_ = standing(D, C_, thick_ * 1.05)
    C_ = spaced(C_, m); L = length(C_); s = way(C_); T, A, B = across(C_); A, B = unit(smooth(A, 4)), unit(smooth(B, 4)); size = thick_ * (.92 + .16 * r.random((len(C_), 1))) * (.55 + .45 * step(0, .9, s)) * (1 - .45 * step(.82, 1, s / L[:, None])); ang = s / pitch * 2 * np.pi + r.random((len(C_), 1)) * 6.28; X, N = [], []
    for k in range(3):
        a_ = ang + k * 2 * np.pi / 3; mid = C_ + A * (np.sin(a_) * size)[..., None] + B * (np.sin(2 * a_) * size * .5)[..., None]
        for e in range(hairs):
            u = 2 * np.pi * (e + r.random((len(C_), 1))) / hairs + a_ * .35; f = (.66 + .36 * r.random((len(C_), 1))) * size * .64; X.append(mid + A * (np.cos(u) * f)[..., None] + B * (np.sin(u) * f * .9)[..., None]); N.append(qn)
    X, N = np.concatenate(X), np.concatenate(N); fine = 260; room = many - len(X) - fine; print("braids", len(C_), "hairs at their roots", room); assert room > 2500
    q, n = roots(head, room, r, lambda x: grown(x) + 1e-9); near = cKDTree(q0).query(q, k=2); clear_ = near[0][:, 1] - near[0][:, 0] > .10; q, n, j = q[clear_], n[clear_], near[1][clear_, 0]; j2 = np.minimum((r.random(len(q)) * 4 + 4).astype(int), m - 1); on = C_[j, j2] + (r.normal(size=(len(q), 3)) * thick_ * .35); t = np.linspace(0, 1, m)[None, :, None]; Y = q[:, None] * (1 - t) + on[:, None] * t; e_ = np.linspace(0, 1, m)[None]; Y = standing(D, Y, .13 * step(0, .12, e_) + .05 * r.random((len(Y), 1)) + (thick_ * .7) * e_ ** 3)
    Z, zn = small(head, D, None, BACK, many - len(X) - len(Y), m, r, .6); return np.concatenate([X, Y, Z]), np.concatenate([N, n, zn]), None, dict(width=3.6)


RECIPES = dict(ponytail=tie_up, bun=tie_up, slick_back=slick, quiff=quiffed, fade=faded, buzz=buzzed)
for k_ in ("long_straight", "long_wavy", "shoulder", "curly", "blowout"):
    for v_ in ("", "_side", "_fringe"):
        RECIPES[k_ + v_] = long_cut
RECIPES.update(ponytail_fringe=tie_up, bun_fringe=tie_up, side_part=parted_side, pixie=cropped, braids=braided, braids_fringe=braided)


def main(names, source=HAIR):
    head = bh.Head(); D = head.d.astype("f8")
    for name in names or RECIPES:
        h, a = pack.read(os.path.join(source, name + ".people"))
        if h.get("groomed"):
            continue
        r = np.random.default_rng(5); X, n, own, new = RECIPES[name](name, head, D, h, a, r, *([source] if RECIPES[name] in (long_cut, braided) else [])); c = dict(bs.BASE, **bs.SOURCES[name]) | dict(m=X.shape[1]) | new
        bs.stored(name, c, X, n, head, D, r, "groomed", own, comb.SHORT, groomed=True)


if __name__ == "__main__":
    main(sys.argv[1:])
