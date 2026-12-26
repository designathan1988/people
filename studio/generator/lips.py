"""How far the lips stand apart at rest, column by column, and the move that brings them together."""
import functools

import numba as nb
import numpy as np

import ict

COLUMNS = np.linspace(-1.7, 1.7, 18)  # centimetres of the scan
STEP = .004


@nb.njit(cache=True)
def _front(p, tri, inner, xs, low, step, n):
    z = np.full((len(xs), n), -1e9); who = np.zeros((len(xs), n), np.int8)
    for t in range(len(tri)):
        a, b, c = tri[t]
        x0, y0, x1, y1, x2, y2 = p[a, 0], p[a, 1], p[b, 0], p[b, 1], p[c, 0], p[c, 1]
        d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(d) < 1e-12:
            continue
        lo, hi = max(0, int((min(y0, y1, y2) - low) / step)), min(n - 1, int((max(y0, y1, y2) - low) / step) + 1)
        for i in range(len(xs)):
            x = xs[i]
            if x < min(x0, x1, x2) or x > max(x0, x1, x2):
                continue
            for j in range(lo, hi + 1):
                y = low + j * step
                k1 = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / d
                k2 = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / d
                if k1 < 0 or k2 < 0 or k1 + k2 > 1:
                    continue
                q = p[a, 2] + k1 * (p[b, 2] - p[a, 2]) + k2 * (p[c, 2] - p[a, 2])
                if q > z[i, j]:
                    z[i, j] = q; who[i, j] = inner[t]
    return who


@functools.lru_cache(None)
def _parts():
    d = ict.load()
    q, skin = d["fv"], d["material"] == "M_Face"
    inside = np.isin(d["material"], ["M_Teeth", "M_GumsTongue"]); box = lambda x, top, low: (np.abs(d["p"][q, 0]) < x).all(1) & (d["p"][q, 1] < top).all(1) & (d["p"][q, 1] > low).all(1)
    keep = (skin & box(5.0, 2.5, -9.5)) | (inside & box(3.2, 0, -8))  # the skin goes on past the mouth, so that nothing looks in over its edge from the side or from above
    q, inside = q[keep], inside[keep].astype(np.int8)
    return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(np.int64), np.concatenate([inside, inside])


def opening(p):
    """Centimetres of the scan where teeth, gums or tongue are seen from the front, for each column."""
    low, n = -8.0, 2000
    return _front(p.astype(float), *_parts(), COLUMNS, low, STEP, n).sum(1) * STEP


@functools.lru_cache(None)
def _close():
    d = ict.load()
    return d["expression"][[str(n) for n in d["names"]].index("mouthClose")].astype(float)


MOUTH = np.array([0, -3.35, 10.6]); VIEWS = [(y, t) for y in (-.5, -.25, 0, .25, .5) for t in (-.15, 0, .15)]


def parted(p):
    """The widest gap between the lips from the front, from both sides and from a little above and below."""
    out = 0; q = p - MOUTH
    for y, t in VIEWS:
        a, b = np.array([[np.cos(y), 0, -np.sin(y)], [0, 1, 0], [np.sin(y), 0, np.cos(y)]]), np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]); out = max(out, opening(q @ (b @ a).T + MOUTH).max())
    return out


@functools.lru_cache(None)
def _standing():
    """What the page and the game add to every face that stands: the ghost of a smile."""
    d = ict.load(); at = {str(n): i for i, n in enumerate(d["names"])}; return sum(d["expression"][at[n + s]].astype(float) * w for n, w in (("mouthSmile", .14), ("mouthDimple", .06)) for s in ("_L", "_R"))


def closed(move, spare=.02):
    """The same face with its lips just touching, also in the least smile and seen from the side: the least of the closing move that hides the teeth."""
    p = ict.load()["p"].astype(float) + move; wide = lambda k: max(parted(p + k * _close()), parted(p + _standing() + k * _close()))
    if wide(0) <= STEP:
        return move
    k = np.linspace(0, .6, 25); got = np.array([wide(v) for v in k]); good = np.flatnonzero(got <= max(STEP, got.min())); return move + (k[good[0]] + spare) * _close()


def level(move, face):
    """A trait that would part or press the lips of this face, without doing so."""
    p = ict.load()["p"].astype(float) + face - .06 * _close()  # open enough to see both ways
    wide = lambda q: opening(q)[4:-4].mean()
    slope = (wide(p + .02 * _close()) - wide(p - .02 * _close())) / .04
    return move - _close() * (wide(p + move * .5) - wide(p - move * .5)) / slope
