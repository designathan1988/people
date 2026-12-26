"""From a fallen garment to what the game loads: parts sewn on (collars, lapels, hoods, buttons), panels laid flat, maps baked, points tied to the body."""
import os

import cv2
import meshoptimizer as mo
import numpy as np
from numba import njit
from scipy import sparse
from scipy.spatial import cKDTree

import meshes
import mh
import pack
import tidy
import paths
from cloth import adjacency, compact, edges, evened, loops, normals, unit
from tailor import dummy, step

SIZE = 1024
OUT = os.path.join(paths.PEOPLE, "outfits")


class Part:
    """Cloth added to a piece: its own points, tied to the piece through its closest places."""

    def __init__(self, p, t, zone=0, metal=0.0, sides=None, flat=None):
        self.p, self.t = np.asarray(p, float), np.asarray(t, int)
        self.zone, self.metal = zone, metal
        self.flat = self.p[:, :2] if flat is None else np.asarray(flat, float)  # its cloth laid flat, metres
        # sides that are laid flat apart: the face, and the back with the edge; or two halves of a cord
        self.lab = np.zeros(len(self.t), int) if sides is None else np.asarray(sides, int)


def flat(p, crisp=False):
    """A strip of rows laid flat: length along its middle, breadth down each column; the back lies as the face."""
    r, m = p.shape[:2]
    u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[0], axis=0), axis=1))]
    v = np.concatenate([np.zeros((1, m)), np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=2), 0)])
    f = np.stack([np.broadcast_to(u, (r, m)), -v], -1).reshape(-1, 2)
    if not crisp:
        return np.concatenate([f, f])
    # the rim lies beside its strip: with no breadth on the picture its light would be chance
    e = border(r, m); i, j = e // m, e % m; out = np.stack([(j == m - 1) * 1.0 - (j == 0), (i == 0) * 1.0 - (i == r - 1)], 1) * .0025; f = layers(f, p); f[-len(e):] += out; return f


def border(rows, cols):
    """The points round a strip, in order."""
    i = np.arange(rows * cols).reshape(rows, cols); return np.concatenate([i[0, :-1], i[:-1, -1], i[-1, :0:-1], i[:0:-1, 0]])


def held(p):
    """The points along the rim of a strip: simplifying leaves them, or face and edge would come apart in steps."""
    m = np.zeros(p.shape[0] * p.shape[1], bool); m[border(*p.shape[:2])] = True; return layers(m, p)


def layers(v, p):
    """A value of a strip's face for all points `thick(crisp=True)` makes: face, back, and the rim's own points."""
    b = border(*p.shape[:2]); return np.concatenate([v, v, v[b], v[b]])


def grid_faces(rows, cols, closed=False):
    i = np.arange(rows * cols).reshape(rows, cols)
    a, b = i[:-1], i[1:]
    if closed:
        a1, b1 = np.roll(a, -1, 1), np.roll(b, -1, 1)
    else:
        a, a1, b, b1 = a[:, :-1], a[:, 1:], b[:, :-1], b[:, 1:]
    return np.concatenate([np.stack([a, a1, b], -1).reshape(-1, 3), np.stack([a1, b1, b], -1).reshape(-1, 3)])


def resample(x, n, closed=False):
    if closed:
        x = np.concatenate([x, x[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n + 1)[:-1] if closed else np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, x[:, i]) for i in range(3)], 1)


def neck_line(q, open_=0.0, n=96):
    """The neck border from the front middle round the wearer's left, the back and the right; open_: metres left free at the front."""
    y = q.d.J["neck"][1]
    l = q.loop(lambda c: abs(c[1] - y) + abs(c[0]) * 3 + (0 if c[1] > y - .2 else 9))
    x = q.p[l]
    f = np.argmin(x[:, 1] + 100 * (x[:, 2] < q.d.J["neck"][2]) + np.abs(x[:, 0]) * 4)
    x = np.roll(x, -f, 0)
    if x[len(x) // 4, 0] < 0:
        x = x[::-1]
    if x[0, 0] < 0:
        x = np.roll(x, -1, 0)
    k = x[-1, 0] / min(x[-1, 0] - x[0, 0], -1e-6); c = x[-1:] + (x[:1] - x[-1:]) * np.clip(k, 0, 1)  # both ends meet exactly in the middle
    x = np.concatenate([c, x, c])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
    t = np.linspace(open_, s[-1] - open_, n)
    x = np.stack([np.interp(t, s, x[:, i]) for i in range(3)], 1)
    for _ in range(3):
        x[1:-1] += .5 * (.5 * (x[2:] + x[:-2]) - x[1:-1])
    return x


def outer(q):
    """The outer face of the cloth, without its turned edges: points and quiet normals."""
    turned = getattr(q, "turned", None)
    if turned is None or len(turned) != len(q.p):
        turned = np.zeros(len(q.p), bool)
    t = q.t[~turned[q.t].any(1)]; use = np.unique(t)
    n = normals(q.p, t); A = adjacency(t, len(q.p))
    for _ in range(4):
        n = n + A @ n
    return q.p[use], unit(n[use])


def above(q, x, gap):
    """Pushes points out of the piece's cloth."""
    qp, n = outer(q); tree = cKDTree(qp)
    d, i = tree.query(x, k=6)
    w = 1 / (d + 1e-4); w /= w.sum(1, keepdims=True)
    c, m = (qp[i] * w[..., None]).sum(1), unit((n[i] * w[..., None]).sum(1))
    h = ((x - c) * m).sum(1)
    return x + m * np.maximum(np.asarray(gap) - h, 0)[:, None], m


def smooth_above(q, p, gap, rounds=3):
    """The same for a whole leaf of cloth (rows, columns, 3): it is lifted as a leaf, not point by point, so its edges stay clean."""
    from scipy.ndimage import gaussian_filter, maximum_filter
    r, n = p.shape[:2]; gap = np.broadcast_to(np.asarray(gap, float).reshape(-1, 1) if np.ndim(gap) else gap, (r, n))
    qp, nn = outer(q); tree = cKDTree(qp)
    for _ in range(rounds):
        d, i = tree.query(p.reshape(-1, 3), k=12); w = 1 / (d + 4e-3) ** 2; w /= w.sum(1, keepdims=True); c, m = (qp[i] * w[..., None]).sum(1), (nn[i] * w[..., None]).sum(1); m = unit(m); h = ((p.reshape(-1, 3) - c) * m).sum(1).reshape(r, n); m = m.reshape(r, n, 3)
        m = unit(np.stack([gaussian_filter(m[..., e], (1, 3), mode="nearest") for e in range(3)], -1)); up = np.maximum(gap - h, 0); up = np.maximum(gaussian_filter(maximum_filter(up, (3, 5), mode="nearest"), (1.0, 2.5), mode="nearest"), 0); p = p + m * up[..., None]
    return p


def below(q, x, gap, px=.0015, grow=0):
    """Keeps what is worn beneath behind the piece's front, where the front covers it."""
    t = q.t[q.p[q.t][:, :, 2].min(1) > q.d.J["spine_02"][2] - .01]; c = q.p[t]; low = q.p[:, :2].min(0) - .02; size = np.ceil((q.p[:, :2].max(0) + .02 - low) / px).astype(int)
    z = np.full((size[1], size[0]), -9.0)
    for f in c[np.argsort(c[:, :, 2].mean(1))]:
        cv2.fillConvexPoly(z, np.round((f[:, :2] - low) / px).astype(np.int32), float(f[:, 2].min()))
    far = np.where(z < -5, 9, z); far = cv2.erode(far, np.ones((5 + grow, 5 + grow))); i = np.clip(((x[:, :2] - low) / px).round().astype(int), 0, size - 1); lim = far[i[:, 1], i[:, 0]]
    y = x.copy(); y[:, 2] = np.minimum(x[:, 2], lim - gap); return y


def behind_(q, part, gap, rings=3):
    """Presses a part back behind the front of `q` as cloth goes back: a wider place than touches, without steps."""
    d = part.p[:, 2] - below(q, part.p, gap)[:, 2]; key = np.unique(np.round(part.p / 3e-4).astype(int), axis=0, return_inverse=True)[1].reshape(-1); n = key.max() + 1; at = np.zeros(n); np.maximum.at(at, key, d); T = key[part.t]; E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); E = E[E[:, 0] != E[:, 1]]; E = np.unique(np.sort(E, 1), axis=0); A = sparse.csr_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)); A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(rings):
        a = at[E[:, 0]].copy(); np.maximum.at(at, E[:, 0], at[E[:, 1]]); np.maximum.at(at, E[:, 1], a)
    for _ in range(rings * 3):
        at = .5 * at + .5 * (A @ at)
    y = part.p.copy(); y[:, 2] -= at[key]; return y


def inside(q, x, gap):
    """Pushes points in under the piece's cloth, wherever the cloth covers them."""
    qp, n = outer(q); tree = cKDTree(qp); y = x.copy()
    for _ in range(3):
        d, i = tree.query(y, k=6); w = 1 / (d + 1e-4); w /= w.sum(1, keepdims=True)
        c, m = (qp[i] * w[..., None]).sum(1), unit((n[i] * w[..., None]).sum(1)); v = y - c; h = (v * m).sum(1); beside = np.linalg.norm(v - m * h[:, None], axis=1)
        y -= m * (np.clip(h + gap, 0, .04) * step(.012, .004, beside))[:, None]
    return y


def thick(p, t, rows, cols, by=.0016, crisp=False):
    """Closes a strip with a second face so its edge has a thickness. crisp: the rim has points of its own, so the light does not run from the face round the edge."""
    n = normals(p, t)
    k = len(p)
    back = t[:, ::-1] + k
    a = border(rows, cols); b = np.roll(a, -1)
    if crisp:
        c = np.arange(len(a)) + 2 * k; d = np.roll(c, -1); m = len(a); up = n * by / 2; T = np.concatenate([t, back, np.stack([c, c + m, d], 1), np.stack([d, c + m, d + m], 1)])
        return np.concatenate([p + up, p - up, (p + up * .82)[a], (p - up * .82)[a]]), T
    T = np.concatenate([t, back, np.stack([a, a + k, b], 1), np.stack([b, a + k, b + k], 1)])
    return np.concatenate([p + n * by / 2, p - n * by / 2]), T


def stand_up(q, x, height, room, rows=(.35, .7, 1.0)):
    """The band of a collar: from the neck line up along the neck, everywhere at the same distance from the skin. height, room(k): metres."""
    out = [x]; n = len(x); ring = lambda y: np.concatenate([y[:1], y[1:-1] + .25 * (y[2:] + y[:-2] - 2 * y[1:-1]), y[-1:]]); last = 0
    for k in rows:
        y = out[-1]; m = q.d.off(y)[1]; up = unit(np.array([0, 1.0, 0]) - m * m[:, 1:2]); y = y + up * (height * (k - last))[:, None]; y = q.d.hug(y, room(k)); last = k
        for _ in range(4):
            y = ring(y)
        out.append(y)
    return np.stack(out)


def collar(q, stand=.030, fall_=.037, point=.070, open_=.005, zone=0, lean=.30, roll=.005, dip=.25, wide=0.0, room=.006, behind=1.0):
    """A shirt's collar: stands round the neck a finger from the skin, folds, comes down and ends in two sharp points: its edge runs straight to them."""
    S = q.d.S; del lean
    x = neck_line(q, open_)
    n = len(x); s = np.linspace(0, 1, n); front = np.minimum(s, 1 - s) * 2  # 0 at the ends, 1 at the back
    c = q.d.J["neck"] + np.array([0, .02, .012]) * S
    out = x - c; out[:, 1] = 0; out = unit(out)
    for _ in range(6):
        out[1:-1] += .5 * (.5 * (out[2:] + out[:-2]) - out[1:-1])
    out = unit(out); low = (fall_ + (point - fall_) * np.clip(1 - front / .34, 0, 1)) * (1 - (1 - behind) * step(.58, .86, front))  # behind: how much of the leaf is there at the back, where a jacket hides it
    band = stand_up(q, x, stand * S * (1 - dip * step(.25, 0, front)), lambda k: (room + .003 * k) * S); top = band[-1]
    rows = [band[0] - [0, .003 * S, 0], *band[1:], top + np.array([0, .002, 0]) + out * roll * .6 * S]
    side = np.where(s < .5, 1.0, -1.0)  # the line begins on the left of the wearer
    spread = np.stack([side * step(.35, 0, front) * .55, np.zeros(n), np.zeros(n)], 1)
    way = lambda y: ((y - c) * out).sum(1); high = band[:, :, 1]; far = np.stack([way(y) for y in band])
    for k in (.12, .35, .6, .8, 1.0):
        y = top + (np.array([0, -1.0, 0]) + spread * (k * .5 + wide)) * (low * k * S)[:, None] + np.array([0, 0, .006]) * (k * step(.3, 0, front))[:, None] * S
        # outside of its own band, down to the shirt
        r_ = np.array([np.interp(y[i, 1], high[:, i], far[:, i]) for i in range(n)]) + (roll * .8 + .004 * k) * S; y = y + out * np.maximum(r_ - way(y), 0)[:, None]; rows.append(y)
    p = np.stack(rows); r, m = p.shape[:2]
    p[5:] = smooth_above(q, p[5:], .0035)
    t = grid_faces(r, m)
    T0 = t[:, ::-1]
    P, T = thick(p.reshape(-1, 3), T0, r, m, crisp=True)
    a = Part(P, T, zone, sides=(np.arange(len(T)) >= len(T0)) * 1, flat=flat(p, True)); a.firm = .75; a.hold = held(p); return a


def front_of(q, px=.002):
    """How far forward the cloth's front lies at every place seen from before: an even, pressed surface over its folds, the same on both sides."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter
    turned = getattr(q, "turned", np.zeros(len(q.p), bool)); t = q.t[~turned[q.t].any(1)]; t = t[q.p[t][:, :, 2].min(1) > q.d.J["spine_02"][2] - .01]; c = q.p[t]; wide = np.abs(q.p[:, 0]).max() + .02; low = np.array([-wide, q.p[:, 1].min() - .02]); size = np.ceil((np.array([wide, q.p[:, 1].max() + .02]) - low) / px).astype(int)
    z = np.full((size[1], size[0]), -9.0)
    for f in c[np.argsort(c[:, :, 2].mean(1))]:
        cv2.fillConvexPoly(z, np.round((f[:, :2] - low) / px).astype(np.int32), float(f[:, 2].mean()))
    z = np.maximum(z, z[:, ::-1]); i = distance_transform_edt(z < -5, return_distances=False, return_indices=True); z = z[i[0], i[1]]; z = gaussian_filter(maximum_filter(z, 7), 7.0)
    def at(x):
        u = np.clip((x[..., :2] - low) / px, 0, size - 1.001); a = np.floor(u).astype(int); f = u - a; g = lambda dx, dy: z[a[..., 1] + dy, a[..., 0] + dx]; return (g(0, 0) * (1 - f[..., 0]) + g(1, 0) * f[..., 0]) * (1 - f[..., 1]) + (g(0, 1) * (1 - f[..., 0]) + g(1, 1) * f[..., 0]) * f[..., 1]
    return at


def lapels(q, width=.085, leaf=.042, stand=.028, notch=.68, gorge=.88, nick=.034, tip=.040, zone=0, open_=.004, belly=.005, off=.0060, over=None):
    """A jacket's turned front: each lapel is a flat panel folded along one straight roll line, with a crisp edge and a corner; the collar is a strip of its own that stands behind the neck, falls over
    the shoulders and meets the lapel in the seam of the gorge, where the notch opens. notch, gorge: how far up the roll line the lapel's corner and its seam lie; nick: the open part of that seam;
    tip: the collar's front edge; over: the shirt's collar it lies on, 3 mm apart all round. Everything is drawn on one side and mirrored, and pressed on the chest. Returns the parts; the cloth beneath is pressed behind them."""
    from scipy.ndimage import gaussian_filter1d
    S, J = q.d.S, q.d.J; x = neck_line(q, open_, 400); L = .5 * (x[:200] + x[::-1][:200] * [-1, 1, 1]); face = front_of(q); edge = np.flatnonzero(L[:, 2] > J["neck"][2] + .045 * S)[-1]
    A, R = L[0, :2], L[edge, :2]; long = np.linalg.norm(R - A); e = (R - A) / long; n = np.array([e[1], -e[0]]); A = A + n * (((L[:edge, :2] - A) @ n).min() - .003)
    pt = lambda t, w: A + e * np.multiply(t, long)[..., None] + n * np.asarray(w)[..., None]; laid = lambda y, up: np.concatenate([y, (face(y) + up)[..., None]], -1)
    Q, K = pt(notch, width * S), pt(gorge, 0.0); way = (K - Q) / np.linalg.norm(K - Q); N = Q + way * nick * S; a = np.radians(66); out = -way; C = N + np.array([out[0] * np.cos(a) - out[1] * np.sin(a), out[0] * np.sin(a) + out[1] * np.cos(a)]) * tip * S
    # the lapel: columns up the roll line, rows from the fold to the edge; the last column is the seam at the gorge
    u = np.linspace(0, 1, 17); inner = pt(u * gorge, 0 * u); first = pt(0.0, .010); rim = first + (Q - first) * u[:, None] + n * (belly * S * 4 * u * (1 - u))[:, None]; rows = []
    for v, up in ((-1, -.010), (0, .0), (.035, off + .0012), (.10, off + .0015), (.3, off + .0005), (.55, off), (.8, off), (1, off)):
        rows.append(laid(pt(u * gorge, 0 * u - .010) if v < 0 else inner + (rim - inner) * v, up))
    lapel = np.stack(rows)
    # the collar: its fold runs on from the roll line, round the neck
    b = np.zeros(200); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]; b = step(s[edge] - .02 * S, s[edge] + .085 * S, s); X = np.concatenate([L, (L * [-1, 1, 1])[::-1]]); B = np.r_[b, b[::-1]]
    top = stand_up(q, X, stand * S * B, lambda k: .0175 * S, (.5, 1.0))[-1][:200]
    if over is not None:
        c = J["neck"] + np.array([0, 0, .006]) * S; v = over.p - c; ang, rad = np.arctan2(v[:, 0], v[:, 2]), np.hypot(v[:, 0], v[:, 2]); w = top - c; a_ = np.arctan2(w[:, 0], w[:, 2]); want = np.full(200, np.nan)
        for i in range(200):
            m_ = (np.abs(np.abs(ang) - abs(a_[i])) < .08) & (over.p[:, 1] < top[i, 1] + .003 * S) & (over.p[:, 1] > top[i, 1] - .016 * S)
            want[i] = rad[m_].max() + .0041 if m_.any() else np.nan
        ok = np.isfinite(want); want = np.interp(np.arange(200), np.flatnonzero(ok), want[ok]); want = gaussian_filter1d(np.r_[want, want[::-1]], 9, mode="nearest")[:200] + .0004; r_ = np.hypot(w[:, 0], w[:, 2]); k = b * (want / r_ - 1); top = top + np.stack([w[:, 0] * k, 0 * k, w[:, 2] * k], 1)
    line = laid(pt(np.clip(s / s[edge], 0, 1) * 1.0, 0 * s), .003); k = step(s[edge] - .050 * S, s[edge] + .015 * S, s)[:, None]; fold = line * (1 - k) + top * k
    fold = np.concatenate([fold, (fold * [-1, 1, 1])[::-1]]); fold = gaussian_filter1d(fold, 5, axis=0, mode="nearest")[:200]; go = s >= s[edge] * gorge; fold, b = np.concatenate([laid(K[None], .003), fold[go]]), np.r_[0, b[go]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fold, axis=0), axis=1))]; g = np.linspace(0, 1, 28); g = (g * .55 + .45 * g ** 2) * s[-1]; fold = np.stack([np.interp(g, s, fold[:, i]) for i in range(3)], 1); b = np.interp(g, s, b); g_ = g
    whole = np.concatenate([fold, (fold * [-1, 1, 1])[::-1][1:]]); nrm = above(q, whole, 0)[1]
    for _ in range(12):
        nrm[1:-1] += .5 * (.5 * (nrm[2:] + nrm[:-2]) - nrm[1:-1])
    nrm = unit(nrm)[:28]; tang = unit(np.gradient(whole, axis=0))[:28]; side = unit(np.cross(tang, nrm)); side *= np.sign((side * np.array([1, -.5, 0])).sum(1))[:, None]; side[-1] = unit(side[-1] * [0, 1, 1]); fall_ = unit(side * (1 - .75 * b)[:, None] - np.array([0, 1.0, 0]) * (b * .9)[:, None]); m = .5
    seam = lambda v: laid(K + (N - K) * (v / m) if v <= m else N + (C - N) * ((v - m) / (1 - m)), off); rows = []; hold = np.clip(1 - g_ / (.100 * S), 0, 1)  # straight from its corner on
    for v in (0, .06, .20, .35, m, .75, 1.0):
        y = fold + fall_ * (leaf * S * v) + nrm * (.004 * min(v / .2, 1)); rows.append(y + (seam(v) - y[0]) * hold[:, None])
    rows.insert(0, rows[0] + np.array([0, -.013, 0]) * S * b[:, None] - (side * .008 + nrm * .008) * S * (1 - b)[:, None])  # what stands behind the fold, down to the seam
    p = np.stack(rows); full = np.concatenate([p, (p * [-1, 1, 1])[:, ::-1][:, 1:]], 1); full[2:] = smooth_above(q, full[2:], [.0050, .0070, .0080, .0080, .0075, .0070]); front = step(J["neck"][2] + .030 * S, J["neck"][2] + .065 * S, full[..., 2]) * step(J["neck"][1] + .005 * S, J["neck"][1] - .025 * S, full[..., 1]); up = np.array([-.008, .003, off + .0015, off + .001, off, off, off, off])[:, None]
    full[..., 2] = full[..., 2] * (1 - front) + (face(full) + up) * front; full[:, 0], full[:, -1] = p[:, 0], p[:, 0] * [-1, 1, 1]; parts = []
    for y, turn in ((full, False), (lapel, False), (lapel * [-1, 1, 1], True)):
        r, c = y.shape[:2]; T = grid_faces(r, c); T = T[:, ::-1] if not turn else T; h = normals(y.reshape(-1, 3), T)[(r // 2) * c + 3]
        if h[2] < 0:
            T = T[:, ::-1]
        V, F = thick(y.reshape(-1, 3), T, r, c, .0022, True); a_ = Part(V, F, zone, sides=(np.arange(len(F)) >= len(T)) * 1, flat=flat(y, True)); a_.whole = True; parts.append(a_)  # few faces from the start: simplifying would fold some of them over
    f = np.tile(np.concatenate([b, b[::-1][1:]]), len(p)) * .85; parts[0].firm = layers(f, full)
    class o: pass
    leaf_ = o(); leaf_.d = q.d; leaf_.p = np.concatenate([a_.p for a_ in parts]); n0 = np.cumsum([0] + [len(a_.p) for a_ in parts]); leaf_.t = np.concatenate([a_.t + k_ for a_, k_ in zip(parts, n0)]); q.p = below(leaf_, q.p, .0100); return parts, leaf_


def hood(q, zone=0):
    """Worn down: two thin layers crossing at the throat, a soft fold beside the neck, and behind it the empty hood lying on the upper back."""
    S = q.d.S
    x = neck_line(q, .002, 84)
    n = len(x); u = np.linspace(0, 1, n); f = np.minimum(u, 1 - u) * 2
    c = q.d.J["neck"] + np.array([0, .0, .01]) * S
    out = x - c; out[:, 1] = 0; out = unit(out); up = np.array([0, 1.0, 0])
    back = step(.42, .80, f); side = step(.05, .40, f); ends = .45 + .55 * step(.0, .12, f); round_ = np.clip(1 - ((1 - f) / .52) ** 2, 0, 1) ** .85  # the pouch behind hangs in a round bow
    high = (.012 + .020 * side + .020 * back) * ends * S; hang = (.026 + .026 * side + .118 * round_) * ends * S; wide = (.014 + .016 * side + .034 * back) * ends * S
    band = stand_up(q, x, high, lambda k: (.006 + .006 * k) * S, (.5, 1.0)); top = band[-1]; rows = [band[0], band[1], top]
    rng = np.random.default_rng(5); ph = rng.random(6) * 6.28
    for a in np.linspace(.12, 1, 11):
        turn = min(a / .28, 1) * np.pi / 2; y = top + out * (wide * np.sin(turn) * (1 - .80 * step(.55, 1, a)))[:, None] - up * ((high + hang) * step(.0, 1.0, a) ** .9)[:, None]
        # slack cloth: long soft folds that run from the throat round to the back and sink into the pouch
        fold = sum(np.sin((a * (2.0 + .7 * j) + u * (1.2 - j) + ph[j]) * 6.28) * w for j, w in enumerate((.0042, .0034, .0024))) * (.30 + .95 * back) * ends * step(0, .3, a) * step(1.02, .75, a); rows.append(y + out * (fold * S)[:, None])
    p = np.stack(rows); r = len(rows); cross = step(.10, .0, f) * np.where(u < .5, -1.0, 1.0) * S; p[:, :, 0] += .016 * cross * step(0, 3, np.arange(r))[:, None]; p[:, :, 2] += np.where(u < .5, .0045, 0) * step(.10, .0, f) * step(0, 3, np.arange(r))[:, None]  # one side lies over the other at the throat
    p[4:] = smooth_above(q, p[4:], .0035)
    # the border lies down on the shoulders and the back, and draws what is above it after it
    from scipy.ndimage import gaussian_filter1d
    qp, nn = outer(q); d, i = cKDTree(qp).query(p[-1], k=12); w = 1 / (d + 4e-3) ** 2; w /= w.sum(1, keepdims=True); m = unit((nn[i] * w[..., None]).sum(1)); g = np.maximum(((p[-1] - (qp[i] * w[..., None]).sum(1)) * m).sum(1) - .0045, 0); down = gaussian_filter1d(m * g[:, None], 2.5, axis=0, mode="nearest"); p -= down[None] * (step(.25, 1.0, np.linspace(0, 1, r)) ** .8)[:, None, None]
    p[4:] = smooth_above(q, p[4:], .0035)
    T0 = grid_faces(r, n)[:, ::-1]
    P, T = thick(p.reshape(-1, 3), T0, r, n, .003)
    return Part(P, T, zone, sides=(np.arange(len(T)) >= len(T0)) * 1, flat=flat(p))


def buttons(q, ys, x=0.0, r=.0056, zone=0, metal=0.0, front=1):
    """Small round buttons on the middle line."""
    ps, ts, k = [], [], 0
    m = q.p[:, 2] * front > (q.d.J["spine_02"][2]) * front
    tree = cKDTree(q.p[m][:, :2]); n = normals(q.p, q.t)[m]; qp = q.p[m]
    for y in ys:
        _, i = tree.query([x, y], k=8)
        c, nn = qp[i].mean(0), unit(n[i].mean(0)); c = c + nn * (((qp[i] - c) @ nn).max() + .0008)
        u = unit(np.cross([0, 1.0, 0], nn)); v = np.cross(nn, u)
        a = np.linspace(0, 2 * np.pi, 11)[:-1]; d = np.cos(a)[:, None] * u + np.sin(a)[:, None] * v
        ps.append(np.concatenate([c + d * r, c + d * r * .92 + nn * .0018, c + d * r * .6 + nn * .0014, (c + nn * .0012)[None]]))
        for j in range(2):
            A = np.arange(10) + 10 * j; B = np.roll(np.arange(10), -1) + 10 * j
            ts += [np.stack([A, B, A + 10], 1) + k, np.stack([B, B + 10, A + 10], 1) + k]
        A = np.arange(10) + 20; ts.append(np.stack([A, np.roll(A, -1), np.full(10, 30)], 1) + k); k += 31
    f = np.concatenate([np.stack([np.cos(np.r_[a, a, a, 0]), np.sin(np.r_[a, a, a, 0])], 1) * np.r_[np.full(10, r), np.full(10, r * .85), np.full(10, r * .5), 0][:, None] + [0, i * 3 * r] for i in range(len(ps))])
    return Part(np.concatenate(ps), np.concatenate(ts), zone, metal, flat=f)


def tie(q, zone=2, length=.40, width=.036, start=None, over=None):
    """A necktie laid on the shirt's front: a knot with a round face, turned in under the collar; the blade comes out from under it, dented in the middle, and goes on beneath the jacket."""
    S = q.d.S
    x = neck_line(q, 0, 64)
    top = (x[0] if start is None else start) + np.array([0, .024 * S, .006])
    m = (q.p[:, 2] > q.d.J["spine_02"][2]); tree = cKDTree(q.p[m][:, :2]); qp = q.p[m]; u = np.linspace(-1, 1, 13); knot = .037
    # how far down, half the breadth, how high the middle and the borders stand above the cloth
    prof = [(-.002, .0160, -.0060, -.0070), (.0, .0184, .0030, -.0010), (.002, .0196, .0088, .003), (.006, .0202, .0118, .005), (.014, .0190, .0130, .0055), (.022, .0168, .0128, .0055), (.029, .0145, .0118, .005), (.034, .0132, .0098, .004), (knot, .0126, .0066, .002), (knot + .0006, .0112, .0030, .001), (.041, .0118, .0036, .0016), (.048, .0136, .0046, .0024), (.058, .0160, .0052, .0026)]
    ds = np.arange(.070, length, .014); prof = np.concatenate([prof, np.stack([ds, np.interp(ds, [.058, .12, .22, length], [.0160, .0205, .027, width]), 0 * ds + .0050, 0 * ds + .0026], 1)]); far = []
    for d, w, _, _ in prof:  # what lies highest under it
        y = top[1] - max(d, 0) * S; r = []
        for v in u:
            i = tree.query_ball_point([v * w * S, y], .012); i = i if len(i) > 2 else tree.query([v * w * S, y], k=5)[1]; z = qp[i][:, 2].max()
            if over is not None and d < .034:  # the knot stands before the band of the collar
                i = np.hypot(over[:, 0] - v * w * S, over[:, 1] - y) < .008; z = max(z, over[i, 2].max() - .003) if i.any() else z
            r.append(z)
        far.append(r)
    z = np.array(far); z = np.maximum(z, z[:, ::-1])
    for _ in range(4):  # pulled straight down and across, over what stands out
        z[1:-1] = np.maximum(z[1:-1], .25 * z[:-2] + .5 * z[1:-1] + .25 * z[2:]); z[:, 1:-1] = np.maximum(z[:, 1:-1], .5 * (z[:, 2:] + z[:, :-2]))
    d, w, mid, side = prof.T[..., None]; dent = .0034 * np.exp(-(u / .30) ** 2) * step(knot, knot + .004, d) * step(.150, .050, d); fold = .0012 * np.sin(u * 5 + d * 90) * (d < knot) * step(.0, .01, d)
    p = np.stack([u * w * S, np.broadcast_to(top[1] - d * S, z.shape), z + side + (mid - side) * np.sqrt(np.maximum(1 - u * u, 0)) - dent + fold], 2); r, c = p.shape[:2]; T0 = grid_faces(r, c)[:, ::-1]
    P, T = thick(p.reshape(-1, 3), T0, r, c, .003, True)
    n = normals(P, T)
    if n[: r * c][:, 2].mean() < 0:
        T = T[:, ::-1]
    a = Part(P, T, zone, sides=(np.arange(len(T)) >= len(T0)) * 1, flat=flat(p, True)); a.grid = p; a.hold = held(p); return a


def flap(q, x, y, wide, deep, slant=.0, zone=0, lift=.0034):
    """A pocket's flap on both fronts: a leaf of its own, sewn on along its upper edge, its lower corners a little round. x, y: the middle of that edge."""
    out = []; m = q.p[:, 2] > q.d.J["spine_02"][2] - .03; tree = cKDTree(q.p[m][:, :2]); qp = q.p[m]
    for s in (1, -1):
        v = np.array([0, .08, .35, .7, .92, 1.0]); u = np.linspace(-1, 1, 11); round_ = 1 - .10 * np.clip((np.abs(u) - .8) / .2, 0, 1) ** 2; X = s * (x + u * wide / 2) * np.ones((6, 1)); Y = y + slant * u * wide / 2 - v[:, None] * deep * round_; i = tree.query(np.stack([X, Y], 2).reshape(-1, 2), k=5)[1]; p = np.stack([X, Y, qp[i][..., 2].mean(1).reshape(X.shape)], 2)
        p = smooth_above(q, p, np.array([.0006, .0024, lift, lift, lift, lift - .0006]), 4); T0 = grid_faces(6, 11); T0 = T0 if normals(p.reshape(-1, 3), T0)[:, 2].mean() > 0 else T0[:, ::-1]; P, T = thick(p.reshape(-1, 3), T0, 6, 11, .0020, True); a = Part(P, T, zone, sides=(np.arange(len(T)) >= len(T0)) * 1, flat=flat(p, True)); a.hold = held(p); a.whole = True; out.append(a)
    return out


def zipper(q, low, zone=1):
    """A jacket's zip: a tape, the teeth on it, the puller at the top."""
    y = neck_line(q, 0, 64)[0][1]; return [placket(q, low, zone, .0085, .0012), placket(q, low, 0, .0024, .0030, 1.0), placket(q, y - .034, 0, .0034, .0056, 1.0, y - .010)]


def placket(q, low, zone=1, half=.015, lift=.0018, metal=0.0, high=None):
    """The buttoned strip down a shirt's front, from the neck to `low`: one more layer of cloth with an edge that shows."""
    high = neck_line(q, 0, 64)[0][1] - .002 if high is None else high; m = q.p[:, 2] > q.d.J["spine_02"][2]; tree = cKDTree(q.p[m][:, :2]); qp = q.p[m]; ys = np.arange(high, low, -.010); u = np.linspace(-1, 1, 5); z = np.array([[qp[tree.query([v * half, y], k=4)[1]][:, 2].max() for v in u] for y in ys])
    for _ in range(2):
        z[1:-1] = np.maximum(z[1:-1], .25 * z[:-2] + .5 * z[1:-1] + .25 * z[2:])
    p = np.stack([np.broadcast_to(u * half, z.shape), np.broadcast_to(ys[:, None], z.shape), z + lift], 2); r, c = z.shape; T0 = grid_faces(r, c)[:, ::-1]; T0 = T0 if normals(p.reshape(-1, 3), T0)[:, 2].mean() > 0 else T0[:, ::-1]; P, T = thick(p.reshape(-1, 3), T0, r, c, .0016, True); a = Part(P, T, zone, metal, sides=(np.arange(len(T)) >= len(T0)) * 1, flat=flat(p, True)); a.hold = held(p); return a


def cuffs(q, show=.012, zone=1, deep=.016):
    """The shirt's cuffs, which show a finger's breadth below the sleeves of a jacket."""
    out = []; S = q.d.S
    for s in "lr":
        E, H = q.d.J["forearm_" + s], q.d.J["hand_" + s]; way = unit(H - E); ls = [l for l in loops(q.t) if len(l) > 8 and np.abs(q.p[l].mean(0) - H).max() < .12]
        if not ls:
            continue
        x = q.p[max(ls, key=lambda l: ((q.p[l] - H) @ way).mean())]; c = x.mean(0); at = ((x - c) @ way).max(); side = unit(np.cross(way, [0, 0, 1.0])); up = np.cross(side, way); v = x - c; g = np.arctan2(v @ up, v @ side); r = np.linalg.norm(v - (v @ way)[:, None] * way, axis=1); a = np.linspace(-np.pi, np.pi, 25)[:-1]; o = np.argsort(g); r = np.interp(a, np.r_[g[o] - 2 * np.pi, g[o], g[o] + 2 * np.pi], np.tile(r[o], 3))
        for _ in range(6):
            r = .25 * np.roll(r, 1) + .5 * r + .25 * np.roll(r, -1)
        r = np.minimum(r, r.mean() * 1.08) - .0035; ring = (np.cos(a)[:, None] * side + np.sin(a)[:, None] * up) * r[:, None]; rows = np.array([-deep, -.6 * deep, -.2 * deep, .3 * show, .75 * show, show]) * S; p = np.stack([c + way * (at + k) + ring * (.94 if k < 0 else 1) for k in rows]); h, away = q.d.off(p.reshape(-1, 3)); p += (away * np.maximum(.004 - h, 0)[:, None]).reshape(p.shape); p = np.concatenate([p, p[:, :1]], 1); n, m = p.shape[:2]; T0 = grid_faces(n, m); T0 = T0 if ((p.reshape(-1, 3) - c) * normals(p.reshape(-1, 3), T0)).sum(1).mean() > 0 else T0[:, ::-1]
        P, T = thick(p.reshape(-1, 3), T0, n, m, .0022, True); b = Part(P, T, zone, sides=(np.arange(len(T)) >= len(T0)) * 1, flat=flat(p, True)); b.hold = held(p); out.append(b)
    return out


def cord(q, x, length=.13, zone=1, over=None):
    """Hangs from its eyelet in the hood (over: the hood's points), or from the neck."""
    line = neck_line(q, 0, 64); a = line[2 if x > 0 else -3] * [1, 1, 1]
    m = (q.p[:, 2] > q.d.J["spine_02"][2]); qp = q.p[m] if over is None else np.concatenate([q.p[m], over[over[:, 2] > q.d.J["neck"][2] + .02]]); tree = cKDTree(qp[:, :2])
    pts = []
    for k in np.linspace(0, 1, 9):
        X, Y = x + .006 * np.sin(k * 5), a[1] - .01 - k * length
        _, i = tree.query([X, Y], k=4 if over is None else 8); pts.append([X, Y, qp[i][:, 2].mean() + .005 if over is None else qp[i][:, 2].max() + .003])
    pts = np.array(pts); rows = []
    for i, c in enumerate(pts):
        r = .0024 if i < 8 else .0032
        g = np.linspace(0, 2 * np.pi, 7)[:-1]; rows.append(c + np.stack([np.cos(g) * r, 0 * g, np.sin(g) * r], 1))
    T = grid_faces(9, 6, True)[:, ::-1]
    return Part(np.concatenate(rows), T, zone, sides=(np.arange(len(T)) % 6) // 3, flat=np.stack([np.tile(np.array([0, 1, 2, 3, 2, 1]) * .003, 9), -np.repeat(np.linspace(0, length, 9), 6)], 1))


def hems(q, turn=.010, inside=.0025):
    """The cloth turns inwards at each border."""
    n = normals(q.p, q.t)
    A = adjacency(q.t, len(q.p))
    q.hem_of = np.full(len(q.t), -1); q.hem_at = np.full((len(q.p), 2), np.nan); q.hem_long = []
    for l in loops(q.t):
        if len(l) < 12:
            continue
        l = np.array(l)
        x = q.p[l]; run = np.linalg.norm(np.roll(x, -1, 0) - x, axis=1); q.hem_at[l] = np.stack([np.r_[0, np.cumsum(run)[:-1]], np.zeros(len(l))], 1)
        q.hem_at = np.concatenate([q.hem_at, q.hem_at[l] - [0, inside], q.hem_at[l] - [0, inside + turn]])
        half = (np.arange(len(l)) >= len(l) // 2) * 1
        q.hem_of = np.concatenate([q.hem_of, np.tile(100 + 2 * len(q.hem_long) + half, 4)]); q.hem_long.append(run.sum())
        x = q.p[l]; tang = np.roll(x, -1, 0) - np.roll(x, 1, 0)
        inn = unit(np.cross(n[l], tang)); c = (A @ q.p)[l] - x
        inn *= np.sign((inn * c).sum(1))[:, None]; q.turned_from = np.concatenate([getattr(q, "turned_from", np.zeros(0, int)), l, l])
        # at a sharp corner there is no room for the whole turn
        a_, b_ = unit(x - np.roll(x, 3, 0)), unit(np.roll(x, -3, 0) - x); bend = np.degrees(np.arccos(np.clip((a_ * b_).sum(1), -1, 1))); wide = np.clip(1 - (bend - 15) / 30, .22, 1)[:, None]
        for _ in range(4):
            wide = np.minimum(wide, .25 * (np.roll(wide, 1, 0) + np.roll(wide, -1, 0)) + .5 * wide); inn = unit(inn + .5 * (np.roll(inn, 1, 0) + np.roll(inn, -1, 0)))
        turn_ = turn * wide
        k = len(q.p); m = len(l)
        q.p = np.concatenate([q.p, x - n[l] * inside, x - n[l] * inside + inn * turn_])
        a, a1, b, b1, d, d1 = l, np.roll(l, -1), k + np.arange(m), k + np.roll(np.arange(m), -1), k + m + np.arange(m), k + m + np.roll(np.arange(m), -1)
        q.t = np.concatenate([q.t, np.stack([a1, a, b], 1), np.stack([a1, b, b1], 1), np.stack([b1, b, d], 1), np.stack([b1, d, d1], 1)])
        for s in ("w", "shell"):
            v = getattr(q, s); setattr(q, s, np.concatenate([v, v[l], v[l]]))
        q.arm = np.concatenate([q.arm, q.arm[l], q.arm[l]]); q.extra = np.concatenate([q.extra, q.extra[l], q.extra[l]])
        q.turned = np.concatenate([getattr(q, "turned", np.zeros(k, bool))[:k], np.ones(2 * m, bool)])
        n = np.concatenate([n, n[l], n[l]])
        A = adjacency(q.t, len(q.p))


# ------------------------------------------------------------------------------------------------ the finished garment

def split(t, panel, flat=None):
    """Points are doubled where panels meet, or where a panel meets itself (flat: places on it, faces x 3 x 2). Returns the point of each new one, its panel, and the faces."""
    key = np.stack([t.reshape(-1), np.repeat(panel, 3)], 1)
    if flat is not None:
        key = np.concatenate([key, np.round(flat.reshape(-1, 2) * 2e4).astype(int)], 1)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    return u[:, 0], u[:, 1], inv.reshape(-1, 3)


def simplify(p, t, target, lock=None):
    """Fewer faces on the same points; borders between panels stay together. lock: points that must stay, as along a hem; then folds count too, not only places."""
    out = np.zeros(t.size, "u4")
    if lock is not None:
        import build_levels
        few_ = build_levels.simplify(p.astype("f4").copy(order="C"), normals(p, t).astype("f4").copy(order="C"), np.full(3, .010, "f4"), t.astype("u4"), target, .05, hold=lock.astype("u1").copy(order="C")); out[:few_.size] = few_.reshape(-1); n = few_.size
    else:
        n = mo.simplify(out, t.reshape(-1).astype("u4"), p.astype("f4"), target_index_count=target * 3, target_error=.05)
    n = n[0] if isinstance(n, tuple) else n
    f = out[:n].reshape(-1, 3).astype(int)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    use = np.unique(f); back = np.full(len(p), -1); back[use] = np.arange(len(use))
    return use, back[f]


def even(t, panel, least=400):
    """Panels with quiet borders and no crumbs."""
    e = {}
    for i, (a, b, c) in enumerate(t.tolist()):
        for x in ((a, b), (b, c), (c, a)):
            e.setdefault((min(x), max(x)), []).append(i)
    pairs = np.array([v for v in e.values() if len(v) == 2])
    n = len(t); k = int(panel.max()) + 1
    G = sparse.coo_matrix((np.ones(len(pairs) * 2), (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])), (n, n)).tocsr()
    v = np.eye(k)[panel]
    for _ in range(14):
        v = .4 * v + .2 * (G @ v)
    panel = v.argmax(1)
    for _ in range(6):
        same = panel[pairs[:, 0]] == panel[pairs[:, 1]]; q = pairs[same]
        m, lab = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(len(q)), (q[:, 0], q[:, 1])), (n, n)), directed=False)
        size = np.bincount(lab); small = size[lab] < least
        if not small.any() or small.all():
            break
        v = G @ (np.eye(k)[panel] * ~small[:, None]); go = small & (v.sum(1) > 0); panel = np.where(go, v.argmax(1), panel)
    return panel


def lay_flat(p, t, straight, given):
    """Unwraps the panels in Blender; all at the same scale. Returns uv per corner and metres across the picture."""
    known = np.isfinite(given[:, 0])[t].all(1); all_t, all_p, all_s = t, p, straight
    uv, fl, boxes, k = np.zeros((0, 3, 2)), np.zeros(0, int), [], 0
    if not known.all():
        import bpy
        t, p, straight = compact(t[~known], p, straight)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        me = bpy.data.meshes.new("m"); me.from_pydata(p.tolist(), [], t.tolist()); me.uv_layers.new(name="u")
        ob = bpy.data.objects.new("m", me); bpy.context.collection.objects.link(ob)
        bpy.context.view_layer.objects.active = ob; ob.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.unwrap(method="MINIMUM_STRETCH", fill_holes=True, iterations=30, margin=.004)
        bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale()
        bpy.ops.object.mode_set(mode="OBJECT")
        uv = np.zeros(len(t) * 6, "f4"); me.uv_layers[0].data.foreach_get("uv", uv); uv = uv.reshape(-1, 3, 2).astype(float)
        # panels stand upright, so stripes and weave run with the thread
        a = np.concatenate([t[:, 0], t[:, 1]]); b = np.concatenate([t[:, 1], t[:, 2]])
        k, lab = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(len(a)), (a, b)), (len(p), len(p))), directed=False)
        fl = lab[t[:, 0]]
        boxes = []
        area3 = np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1)
        d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; area2 = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        for i in range(k):
            m = fl == i
            x = uv[m].reshape(-1, 2) * np.sqrt(area3[m].sum() / max(area2[m].sum(), 1e-12)); y = straight[t[m]].reshape(-1)
            # direction in the plane along which the garment's own height grows
            X = x - x.mean(0); g = np.linalg.lstsq(X, y - y.mean(), rcond=None)[0]
            c, s = (g / (np.linalg.norm(g) + 1e-12))[::-1]
            R = np.array([[c, s], [-s, c]])
            x = x @ R if (X @ R @ (R.T @ g)).std() > 0 else x
            if ((x - x.mean(0))[:, 1] * (y - y.mean())).sum() < 0:
                x = -x
            x -= x.min(0); uv[m] = x.reshape(-1, 3, 2); boxes.append((i, *x.max(0)))
    # what came laid flat already
    kt = all_t[known]
    if len(kt):
        a = np.concatenate([kt[:, 0], kt[:, 1]]); b = np.concatenate([kt[:, 1], kt[:, 2]])
        _, lab = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(len(a)), (a, b)), (len(all_p), len(all_p))), directed=False)
        names, kl = np.unique(lab[kt[:, 0]], return_inverse=True); ku = given[kt]
        for i in range(len(names)):
            m = kl == i; x = ku[m].reshape(-1, 2); x = x - x.min(0); ku[m] = x.reshape(-1, 3, 2); boxes.append((k + i, *np.maximum(x.max(0), .002)))
        uv = np.concatenate([uv, ku]); fl = np.concatenate([fl, kl + k])
    del all_s
    if os.environ.get("BOXES"):
        print([(int((fl == b[0]).sum()), round(b[1], 2), round(b[2], 2)) for b in boxes])
    size = pack_boxes(uv, fl, boxes)
    out = np.zeros((len(all_t), 3, 2)); n0 = int((~known).sum()); out[~known] = uv[:n0]; out[known] = uv[n0:]
    return out / size, size


def pack_boxes(uv, fl, boxes, gap=.006):
    """Shelves of panels, tallest first, in the smallest square that holds them (without turning any)."""
    boxes.sort(key=lambda b: -b[2])
    for size in np.geomspace(.25, 6, 160):
        x = y = gap; shelf = 0; at = {}; ok = True
        holes = []
        for i, w, h in boxes:
            put = None
            for j, (hx, hy, hw, hh) in enumerate(holes):
                if w + gap <= hw and h + gap <= hh:
                    put = (hx, hy); holes[j] = (hx + w + gap, hy, hw - w - gap, h + gap); holes.append((hx, hy + h + gap, hw, hh - h - gap)); break
            if put is None:
                if x + w + gap > size:
                    x = gap; y += shelf + gap; shelf = 0
                if x + w + gap > size or y + h + gap > size:
                    ok = False; break
                put = (x, y)
                if shelf == 0:
                    shelf = h
                elif shelf - h > .02:
                    holes.append((x, y + h + gap, w + gap, shelf - h))
                x += w + gap
            at[i] = put
        if ok:
            for i in at:
                uv[fl == i] += np.array(at[i])
            return size
    raise ValueError("panels do not fit")


@njit(cache=True)
def paint(uv, size):
    """Which face and which parts lie under each texel (a texel wider than the faces)."""
    face = np.full((size, size), -1, np.int32); part = np.zeros((size, size, 3)); best = np.full((size, size), -1e9)
    for f in range(len(uv)):
        x = uv[f, :, 0] * size - .5; y = (1 - uv[f, :, 1]) * size - .5
        d = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
        if abs(d) < 1e-12:
            continue
        for j in range(max(0, int(y.min()) - 3), min(size - 1, int(y.max()) + 4) + 1):
            for i in range(max(0, int(x.min()) - 3), min(size - 1, int(x.max()) + 4) + 1):
                b = ((i - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (j - y[0])) / d
                c = ((x[1] - x[0]) * (j - y[0]) - (i - x[0]) * (y[1] - y[0])) / d
                a = 1 - b - c
                e = min(a, b, c)
                if e > -1e-4:
                    e = 1.0
                else:  # outside: only within three texels
                    px = max(-a * abs(d) / (((x[2] - x[1]) ** 2 + (y[2] - y[1]) ** 2) ** .5 + 1e-9), -b * abs(d) / (((x[2] - x[0]) ** 2 + (y[2] - y[0]) ** 2) ** .5 + 1e-9), -c * abs(d) / (((x[1] - x[0]) ** 2 + (y[1] - y[0]) ** 2) ** .5 + 1e-9))
                    if px > 3:
                        continue
                    e = -px
                if e > best[j, i]:
                    best[j, i] = e; face[j, i] = f; part[j, i, 0] = a; part[j, i, 1] = b; part[j, i, 2] = c
    return face, part


def upright_(q, labels):
    return q.p[:, 1] if labels is None else labels


def hips(q, W, names, top=False, apart=1.0):
    """Loose cloth goes with both thighs, more with the nearer, and below the knee with the shins, so a long skirt falls over the knees of who sits. Tops and skirts share this, so they move as one."""
    d = q.d; J, S = d.J, d.S; p = q.p
    low = step(J["thigh_l"][1] + .075 * S, J["thigh_l"][1] - .060 * S, p[:, 1]); wide = .135 if p[:, 1].min() > J["thigh_l"][1] - .25 * S or not top else .070; s = .5 + (step(-wide * S, wide * S, p[:, 0]) - .5) * apart  # the fronts of a long coat go each with its own leg
    k = step(J["calf_l"][1] + .050 * S, J["calf_l"][1] - .070 * S, p[:, 1]) if top else .85 * step(J["calf_l"][1] + .10 * S, J["calf_l"][1] - .14 * S, p[:, 1]); out = W.copy() * (1 - low)[:, None]
    if not top and p[:, 1].min() > J["calf_l"][1] - .12 * S and np.ptp(p[p[:, 1] < p[:, 1].min() + .05 * S][:, 2]) > .30 * S:
        k = k * 0  # a wide skirt that ends at the knee lies on the thighs, the shins do not pull at it
    if top:  # the hem of a short top stays with the seat behind: who sits down does not take it under the thighs; in front it lies on the lap
        keep = (.42 + .38 * step(J["thigh_l"][2] + .035 * S, J["thigh_l"][2] - .045 * S, p[:, 2])) * step(J["thigh_l"][1] - .19 * S, J["thigh_l"][1] - .13 * S, p[:, 1].min()); out[:, names.index("pelvis")] += low * keep; low = low * (1 - keep)
    if not top:  # what hangs well before the thighs would float over them when they rise: a part of it stays with the hips and sinks onto the lap
        long_ = np.maximum(J["thigh_l"][1] - p[:, 1], .05); on = np.interp(np.clip(long_ / (J["thigh_l"][1] - J["calf_l"][1]), 0, 1), [0, 1], [.092, .062]) * S; ax_ = np.interp(np.clip(long_ / (J["thigh_l"][1] - J["calf_l"][1]), 0, 1), [0, 1], [J["thigh_l"][2], J["calf_l"][2]]); lap = np.clip((p[:, 2] - ax_ - on - .012) / long_, 0, .45) * long_ / (long_ + np.clip(p[:, 2] - ax_, 0, 1)) * .74 * step(.05 * S, .16 * S, long_) * (1 - .3 * k) * (step(J["calf_l"][1] + .06 * S, J["calf_l"][1] + .26 * S, p[:, 1]) if p[:, 1].min() < J["calf_l"][1] - .10 * S else 1.0); out[:, names.index("pelvis")] += low * lap; low = low * (1 - lap)
    for side, w in (("l", low * s), ("r", low * (1 - s))):
        out[:, names.index("thigh_" + side)] += w * (1 - k); out[:, names.index("calf_" + side)] += w * k
    return out


def even_edges(zone, r=2.4):
    """Where two colours of cloth meet: a clean cut line instead of the teeth of single picture points."""
    part = np.stack([cv2.GaussianBlur((zone == k).astype("f4"), (0, 0), r) for k in range(3)])
    flat = part.argmax(0).astype("f4")
    soft = np.clip((part[1] / np.maximum(part[0] + part[1], 1e-6) - .5) * 2.2 + .5, 0, 1)
    return np.where(cv2.dilate((flat == 2).astype("u1"), np.ones((5, 5))) > 0, flat, soft)


class Garment:
    def __init__(self, name, q, slot, panels, lines=(), parts=(), zone=None, target=5200, target_parts=2600, look=None, labels=None, refit=None, fits=("f", "m", "g", "b"), warm=0, calf=True, cover=.075, soft=6, creases=None):
        self.creases = creases; self.name, self.q, self.slot, self.look = name, q, slot, look or {}
        d = q.d
        turned = getattr(q, "turned", np.zeros(len(q.p), bool))
        nq = len(q.p)
        # tie the piece to the body
        if hasattr(q, "W") and hasattr(q, "flat"):  # sewn from flat pieces: tied already, before the arms came down
            k = len(q.W); more = np.r_[np.arange(k), q.turned_from] if nq > k else np.arange(k); self.M, self.W = q.M[more], q.W[more]
        else:
            self.tie(q, soft, calf)
        P, T, Z, MT, H = [q.p], [q.t], [np.zeros(nq) if getattr(q, "zone", None) is None else q.zone], [np.zeros(nq)], [q.p[:, 1] if labels is None else labels]
        self.zone_f = zone
        tree = cKDTree(q.p)
        rows = [self.M]; base = nq; wrows = [self.W]
        self.part_from = nq; self.kind = np.repeat(np.arange(len(parts) + 1), [nq, *(len(a.p) for a in parts)])
        for a in parts:
            _, i = tree.query(a.p, k=5); dd = np.linalg.norm(a.p[:, None] - q.p[i], axis=2); w = 1 / (dd ** 2 + 1e-5); w /= w.sum(1, keepdims=True)
            m = sparse.csr_matrix((w.reshape(-1), (np.repeat(np.arange(len(a.p)), 5), i.reshape(-1))), (len(a.p), nq))
            rows.append(m @ self.M); wa = m @ self.W; firm = getattr(a, "firm", None)
            if firm is not None:  # what stands round the neck does not widen when the shoulders sink: it goes with the breastbone and the neck
                J, S = d.J, d.S; own = np.zeros_like(wa); nk = .7 * step(J["neck"][1] - .02 * S, J["neck"][1] + .05 * S, a.p[:, 1]); own[:, d.names.index("neck")] = nk; own[:, d.names.index("spine_03")] = 1 - nk; f_ = np.broadcast_to(firm(a.p) if callable(firm) else firm, len(a.p))[:, None]; wa = wa * (1 - f_) + own * f_
            wrows.append(wa)
            if getattr(a, "covers", False):
                self.under = getattr(self, "under", []) + [a.p]
            P.append(a.p); T.append(a.t + base); Z.append(np.full(len(a.p), float(a.zone))); MT.append(np.full(len(a.p), a.metal)); H.append(a.p[:, 1]); base += len(a.p)
            a.m = m
        self.M_all, self.W_all = sparse.vstack(rows).tocsr(), np.concatenate(wrows)
        self.P, self.T, self.Z, self.MT, self.H = np.concatenate(P), np.concatenate(T), np.concatenate(Z), np.concatenate(MT), np.concatenate(H)
        # the panels are laid flat as they were cut, before the cloth fell
        body = q.hem_of < 0 if hasattr(q, "hem_of") else np.ones(len(q.t), bool)
        fp = np.full(len(q.t), 0); cut_, lab = hasattr(q, "flat"), None
        if cut_:
            fp[body] = q.piece
        else:
            lab = panels(q); fp[body] = even(q.t[body], np.median(lab[q.t[body]], axis=1).astype(int))
        if not body.all():
            fp[~body] = q.hem_of[~body]
        self.face_panel = fp
        flat3 = None
        if cut_:
            flat3 = np.zeros((len(q.t), 3, 2)); flat3[body] = q.flat
        src, pan, f1 = split(q.t, fp, flat3)
        fl = np.full((len(src), 2), np.nan)
        if cut_:
            fl[f1[body].reshape(-1)] = q.flat.reshape(-1, 2)
        if not body.all():
            h = pan >= 100; fl[h] = q.hem_at[src[h]]; long = np.array(q.hem_long + [0.0])[(np.maximum(pan, 100) - 100) // 2]
            wrap = h & (pan % 2 == 1) & (fl[:, 0] < long * .25); fl[wrap, 0] += long[wrap]
        holds = [None]; srcs, faces, flats, goal, kind, k, base = [src], [f1], [fl], [target], [np.zeros(len(f1), int)], len(src), nq
        n_all = sum(len(a.t) for a in parts)
        for j, a in enumerate(parts):
            s2, _, f2 = split(a.t, a.lab)
            h_ = getattr(a, "hold", None); holds.append(None if h_ is None else h_[s2]); srcs.append(s2 + base); faces.append(f2 + k); flats.append(a.flat[s2]); kind.append(np.full(len(f2), j + 1)); k += len(s2); base += len(a.p)
            goal.append(len(a.t) if getattr(a, "whole", False) else max(int(target_parts * len(a.t) / n_all), min(len(a.t), 60 if len(a.t) > 400 else len(a.t))))
        src, flats = np.concatenate(srcs), np.concatenate(flats)
        whole = np.concatenate([q.shell, self.P[nq:]])
        cuv, self.metres = lay_flat(whole[src], np.concatenate(faces), np.concatenate([upright_(q, labels), self.P[nq:, 1]])[src], flats)
        puv = np.zeros((len(src), 2)); puv[np.concatenate(faces).reshape(-1)] = cuv.reshape(-1, 2)
        use, out = [], []; k = 0
        for f, g, hold in zip(faces, goal, holds):
            if len(f) > g:
                lo = f.min(); i, f2 = simplify(self.P[src[lo:f.max() + 1]], f - lo, g, hold if hold is not None else np.isin(src[lo:f.max() + 1], np.unique(q.turned_from)) if cut_ and not use else None); i = i + lo
            else:
                i = np.unique(f); f2 = np.searchsorted(i, f)
            use.append(i); out.append(f2 + k); k += len(i)
        use = np.concatenate(use); self.on_flat, self.on_piece = flats[use], np.r_[pan, np.full(len(src) - len(pan), -1)][use]; self.point, self.uv, self.index = src[use], puv[use], np.concatenate(out)
        self.fine = (src[:len(pan)], np.concatenate([fl, pan[:, None]], 1)) if cut_ else None; self.fold(q, lab, lines)
        self.other_bodies(q, parts, refit, fits)
        self.cover_(q, cover)

    def tie(self, q, soft, calf):
        d = q.d
        s = meshes.Surface(d.body, d.tri0, 4)
        n = normals(q.p, q.t)
        near = ~q.extra
        # only trunk cloth may tie to the trunk and arm cloth to the arm, so an arm hanging near the hip takes nothing with it
        arm_tri = d.arm0[d.tri0].mean(1)
        t, w = np.zeros(len(q.p), int), np.zeros((len(q.p), 3))
        for m, k in ((q.arm > .5, arm_tri > .3), (q.arm <= .5, arm_tri < .7)):
            if not m.any():
                continue
            sub = meshes.Surface(d.body, d.tri0[k], 4); a, b = sub.closest(q.p[m], n[m], bend=.35); t[m] = np.flatnonzero(k)[a]; w[m] = b
        del s, near
        M = sparse.csr_matrix((w.reshape(-1), (np.repeat(np.arange(len(q.p)), 3), d.tri0[t].reshape(-1))), (len(q.p), len(d.body)))
        A = adjacency(q.t, len(q.p)); names = d.names; sharp = M
        for i_ in range(soft):
            M = .5 * M + .5 * (A @ M); sharp = M if i_ < 2 else sharp
        W = M @ mh.weights()[:len(d.body)]; Ws = sharp @ mh.weights()[:len(d.body)]
        if not calf:
            for s_ in "lr":
                c, h = names.index("calf_" + s_), names.index("thigh_" + s_)
                W[:, h] += W[:, c]; W[:, c] = 0
                for x in ("foot_", "toe_"):
                    W[:, h] += W[:, names.index(x + s_)]; W[:, names.index(x + s_)] = 0
        for _ in range(4):
            W = .5 * W + .5 * (A @ W)
        # loose cloth does not bend where the skin does: round the armhole its shares go over into each other as widely as it stands off
        loose = cKDTree(d.body[np.unique(d.tri0)]).query(q.p)[0]; k = step(.012, .042, loose) * step(1.0, .55, d.places(q.shell, q.arm)["arm"] * (q.arm > .5))
        if self.slot in ("top", "full") and k.max() > 0:
            for wave in (.16, .10):
                S_ = np.maximum(evened(q.shell, q.t, W, wave * d.S), 0); S_ /= S_.sum(1, keepdims=True); k_ = np.clip(evened(q.shell, q.t, k[:, None], .06 * d.S)[:, 0], 0, 1)[:, None]; W = W * (1 - k_) + S_ * k_
        if self.slot in ("top", "full"):  # a border that lies on the skin goes exactly with it: round the neck and bare armholes
            ls = [l for l in loops(q.t) if q.p[l][:, 1].mean() > d.J["spine_03"][1] and q.arm[l].mean() < .6]
            if ls:
                far_ = .13 if soft <= 2 else .075; near_ = step(far_, far_ * .4, cKDTree(q.p[np.concatenate(ls)]).query(q.p)[0]) * step(.026, .010, np.abs(d.off(q.p)[0])); near_ = np.maximum(near_, A @ near_)[:, None]; W = W * (1 - near_) + Ws * near_
        if self.slot in ("top", "full") and soft <= 2:  # cloth without sleeves does not go with the arm: under it the trunk leads, on the shoulder the collar bone
            for side in "lr":
                up_ = names.index("upperarm_" + side); share_ = W[:, up_].copy(); high_ = step(d.J["upperarm_l"][1] - .01 * d.S, d.J["upperarm_l"][1] + .02 * d.S, q.p[:, 1]); W[:, up_] = 0; W[:, names.index("clavicle_" + side)] += share_ * high_; W[:, names.index("spine_03")] += share_ * (1 - high_)
        if self.slot == "top":  # the hem hangs from both thighs at once, as skirts do
            W = np.where((q.arm < .5)[:, None], hips(q, W, names, True), W)
        if hasattr(q, "weights"):
            W = q.weights(q, W, names); S_ = np.maximum(evened(q.shell, q.t, W, .22 * d.S), 0); S_ /= S_.sum(1, keepdims=True); below = step(d.J["pelvis"][1] + .09 * d.S, d.J["pelvis"][1] - .04 * d.S, q.p[:, 1])[:, None]; W = W * (1 - below) + S_ * below  # not pleat by pleat
            # four bones a point: where the shins begin to count the hips stop, or the cloth would tear where the fifth is dropped
            i_ = names.index; pel, sh = i_("pelvis"), [i_("calf_l"), i_("calf_r")]; c_ = W[:, sh].sum(1); under = q.p[:, 1] < d.J["thigh_l"][1] - .10 * d.S; keep_ = np.where(under, step(.10, .03, c_), 1.0); W[:, pel] *= keep_; W[:, sh] *= np.where(under, step(.0, .09, c_), 1.0)[:, None]; W /= W.sum(1, keepdims=True)
        self.M, self.W, self.main = M, W, t

    def fold(self, q, lab, lines):
        """The panels on the picture and what is written there: folds, seams, zones."""
        P, F, uv = self.P[self.point], self.index, self.uv[self.index]
        face, part = paint(uv, SIZE)
        on = face >= 0
        tri = self.point[F][face[on]]; w = part[on]
        pos = (self.P[tri] * w[..., None]).sum(1)
        # where on the fallen cloth
        N = normals(self.P, self.T)
        if self.fine is not None:  # the mesh's own facets are no folds
            A_ = adjacency(self.T, len(self.P)); N = unit(N + A_ @ N); N = unit(N + .7 * (A_ @ N))
        kind = self.kind  # every part takes its colours and folds only from itself
        low_n = normals(P, F)  # smooth across the seams of the picture
        merge = {}
        low = np.zeros_like(self.P); np.add.at(low, self.point, low_n); low = unit(low)
        nl = unit((low[tri] * w[..., None]).sum(1))
        nh = np.zeros_like(nl); extra = {}
        for k in range(kind.max() + 1):
            m = kind[tri[:, 0]] == k
            if not m.any():
                continue
            src = np.flatnonzero(kind == k)
            if k == 0 and self.fine is not None:  # the same place on the flat piece, not the nearest in the room: a fold's own layers do not mix
                at_, way = self.fine; ok = np.isfinite(way[:, 0]); src = at_[ok]; f3 = face[on][m]; xy = (self.on_flat[F][f3] * w[m][..., None]).sum(1); who = self.on_piece[F][f3].max(1); dd, i = cKDTree(np.c_[way[ok][:, :2], way[ok][:, 2] * 10]).query(np.c_[xy, who * 10.0], k=4)
            else:
                dd, i = cKDTree(np.concatenate([self.P[src], N[src] * .02], 1)).query(np.concatenate([pos[m], nl[m] * .02], 1), k=4, workers=-1)
            ww = 1 / (dd + 2e-4) ** 2; ww /= ww.sum(1, keepdims=True)
            nh[m] = unit((N[src][i] * ww[..., None]).sum(1)); extra[k] = (m, src[i], ww)
        del merge
        # tangent frame of each low face
        c3, c2 = P[F], uv
        e1, e2 = c3[:, 1] - c3[:, 0], c3[:, 2] - c3[:, 0]
        d1, d2 = c2[:, 1] - c2[:, 0], c2[:, 2] - c2[:, 0]
        det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; det = np.where(np.abs(det) < 1e-14, 1e-14, det)
        tx = unit((e1 * d2[:, 1:] - e2 * d1[:, 1:]) / det[:, None]); ty = unit((e2 * d1[:, :1] - e1 * d2[:, :1]) / det[:, None])
        f = face[on]
        t_ = unit(tx[f] - nl * (tx[f] * nl).sum(1, keepdims=True)); b_ = unit(ty[f] - nl * (ty[f] * nl).sum(1, keepdims=True))
        nm = np.stack([(nh * t_).sum(1), (nh * b_).sum(1), np.maximum((nh * nl).sum(1), .15)], 1); nm = unit(nm); plain = np.zeros(len(pos))
        if hasattr(q, "flat") and self.slot != "bottom":  # one picture serves all sizes: over the chest it holds nothing that comes from the shape of the first body
            import sewn; plain = np.maximum(sewn.chest(q.d, pos, True), sewn.chest(q.d, pos, False)) * (kind[tri[:, 0]] == 0); nm = unit(nm * np.stack([1 - .9 * plain, 1 - .9 * plain, np.ones(len(pos))], 1))
        # hollow and raised cloth
        A = adjacency(self.T, len(self.P)); hollow = ((A @ self.P - self.P) * N).sum(1)
        for _ in range(16):  # shade lies in the whole of a fold, not in beads along it
            hollow = .5 * hollow + .5 * (A @ hollow)
        shade = np.zeros(len(pos)); zone = np.zeros(len(pos)); metal = np.zeros(len(pos)); shell = np.zeros((len(pos), 3))
        zv = self.Z.copy()
        shell_all = np.concatenate([q.shell, self.P[self.part_from:]])
        for k, (m, i, ww) in extra.items():
            for out, v in ((shade, hollow), (zone, zv), (metal, self.MT)):
                out[m] = (v[i] * ww).sum(1)
            shade[m] *= 1 - .9 * plain[m]
            shell[m] = (shell_all[i] * ww[..., None]).sum(1)
        piece = kind[tri[:, 0]] == 0
        # seams: where two panels meet, and lines drawn by the cutter
        h = {}
        for i, (a, b, c) in enumerate(q.t.tolist()):
            if self.face_panel[i] < 100:
                for x in ((a, b), (b, c), (c, a)):
                    h.setdefault((min(x), max(x)), set()).add(self.face_panel[i])
        e = np.array([k for k, v in h.items() if len(v) > 1], int).reshape(-1, 2)
        dist = np.full(len(pos), .05)
        if len(e):  # the thread runs smoothly, not along the faces: the line itself is evened out, then dotted without gaps
            use, e = np.unique(e.reshape(-1), return_inverse=True); e = e.reshape(-1, 2); x = q.shell[use].copy(); many = np.bincount(e.reshape(-1), minlength=len(use))
            for _ in range(12):
                s_ = np.zeros_like(x); np.add.at(s_, e[:, 0], x[e[:, 1]]); np.add.at(s_, e[:, 1], x[e[:, 0]]); x = np.where((many > 1)[:, None], .5 * x + .5 * s_ / many[:, None], x)
            k = np.linspace(0, 1, 9)[None, :, None]; pts = (x[e[:, :1]] * (1 - k) + x[e[:, 1:]] * k).reshape(-1, 3)
            on_cloth = shell[piece]; pts = on_cloth[cKDTree(on_cloth).query(pts)[1]]  # and lies on the cloth, not in it
            pr = cKDTree(pts).query_pairs(.006, output_type="ndarray"); mid = pts[pr].mean(1) if len(pr) < 4e5 else pts[:0]; pts = np.concatenate([pts, mid])
            dist[piece] = np.minimum(dist[piece], cKDTree(pts).query(shell[piece], distance_upper_bound=.05)[0])
            dist[~np.isfinite(dist)] = .05
        rim = np.concatenate([q.shell[l] for l in loops(q.t)] or [np.zeros((1, 3)) + 9]) if not hasattr(q, "turned") else q.shell[np.unique(q.t[q.turned[q.t].any(1)])]
        arm = np.zeros(len(pos))
        m, i, ww = extra[0]; arm[m] = (q.arm[i] * ww).sum(1)
        at = q.d.places(shell, arm)
        rimd = cKDTree(rim).query(shell, distance_upper_bound=.08)[0]; rimd[~np.isfinite(rimd)] = .08
        for line in lines:
            v = line(shell, at, rimd, q.d); dist[piece] = np.minimum(dist[piece], np.abs(v[piece]))
        lift = np.zeros(len(pos))
        if getattr(q, "marks", None) is not None:  # what is drawn on the flat pieces: seams beside seams, pockets, the fly
            xy = (self.on_flat[F][face[on]] * w[..., None]).sum(1); who = self.on_piece[F][face[on]].max(1)
            for i, name in enumerate(q.names):
                m = piece & (who == i)
                if m.any():
                    got = q.marks(name, xy[m]); dist[m] = np.minimum(dist[m], np.abs(got[0])); lift[m] = got[1]
                    if len(got) > 2:
                        zone[m] = np.where(got[2] >= 0, got[2], zone[m])
        if self.zone_f is not None:
            class Here: pass
            h = Here(); h.d, h.p, h.shell, h.arm, h.at = q.d, shell[piece], shell[piece], arm[piece], {k: v[piece] for k, v in at.items()}
            zone[piece] = self.zone_f(h)
        img = lambda v, fill=0.0: self.spread(on, v, fill)
        px = self.metres / SIZE
        D = img(dist, .05)
        D = cv2.GaussianBlur(D, (0, 0), 1.4)
        groove = -.0009 * np.exp(-(D / .0016) ** 2) + .00035 * np.exp(-((D - .0045) / .0022) ** 2)
        worn = lift
        if self.creases is not None:
            worn[piece] += self.creases(shell[piece], {k: v[piece] for k, v in at.items()}, arm[piece], q.d)
        worn = img(worn); hollow_ = np.clip((cv2.GaussianBlur(worn, (0, 0), 7) - worn) / .0016, 0, 1); groove = groove + cv2.GaussianBlur(worn, (0, 0), 1.0)
        gy, gx = np.gradient(groove, px)
        Nm = np.stack([img(nm[:, c], 1.0 if c == 2 else 0.0) for c in range(3)], -1)
        Nm[..., 0] -= gx; Nm[..., 1] += gy
        Nm /= np.linalg.norm(Nm, axis=2, keepdims=True)
        sh = np.clip(.80 + np.clip(-shade / .0006, -1, 1) * -0 - np.clip(shade / .00045, -1, 1) * .15, 0, 1)
        ao = img(sh, .8) * (1 - .20 * np.exp(-(D / .0022) ** 2)) * (1 - .30 * hollow_)
        maps = np.stack([ao, np.clip(D / .025, 0, 1), even_edges(np.rint(img(zone))) / 2, img(metal)], -1)
        self.fold_map = np.round((Nm * .5 + .5) * 255).astype("u1"); self.info_map = np.round(np.clip(maps, 0, 1) * 255).astype("u1")

    def spread(self, on, v, fill):
        out = np.full((SIZE, SIZE), fill, float); out[on] = v
        if not hasattr(self, "_fill"):
            _, lab = cv2.distanceTransformWithLabels((~on).astype("u1"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.nonzero(on); order = np.zeros(lab.max() + 1, int); order[lab[on]] = np.arange(len(ys)); self._fill = order[lab]
        return np.asarray(v)[self._fill]

    def other_bodies(self, q, parts, refit, fits):
        """The same cloth on the other dummies: laid on by the ties, then it falls again there."""
        from tailor import Dummy
        names = dict(f=0, m=8, g=6, b=14)
        # four ties a point, and the way left over
        M = self.M_all[self.point].tocsr()
        k = 4; n = len(self.point); ti = np.zeros((n, k), int); tw = np.zeros((n, k))
        for r in range(n):
            a, b = M.indptr[r], M.indptr[r + 1]; o = np.argsort(-M.data[a:b])[:k]; ti[r, :len(o)] = M.indices[a:b][o]; tw[r, :len(o)] = M.data[a:b][o]
        if hasattr(q, "flat") and self.slot in ("top", "full"):
            # what hangs free on the trunk follows the body broadly, through points a hand apart, not every hollow and hill from person to person
            d = q.d; J, S = d.J, d.S; use_ = np.unique(d.tri0); y = d.body[use_]; pool = use_[(d.arm0[use_] < .15) & (y[:, 1] > J["thigh_l"][1] - .10 * S) & (y[:, 1] < J["clavicle_l"][1])]; pick = [int(pool[0])]; far = np.linalg.norm(d.body[pool] - d.body[pick[0]], axis=1)
            while far.max() > .095 * S:
                pick.append(int(pool[far.argmax()])); far = np.minimum(far, np.linalg.norm(d.body[pool] - d.body[pick[-1]], axis=1))
            pick = np.array(pick); x = self.P[self.point]; arm_ = np.concatenate([q.arm, np.zeros(len(self.P) - len(q.arm))])[self.point]; on = (arm_ < .5) & (x[:, 1] < J["clavicle_l"][1] - .075 * S); dd, i = cKDTree(d.body[pick]).query(x[on], k=5); w_ = np.clip(1 - dd[:, :4] / dd[:, 4:], 0, 1) ** 2 + 1e-9; ti[on], tw[on] = pick[i[:, :4]], w_
        tw = np.round(tw / tw.sum(1, keepdims=True) * 65535); tw[:, 0] += 65535 - tw.sum(1); self.ti, self.tw = ti, tw
        W = self.W_all[self.point]; o = np.argsort(-W, 1)[:, :4]; ww = np.take_along_axis(W, o, 1); ww = np.where(ww < .02, 0, ww); ww = np.round(ww / ww.sum(1, keepdims=True) * 255); ww[:, 0] += 255 - ww.sum(1)
        self.bones, self.shares = o, ww
        self.fits = {}
        own = "f" if q.d.sex == "f" else "m"
        for f in [own] if os.environ.get("DRAFT") else fits:  # a draft for looking at: only its own body
            d2 = q.d if f == own else other(names[f])
            if f == own:
                p = self.P
            else:
                size = d2.S / q.d.S; at0, at2 = self.M @ q.d.body, self.M @ d2.body
                p0, shell0, dd = q.p, q.shell, q.d
                if hasattr(q, "flat"):  # the pattern graded to that body, and hung there
                    q.p = at2 + (q.p - at0) * size; q.d = d2; q.hang_on(size)
                else:  # as cut in that body's size: the room it gives shrinks and grows with the person
                    q.p, q.shell = at2 + (q.p - at0) * size, at2 + (q.shell - at0) * size; q.d = d2; mould = getattr(q, "mould", None)
                    if mould is not None:  # and hung on its own chest
                        new = q.widened(q.shell, q.arm, mould[0], d2.J["pelvis"][1] + mould[1] * d2.S, d2.J["pelvis"][1] + mould[2] * d2.S); q.p = q.p + new - q.shell; q.shell = new
                if refit is not None and not hasattr(q, "flat"):
                    refit(q)
                back = [q.p]
                for a in parts:
                    # parts go along with the cloth they are sewn on
                    turn = a.m @ q.p + (a.p - a.m @ p0) * size; back.append(turn)
                p = np.concatenate(back)
                q.p, q.shell, q.d = p0, shell0, dd
            body = d2.body
            self.fits[f] = (p[self.point] - (body[ti] * tw[..., None] / 65535).sum(1))

    def cover_(self, q, reach):
        """Faces of the body that this cloth hides for good."""
        d = q.d
        quads, _ = headfit_quads()
        c = d.body[quads].mean(1); n = unit(np.cross(d.body[quads[:, 2]] - d.body[quads[:, 0]], d.body[quads[:, 3]] - d.body[quads[:, 1]]))
        rim = q.p[np.unique(q.t[q.turned[q.t].any(1)])] if hasattr(q, "turned") else q.p[np.concatenate(loops(q.t))]
        turned = getattr(q, "turned", np.zeros(len(q.p), bool))
        tree = cKDTree(q.p[~turned]); dd, i = tree.query(c); a = q.arm[~turned][i]
        ca = d.arm0[quads].mean(1)
        dirv = q.p[~turned][i] - c
        rd_ = cKDTree(rim).query(c)[0]; ok = (dd < (np.where(rd_ > .070, reach, np.minimum(reach, .006 + .24 * rd_)) if hasattr(q, "flat") else reach)) & (np.abs(a - ca) < (1.1 if hasattr(q, "flat") else .75)) & ((dirv * n).sum(1) > -.012)
        if hasattr(q, "flat"):  # cloth lies before it, not beside it: an open neck is not covered
            ok &= np.linalg.norm(dirv - n * (dirv * n).sum(1, keepdims=True), axis=1) < .016
        if hasattr(q, "flat"):  # deep under the cloth nothing is ever seen, also in the folds between arm and chest
            ok |= (rd_ > .10) & (dd < .08) & ((dirv * n).sum(1) > -.03) & (np.abs(a - ca) < .5)
        rt = cKDTree(rim)
        if hasattr(q, "flat") and self.slot != "bottom":  # over the chest the cloth keeps its own form, whatever lies beneath
            import sewn; more_ = (sewn.chest(d, c, d.ref in (6, 7, 14, 15)) > .05) & (dd < .03) & (ca < .5) & (rd_ > .022)
        else:
            more_ = False
        far_, under_ = ((.085, .060) if getattr(q, "cloth", {}).get("rim") else (.021, .012) if self.name.startswith("shorts") else (.024, .015)) if hasattr(q, "flat") else (.027, .017)
        more = np.zeros(len(c), bool) | more_
        for x in getattr(self, "under", []):  # a shirt front, a collar: what lies right behind them
            dd_, i_ = cKDTree(x).query(c); v = x[i_] - c; more |= (dd_ < .030) & (np.linalg.norm(v - n * (v * n).sum(1, keepdims=True), axis=1) < .009) & ((v * n).sum(1) > -.012) & (c[:, 1] < d.J["neck"][1] - np.where((np.abs(c[:, 0]) < .040 * d.S) & (c[:, 2] > d.J["neck"][2]), .045, .014) * d.S)
            more |= (ca < .5) & (c[:, 1] < d.J["neck"][1] - .060 * d.S) & (c[:, 1] > np.percentile(q.p[:, 1], .5) + .10 * d.S)  # who wears a jacket shows no skin on the trunk
            r_ = np.hypot(c[:, 0], c[:, 2] - d.J["neck"][2] - .006 * d.S) / d.S; h_ = (c[:, 1] - d.J["neck"][1]) / d.S; x_ = np.abs(c[:, 0]) / d.S; behind = c[:, 2] < d.J["neck"][2]
            more |= (ca < .5) & (h_ > -.061) & ((r_ > .050) & (h_ < .018) & ((x_ > .046) | behind) | (r_ > .052) & (h_ < -.012) & ((x_ > .034) | behind))  # nor beneath the collar, except at the throat
        if getattr(q, "weights_", None) is not None:  # nobody sees the thighs in a skirt, but they would come through it with every step
            low_ = np.percentile(q.p[:, 1], .5); more |= (c[:, 1] > low_ + getattr(q, "bare_", .115) * d.S) & (c[:, 1] < d.J["thigh_l"][1] + .06 * d.S) & (ca < .3)
        self.hides = more | ok & (rt.query(c)[0] > far_) & (rt.query(q.p[~turned][i])[0] > under_)  # the skin goes on well under the border
        if getattr(q, "cloth", {}).get("rim") and hasattr(q, "flat"):  # wide armholes: only what cloth covers from every side
            self.hides = tidy.seen(self.hides, c, n, q.p, q.t)

    def save(self):
        os.makedirs(OUT, exist_ok=True)
        if self.slot != "shoes":
            n = tidy.even(self.fits, self.ti, self.tw / 65535, self.index); n and print(self.name, n, "points put back")
        step_ = max(np.abs(v).max() for v in self.fits.values()) / 32700
        arr = dict(uv=np.round(np.clip(self.uv, 0, 1) * 65535).astype("u2"), index=self.index.astype("u2"), tie=self.ti.astype("u2"), tie_share=self.tw.astype("u2"), bones=self.bones.astype("u1"), shares=self.shares.astype("u1"),
                   hides=np.packbits(self.hides, bitorder="little"), zone_part=np.array([0], "u1"))
        for f, v in self.fits.items():
            arr["fit_" + f] = np.round(v / step_).astype("i2")
        tidy.smooth(arr, float(step_), self.slot)
        arr["bones"], arr["shares"], _ = tidy.limbs(tidy.places_of(arr), arr["bones"].reshape(-1, 4), arr["shares"].reshape(-1, 4), arr["index"])
        if self.slot != "shoes" and self.name not in ("tank", "dress_long"):
            arr["hides"], _ = tidy.covered(arr, float(step_))
        # written aside and put in place at once: somebody may be looking
        there = [os.path.join(OUT, self.name + e) for e in (".people", "_fold.png", "_info.png")]; aside = [os.path.join(OUT, ".new_" + os.path.basename(f)) for f in there]
        n = pack.write(aside[0], arr, kind="garment", garment=self.name, slot=self.slot, step=float(step_), metres=float(self.metres), look=self.look)
        cv2.imwrite(aside[1], self.fold_map[..., ::-1]); cv2.imwrite(aside[2], self.info_map[..., [2, 1, 0, 3]])
        for a, b in zip(aside, there):
            os.replace(a, b)
        print(self.name, "points", len(self.point), "faces", len(self.index), "metres %.2f" % self.metres, "hides", int(self.hides.sum()), "bytes", n, flush=True)


_others = {}


def other(ref):
    from tailor import Dummy
    if ref in (0, 8):
        return dummy("f" if ref == 0 else "m")
    if ref not in _others:
        _others[ref] = Dummy(ref)
    return _others[ref]


def headfit_quads():
    import headfit
    return headfit.body_quads()
