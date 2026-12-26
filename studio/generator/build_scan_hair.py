"""Turns real, measured and hand-groomed strands into haircuts for these heads.

Each strand keeps its own shape. 640 guides carry weight, wind and touch; what a strand has beside its guides is stored with it and
turns with them. Sources (see people/people.json for licences) are read from arrays of points `p` and starts `s`.
Usage: python3 build_scan_hair.py [cut ...]"""
import functools
import json
import os
import sys

import numpy as np
from numba import njit, prange
from scipy.cluster.vq import kmeans2
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

import build_hair as bh
import hair_hull
import pack
from build_crowd import pack_strands
import paths
from build_hair import CELL, LOW, K, G, step, unit

DATA = os.path.join(paths.CACHE, "free", "np")
# axes: which source axis is sideways, up, front; scale to centimetres. m: points a strand keeps. clip: sides cut to a + k * distance from the hair's lower edge
CT, CEM = dict(axes=None, scale=.1), dict(scale=.40)
SOURCES = {
    # drawn after real haircuts, all on one head (USC-HairSalon). side: the same cut parted at the side; fringe: with a fringe
    "long_straight": dict(name="Longo liso", src="usc/296", kind="fall", m=20, firm=.06),
    "long_straight_side": dict(of="long_straight", src="usc/259", kind="fall", m=20, firm=.06),
    "long_straight_fringe": dict(of="long_straight", src="usc/420", trim=5.7, slope=.35, kind="fall", m=20, firm=.06),
    "long_wavy": dict(name="Longo ondulado", src="usc/501", kind="fall", m=26, firm=.06),
    "long_wavy_side": dict(of="long_wavy", src="usc/219", kind="fall", m=26, firm=.06),
    "long_wavy_fringe": dict(of="long_wavy", src="usc/501", front="usc/420", trim=5.7, slope=.35, kind="fall", m=26, firm=.06),
    "blowout": dict(name="Ondas soltas", src="usc/188", kind="fall", m=28, firm=.07),
    "blowout_side": dict(of="blowout", src="usc/148", kind="fall", m=28, firm=.07),
    "blowout_fringe": dict(of="blowout", src="usc/188", front="usc/420", trim=5.7, slope=.35, kind="fall", m=28, firm=.07),
    "curly": dict(name="Cacheado longo", src="usc/500", kind="fall", m=34, firm=.10),
    "curly_side": dict(of="curly", src="usc/53", kind="fall", m=34, firm=.10),
    "curly_fringe": dict(of="curly", src="usc/500", front="usc/420", trim=5.7, slope=.35, kind="fall", m=34, firm=.10),
    "shoulder": dict(name="Médio ondulado", tidy=True, src="usc/501", hem=-12.5, kind="fall", m=24, firm=0.18),
    "shoulder_side": dict(of="shoulder", tidy=True, src="usc/219", hem=-12.5, kind="fall", m=24, firm=0.18),
    "shoulder_fringe": dict(of="shoulder", tidy=True, src="usc/501", front="usc/420", hem=-12.5, trim=5.7, slope=.35, kind="fall", m=24, firm=0.18),
    "bob": dict(name="Chanel", tidy=True, src="usc/340", kind="fall", m=20, firm=0.27),
    "bob_middle": dict(of="bob", tidy=True, src="usc/501", hem=-6.5, kind="fall", m=20, firm=0.27),
    "bob_side": dict(of="bob", tidy=True, src="usc/259", hem=-6.5, kind="fall", m=20, firm=0.27),
    "bob_fringe": dict(of="bob", tidy=True, src="usc/392", trim=5.7, slope=.35, kind="fall", m=20, firm=0.27),
    "swept": dict(name="Solto para trás", src="usc/46", kind="fall", m=20, firm=.08, burn=True),
    "swept_fringe": dict(of="swept", src="usc/46", front="usc/420", trim=5.7, slope=.35, kind="fall", m=20, firm=.08, burn=True),
    "bangs": dict(name="Médio com franja reta", src="usc/429", trim=5.7, slope=.35, kind="fall", m=20, firm=0.20),
    "ponytail": dict(name="Rabo de cavalo", src="own/ponytail", kind="tie", m=26, clump=.25, mess=.6, frizz=.6, ragged=.16, firm=.05, burn=True),
    "ponytail_fringe": dict(of="ponytail", src="own/ponytail", front="usc/420", trim=5.7, slope=.35, kind="tie", m=26, clump=.25, mess=.6, frizz=.6, ragged=.16, firm=.05, burn=True),
    "bun": dict(name="Coque", src="own/bun", kind="bun", m=34, clump=.2, mess=.4, frizz=.7, ragged=.03, firm=.95, burn=True),
    "bun_fringe": dict(of="bun", src="own/bun", front="usc/420", trim=5.7, slope=.35, kind="bun", m=34, clump=.2, mess=.4, frizz=.7, ragged=.03, firm=.95, burn=True),
    "braids": dict(name="Tranças", src="usc/296", plait=dict(apart=1.60, pitch=2.3, round_=.25, hairs=13), hem=-13.0, kind="fall", m=84, bends=46, firm=.10, width=3.3),
    "braids_fringe": dict(of="braids", src="usc/420", trim=6.4, slope=.35, plait=dict(apart=1.60, pitch=2.3, round_=.25, hairs=13), hem=-13.0, kind="fall", m=84, bends=46, firm=.10, width=3.3),
    "pixie": dict(calm=True, name="Curtinho repicado", src="usc/64", kind="short", m=14, count=46000, under=20000, firm=.35),
    "quiff": dict(name="Topete", src="usc/389", kind="short", m=14, count=46000, under=22000, clip=(.35, .50), top=(8.0, 11.2), nape=-4.6, clump=.5, firm=.45, burn=True),
    "side_part": dict(name="Social de lado", src="usc/357", kind="short", m=14, count=46000, under=20000, clip=(.35, .45), top=(8.0, 11.2), cap=9.0, nape=-4.2, firm=.45),
    "slick_back": dict(name="Para trás", src="usc/65", kind="short", m=14, count=46000, under=20000, clip=(.45, .55), top=(7.5, 11.0), nape=-4.6, clump=.16, mess=.4, flat=.55, firm=.45, burn=True),
    "curtains": dict(name="Repartido ao meio", src="usc/395", kind="short", m=16, count=46000, under=20000, trim=4.6, firm=.30),
    "mop": dict(calm=True, name="Desfiado", src="usc/272", kind="short", m=14, count=46000, under=20000, trim=5.9, slope=.3, clip=(1.0, 1.1), top=(6.5, 10.5), firm=.30),
    "fade": dict(name="Degradê com volume", src="usc/372", kind="short", m=12, count=46000, under=26000, clip=(.52, .24), top=(8.4, 11.8), cap=4.6, clump=.5, firm=.5),
    "buzz": dict(name="Raspado", src="own/buzz", kind="short", m=6, count=9000, under=60000, clip=(.42, .06), top=(20, 21), cap=.75, clump=0, mess=0, frizz=.3, width=.9, firm=1.0),
    # measured on real wigs (CT2Hair)
    "afro": dict(name="Black cacheado", src="Jewfro", kind="round", width=1.9, m=44, bends=26, firm=.40),
    "curls": dict(name="Cachos médios", src="Jheri", kind="round", width=1.8, m=36, bends=24, firm=.40),
    "curly_top": dict(name="Cachos curtos", src="Curly", kind="short", width=1.5, m=30, bends=20, clip=(.15, .22), firm=.50),
}
BASE = dict(count=46000, width=1.2, firm=.1, clip=None, longer=1.0, under=26000, **CT)


def load(src):
    if src.startswith("blend/"):
        z = np.load(os.path.join(DATA, "blend.npz")); k = src[6:]
        return z[k] - z[k + "_t"], z[k + "_s"]
    z = np.load(os.path.join(DATA, src + ".npz"))
    return z["p"], z["s"]


@njit(parallel=True, cache=True)
def lay_out(P, s, pick, m, limit):
    """Strands as m points at even steps along them, cut at the limit."""
    out = np.zeros((len(pick), m, 3)); size = np.zeros(len(pick))
    for q in prange(len(pick)):
        a, b = s[pick[q]], s[pick[q] + 1]; n = b - a; d = np.zeros(n)
        for i in range(1, n):
            d[i] = d[i - 1] + ((P[a + i] - P[a + i - 1]) ** 2).sum() ** .5
        L = min(d[n - 1], limit[q]); size[q] = L; i = 0
        for j in range(m):
            x = L * j / (m - 1)
            while i < n - 2 and d[i + 1] < x:
                i += 1
            f = min(max((x - d[i]) / max(d[i + 1] - d[i], 1e-9), 0), 1); out[q, j] = P[a + i] * (1 - f) + P[a + i + 1] * f
    return out, size


def similar(a, b):
    """Scale, turn and shift that lay a on b."""
    ca, cb = a.mean(0), b.mean(0); u, d, vt = np.linalg.svd((a - ca).T @ (b - cb)); s = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    R = (u * s) @ vt; k = (d * s).sum() / ((a - ca) ** 2).sum(); return k, R, cb - k * ca @ R


def fit(root, head, free):
    """Lays the source's scalp on this head's: tries several ways to face, keeps the one where both cover each other best."""
    place = (bh.scalp(head.middle) > .5) & (head.middle[:, 1] > -3); r = np.random.default_rng(3)
    skin = head.middle[r.choice(len(place), 5000, p=place * head.area / (place * head.area).sum())]; near = cKDTree(skin)
    q0 = root[r.choice(len(root), 4000)]; best = (1e9,)
    for yaw in (np.arange(0, 360, 30) if free is True else [free or 0]):
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw)); T = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]); q = (q0 - q0.mean(0)) @ T; k = 1.0
        M, o = T, -q0.mean(0) @ T; q = q + skin.mean(0); o = o + skin.mean(0)
        for i in range(60):
            d, j = near.query(q); w = d < np.percentile(d, 85); back, e = cKDTree(q).query(skin[::4]); z = back < np.percentile(back, 85)
            a = np.concatenate([q[w], q[e[z]]]); b = np.concatenate([skin[j[w]], skin[::4][z]]); k, R, t = similar(a, b)
            total = np.linalg.norm(M[0]) * k; k = k if .82 < total < 1.18 else 1.0; t = b.mean(0) - k * a.mean(0) @ R
            q = k * q @ R + t; M, o = k * M @ R, k * o @ R + t
        cost = near.query(q)[0].mean() + cKDTree(q).query(skin)[0].mean()
        if free is True and "-v" in sys.argv:
            print("  yaw", yaw, round(cost, 2))
        if cost < best[0]:
            best = (cost, M, o, yaw)
    return best


def smooth_field(at, value, p, n=90, wide=2.2):
    d, i = cKDTree(at).query(p, k=n); w = np.exp(-(d / wide) ** 2) + 1e-6
    return (value[i] * w[..., None]).sum(1) / w.sum(1, keepdims=True)


@njit(parallel=True, cache=True)
def laid(D, low, cell, P, much, along):
    """Presses hair towards the skin, as gel does: each point loses a part of its height. along: centimetres from the root, empty for all of the hair alike."""
    n, m = P.shape[:2]
    for i in prange(n):
        g = np.zeros(3)
        for j in range(1, m):
            w = bh.away(D, low, cell, P[i, j], g)
            if along.shape[0] > 0:
                if .75 < w < 8 and along[i, j] < 8:
                    P[i, j] -= g * (w - .75) * much * min(1.0, (8 - along[i, j]) / 4) * min(1.0, max(0.0, (P[i, j, 1] - 6) / 3))
            elif .15 < w < 8:
                P[i, j] -= g * (w - .15) * much * min(1.0, j / m * 4) * min(1.0, max(0.0, (P[i, j, 1] - 2) / 4))
    return P


@njit(parallel=True, cache=True)
def clear(D, low, cell, P, room, rounds):
    """Takes strands out of the skin and evens what that bends; every piece keeps its length."""
    n, m = P.shape[:2]
    for i in prange(n):
        g = np.zeros(3); L = np.zeros(m); push = np.zeros((m, 3))
        for j in range(1, m):
            L[j] = ((P[i, j] - P[i, j - 1]) ** 2).sum() ** .5
        for r in range(rounds):
            push[:] = 0; any_ = False
            for j in range(1, m):
                w = bh.away(D, low, cell, P[i, j], g); want = room * min(1.0, .25 + j / m * 3)
                if w < want:
                    push[j] = g * (want - w); any_ = True
            if not any_:
                break
            for k in range(3):
                for j in range(1, m - 1):
                    push[j] = np.maximum(np.abs(push[j]), 0) * np.sign(push[j]) * .5 + (push[j - 1] + push[j + 1]) * .25
            for j in range(1, m):
                P[i, j] += push[j] * 1.4
            for j in range(1, m):
                d = P[i, j] - P[i, j - 1]; l = (d ** 2).sum() ** .5 + 1e-9; P[i, j] = P[i, j - 1] + d * (L[j] / l)
    return P


def ground(head, q):
    """Nearest place of the skin as a triangle and shares."""
    ok = head.middle[:, 1] > -9; t = np.flatnonzero(ok); _, i = cKDTree(head.middle[ok]).query(q, k=12); i = t[i]
    a, b, c = (head.p[head.t[i, e]] for e in range(3)); u, v, w = b - a, c - a, q[:, None] - a
    uu, uv, vv, wu, wv = [(x * y).sum(-1) for x, y in ((u, u), (u, v), (v, v), (w, u), (w, v))]; z = uu * vv - uv * uv + 1e-12
    s, r = (vv * wu - uv * wv) / z, (uu * wv - uv * wu) / z; s = np.clip(s, 0, 1); r = np.clip(r, 0, 1 - s); p = a + u * s[..., None] + v * r[..., None]
    k = ((p - q[:, None]) ** 2).sum(-1).argmin(1); n = np.arange(len(q)); share = np.stack([1 - s - r, s, r], -1)[n, k]; tri = head.t[i[n, k]]
    return tri, share, p[n, k], unit((head.n[tri] * share[..., None]).sum(1))


def covered(head, X):
    """How much hair lies over each strand, 0 (outermost) to 1."""
    cell = .5; low = X.reshape(-1, 3).min(0) - 4; size = ((X.reshape(-1, 3).max(0) + 4 - low) / cell).astype(int) + 2
    seg = np.linalg.norm(np.diff(X, axis=1), axis=2); q = ((X[:, 1:] - low) / cell).astype(int).reshape(-1, 3)
    V = np.zeros(size); np.add.at(V, tuple(q.T), seg.reshape(-1)); V = gaussian_filter(V, .8) * 46000 / len(X)
    out = unit(X - np.array([0, 4.5, -.5]) * np.array([1, 1, 1])); out[..., 1] = np.where(X[..., 1] < 2, 0, out[..., 1]); out = unit(out); s = np.zeros(X.shape[:2])
    for i in range(1, 9):
        q = ((X + out * i * cell - low) / cell).astype(int); q = np.clip(q, 0, size - 1); s += V[tuple(np.moveaxis(q, -1, 0))]
    return s


def whole(P, s, root, size, keep, c):
    """Leaves out the scanner's fragments: strands far shorter than those beside them, and those that run across the others."""
    j = np.flatnonzero(keep); _, i = cKDTree(root[j]).query(root[j], k=80); usual = np.percentile(size[j][i], 80, axis=1); good = np.zeros(len(root), bool)
    ok = size[j] > c.get("least", .80 if c["m"] < 24 else .70) * usual; X, _ = lay_out(P, s, j, 7, np.full(len(j), 1e9)); T = unit(np.diff(X, axis=1)); M = (X[:, 1:] + X[:, :-1]) / 2
    some = np.flatnonzero(ok); some = some[:: max(1, len(some) // 20000)]; tree = cKDTree(M[some].reshape(-1, 3)); near = T[some].reshape(-1, 3); _, q = tree.query(M.reshape(-1, 3), k=24, workers=-1)
    along = (near[q].mean(1) * T.reshape(-1, 3)).sum(1).reshape(-1, 6); worst = along.min(1); limit = max(np.percentile(worst[ok], c.get("stray", 22)), -1)
    good[j] = ok & (worst >= min(limit, .80)); return good


def under(head, X, L, c, r, many):
    """The short hair below: what a scan never sees between the locks, and the clippers' work at nape and ears."""
    p, t = head.middle, head.t; w = head.area * bh.growth(p) * (p[:, 1] > -9) * ~bare_ear(p) * (1 + 1.6 * step(6.4, 4.6, p[:, 1]) * (np.abs(p[:, 0]) > 5)); i = r.choice(len(p), many, p=w / w.sum()); a = r.random((many, 2)); a = np.where(a.sum(1, keepdims=True) > 1, 1 - a, a); share = np.stack([1 - a.sum(1), a[:, 0], a[:, 1]], 1)
    q = (head.p[t[i]] * share[..., None]).sum(1); n = unit((head.n[t[i]] * share[..., None]).sum(1)); ok = r.random(many) < np.clip(bh.growth(q) * 1.4, 0, 1); i, share, q, n = i[ok], share[ok], q[ok], n[ok]
    j = np.flatnonzero(L > .3)[::3]; e = np.linalg.norm(X[j] - X[j, :1], axis=2); k = np.minimum((e < 1.5).sum(1), X.shape[1] - 1); way = unit(X[j, k] - X[j, 0]); way = smooth_field(X[j, 0], way, q, 60, 1.2)
    down = np.array([0, -1.0, -.35]); way = unit(way) + down * step(9, 5, q[:, 1])[:, None] * .8 + r.normal(size=q.shape) * .16; way = unit(way - (way * n).sum(1, keepdims=True) * n)
    size = shorn(head, q, c)[0] if c["clip"] else np.full(len(q), 1.7); size = np.minimum(size, 1.7) * (.75 + .5 * r.random(len(q))); s = np.linspace(0, 1, c["m"])[None, :, None] * size[:, None, None]
    return q[:, None] + way[:, None] * s + n[:, None] * (np.minimum(s * .45, .10 + s * .10) - s * s / 19), t[i], share, n


def shorn(head, at, c):
    """How long the clippers leave the hair at these places, and how much of the top it is."""
    q = head.middle[(bh.scalp(head.middle) < .3) & (head.middle[:, 1] < 6.5) & (head.middle[:, 1] > -8) & ((np.abs(head.middle[:, 0]) > 5.9) | (head.middle[:, 2] < 0))]
    x, y, z = at.T; far = cKDTree(q).query(at)[0]; lo, hi = c.get("top", (6.0, 11.0)); over = step(lo, hi, y + .10 * np.maximum(z, 0)) * step(-10, -4.5, z)
    return np.minimum(c["clip"][0] + c["clip"][1] * far + over * 30, c.get("cap", 99)), over


def above(X, over, m):
    """Cuts each strand where it first comes to a forbidden place."""
    first = np.where(over.any(1), over.argmax(1), m); part = np.clip(first / (m - 1), .05, 1)[:, None]; e = np.linspace(0, 1, m)[None] * part * (m - 1); i = np.minimum(e.astype(int), m - 2); e = (e - i)[..., None]; row = np.arange(len(X))[:, None]; return X[row, i] * (1 - e) + X[row, i + 1] * e


def above_eyes(X, c, r):
    """Hair that hangs over the eyes is cut above them."""
    x, y, z = X[..., 0], X[..., 1], X[..., 2]; over = (z > 6.5) & (np.abs(x) < 6) & (y < c["trim"] - np.maximum(np.abs(x) - 2.6, 0) * c.get("slope", 1.5) + (r.random(len(X))[:, None] - .5) * .9); first = np.where(over.any(1), over.argmax(1), c["m"])
    part = np.clip(first / (c["m"] - 1), .05, 1)[:, None]; e = np.linspace(0, 1, c["m"])[None] * part * (c["m"] - 1); i = np.minimum(e.astype(int), c["m"] - 2); e = (e - i)[..., None]; row = np.arange(len(X))[:, None]; X = X[row, i] * (1 - e) + X[row, i + 1] * e
    return X


def scanned(name, c, head, D, r):
    P, s = load(c["src"]); P = P.astype(float)
    ax = c["axes"] or (2, 1, 3); P = np.stack([P[:, abs(a) - 1] * np.sign(a) for a in ax], 1) * c["scale"]
    if c["axes"] is None:  # keep left and right as they were
        P[:, 0] *= 1
    root = P[s[:-1]]; size = np.add.reduceat(np.concatenate([np.linalg.norm(np.diff(P, axis=0), axis=1), [0]]) * ~np.isin(np.arange(len(P)), s[1:] - 1), s[:-1]); ok = size > (.6 if c["kind"] != "fall" else 1.5)
    cost, M, o, yaw = fit(root[ok], head, c.get("yaw", c["axes"] is None)); P = P @ M + o; a = np.radians(c.get("turn", 0)); P = P @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    a = np.radians(c.get("tilt", 0)); P = P - (0, 4, 0); P = P @ np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]]) + (0, 4, 0); root = P[s[:-1]]
    # the scalp's leftover difference is taken off along with the hair that grows there
    tri, share, on, n = ground(head, root); keep = ok & (r.random(len(root)) < np.clip(bh.growth(on) * 1.3, 0, 1)) & (np.linalg.norm(on - root, axis=1) < 3.5)
    keep &= whole(P, s, root, size, keep, c)
    pick = np.flatnonzero(keep); count = c["count"]; pick = r.choice(pick, count, replace=len(pick) < count)
    k = np.linalg.norm(M[0]); limit = np.full(len(pick), 1e9)
    if c["clip"]:
        limit = shorn(head, on[pick], c)[0] * (.9 + .2 * r.random(len(pick)))
        stays = limit > 1.1; pick, limit = pick[stays], limit[stays]
    X, L = lay_out(P, s, pick, c["m"], limit); own = smooth_field(root[pick][::4], (on - root)[pick][::4], root[pick]); exact = (on - root)[pick]; t = np.linspace(0, 1, c["m"])[None, :, None]
    X = X + own[:, None] + (exact - own)[:, None] * np.exp(-t * L[:, None, None] / 1.5)
    if c.get("trim"):
        X = above_eyes(X, c, r)
    if c["m"] > 6:  # the scanner's own tremble
        Y = X.copy(); Y[:, 1:-1] = X[:, 1:-1] * .5 + (X[:, :-2] + X[:, 2:]) * .25; X = Y if c["m"] < 20 else X
    tri, share, n = tri[pick], share[pick], n[pick]
    if c["kind"] == "short":
        below = under(head, X, L, c, r, c["under"]); X, tri, share, n = (np.concatenate(v) for v in zip((X, tri, share, n), below))
    elif c["kind"] == "round":  # small curls close to the skin fill what the scan never saw
        small = np.argsort(r.random(len(X)) + step(3.0, 7.0, L) * 2)[:18000]; q0 = X[small, :1]; T2, B2, Q2, N2 = on_scalp(head, r, 18000); d, j = cKDTree(q0[:, 0]).query(Q2, k=3); src = small[j[np.arange(len(Q2)), r.integers(0, 3, len(Q2))]]; part = np.clip(2.6 / np.maximum(L[src], 2.6), .2, 1); y = np.linspace(0, 1, c["m"])[None] * part[:, None] * (c["m"] - 1); i = np.minimum(y.astype(int), c["m"] - 2); f = (y - i)[..., None]; row = src[:, None]; Y = X[row, i] * (1 - f) + X[row, i + 1] * f
        X, tri, share, n = np.concatenate([X, Q2[:, None] + (Y - Y[:, :1]) * .85]), np.concatenate([tri, T2]), np.concatenate([share, B2]), np.concatenate([n, N2])
    X = clear(D, LOW, CELL, X, .06 if c["kind"] == "short" else .10, 14)
    return X, tri, share, n, yaw, cost, k


USC = os.path.join(paths.CACHE, "free", "usc", "x", "hairstyles")


@functools.lru_cache(None)
def salon_head():
    """How the salon's own head lies on ours: one answer for all its haircuts."""
    v, F = [], []
    for l in open(os.path.join(USC, "head_model.obj")):
        q = l.split()
        if q and q[0] == "v":
            v.append([float(x) for x in q[1:4]])
        elif q and q[0] == "f":
            q = [int(x.split("/")[0]) - 1 for x in q[1:]]; F += [[q[0], q[k], q[k + 1]] for k in range(1, len(q) - 1)]
    v, F = np.array(v), np.array(F); h = bh.Head(); ours = h.middle[(h.middle[:, 1] > -8) & (h.area > 0)]; ours = ours[np.random.default_rng(1).choice(len(ours), 9000, p=(lambda w: w / w.sum())(h.area[h.middle[:, 1] > -8]))]
    m = v[F].mean(1); k = 80.0; R = np.eye(3); t = np.array([0, 14.8, 1.0]) - k * np.array([0, v[:, 1].max(), 0]); tree = cKDTree(m)
    for i in range(120):
        back = ((ours - t) @ R.T) / k; d, j = tree.query(back); ok = d < np.percentile(d, 88); k, R, t = similar(m[j[ok]], ours[ok])
    print("salon head", round(k, 2), "off", np.round(np.median(d) * k, 2), "cm"); return k, R, t


def salon(n, m, shorter=1.0):
    """A haircut of the salon as (strands, m, 3) on our head."""
    b = np.fromfile(os.path.join(USC, "strands%05d.data" % n), "<i4"); d = b.view("<f4"); i = 1; P, S = [], [0]
    for _ in range(b[0]):
        c = b[i]
        if c > 2:
            P.append(d[i + 1:i + 1 + 3 * c].reshape(c, 3)); S.append(S[-1] + c)
        i += 1 + 3 * c
    k, R, t = salon_head(); P = k * np.concatenate(P).astype(float) @ R + t; S = np.array(S); X, L = lay_out(P, S, np.arange(len(S) - 1), m, np.full(len(S) - 1, 1e9)); return X[L > 1.0]


def own_guides(name, m):
    """A combed cut's guides as strands."""
    h, a = pack.read(os.path.join(paths.CACHE, "combed", name + ".people")); Q = a["guides"][h["sets"].index("base")].astype(float) * h["step"]; S = np.arange(0, len(Q) * K + 1, K); return lay_out(Q.reshape(-1, 3), S, np.arange(len(Q)), m, np.full(len(Q), 1e9))[0]


def drawn(src, m):
    return own_guides(src[4:], m) if src.startswith("own/") else salon(int(src[4:]), m)


def bare_ear(p):
    """In the shell of the ear and behind its lobe nothing grows."""
    return (np.abs(p[:, 0]) > 6.2) & (p[:, 1] < 2.95) & (p[:, 2] > -1.5) & (p[:, 2] < 1.05)


def line(p):
    """Centimetres behind the front hairline as hair really stands there: it runs out and in by some millimetres, in bays and tufts of every size."""
    u = p[:, 0] * 1.3 + p[:, 2] * .9 - p[:, 1] * .7; return bh.inside(p) + .26 * np.sin(u * 1.45 + 1.8 * np.sin(u * .53)) + .17 * np.sin(u * 3.7 + 1.6 * np.sin(u * 1.9) + 2) + .12 * np.sin(u * 9.3 + 2.2 * np.sin(u * 4.1))


def stands(p):
    """How thick hair stands: few in front of the line, all of it a good centimetre behind it, in small tufts between which the skin shows."""
    d = line(p); x, y, z = p.T; tuft = np.sin(x * 17 + 2.3 * np.sin(y * 7 + z * 5)) + np.sin(y * 19 - z * 13 + 2.1 * np.sin(x * 8)); near = step(1.0, .1, d); thick = .07 * step(-.45, -.05, d) + .38 * step(-.05, .55, d) + .55 * step(.45, 1.15, d)
    return np.where(z > 0, thick * (1 - near * .75 * step(.5, -.6, tuft)) * (bh.scalp(p - np.array([0, .0, 0])) > -1) * (d > -.45), bh.growth(p))


def short_front(X, q, n, r):
    """At the front line hair is new: short, fine, each its own way; a little behind it some of it still is."""
    d = line(q); L = np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1); u = r.random(len(q)); want = np.where(d < .28, .5 + 2.2 * u ** 1.6, np.where(u < .5 * step(1.15, .25, d), 1.4 + 4 * r.random(len(q)) ** 1.4, 99)); k = np.flatnonzero((q[:, 2] > 0) & (d < 1.15) & (want < L))
    if len(k):
        m = X.shape[1]; y = np.linspace(0, 1, m)[None] * (want[k] / L[k])[:, None] * (m - 1); i = np.minimum(y.astype(int), m - 2); f = (y - i)[..., None]; row = k[:, None]; X[k] = X[row, i] * (1 - f) + X[row, i + 1] * f
    k = np.flatnonzero((q[:, 2] > 0) & (d < 1.5)); s = np.concatenate([np.zeros((len(k), 1)), np.cumsum(np.linalg.norm(np.diff(X[k], axis=1), axis=2), 1)], 1); T = unit(X[k, 1] - X[k, 0]); A = unit(np.cross(T, n[k])); w = step(1.5, .1, d[k])[:, None]; turn = np.tan(np.clip(r.normal(size=(len(k), 1)) * .28, -.7, .7)); bow = r.normal(size=(len(k), 1)) * .11
    X[k] += A[:, None] * ((turn * np.minimum(s, 1.2 + s * .15) + bow * np.minimum(s, 2.5) ** 2) * np.exp(-(s / 7) ** 2) * w)[..., None]; return X


def ends(X, r, c):
    """Hair is never one length: over the last centimetres it thins out, gathers in points, and each lock ends a little higher or lower."""
    n, m = X.shape[:2]; L = np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1); far = c.get("thin_ends", 3.8); e = X[:, -1]; some = r.choice(n, 240, replace=False); lock = cKDTree(e[some]).query(e)[1]; less = far * r.random(n) ** 1.5 + (r.random(240) ** 1.3 * far * .42)[lock]; part = np.clip(1 - less / np.maximum(L, 1), .6, 1)
    y = np.linspace(0, 1, m)[None] * part[:, None] * (m - 1); i = np.minimum(y.astype(int), m - 2); f = (y - i)[..., None]; row = np.arange(n)[:, None]; X = X[row, i] * (1 - f) + X[row, i + 1] * f; L = L * part
    e = X[:, -1]; many = n // 55; some = r.choice(n, many, replace=False); lock = cKDTree(e[some]).query(e)[1]; C = np.zeros((many, m, 3)); np.add.at(C, lock, X); C /= np.maximum(np.bincount(lock, minlength=many), 1)[:, None, None]; s = np.linspace(0, 1, m)[None] * L[:, None]; k = (.15 + .60 * r.random(many))[lock][:, None] * step(6.5, .3, L[:, None] - s) * (L[:, None] > 6)
    return X + (C[lock] - X) * k[..., None] + (r.normal(size=(many, 1, 3)) * .22)[lock] * (step(5, 0, L[:, None] - s) * (L[:, None] > 6))[..., None]


@njit(parallel=True, cache=True)
def held_in(D, low, cell, P, much):
    """The hair of the nape lies under the rest, close to the neck."""
    n, m = P.shape[:2]
    for i in prange(n):
        g = np.zeros(3)
        for j in range(1, m):
            w = bh.away(D, low, cell, P[i, j], g)
            if .12 < w < 6:
                P[i, j] -= g * (w - .12) * much
    return P


def flat_roots(D, low, X):
    """Near its root long hair lies on the head; it does not rise from the crown in loops."""
    s = np.concatenate([np.zeros((len(X), 1)), np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=2), 1)], 1); return laid(D, low, CELL, X, .6, s)


def fringed(X, tri, share, q, n, c, r):
    """A fringe without windows: where little of it lies over the forehead hair from both sides is drawn in; it ends unevenly, bent a little, not as cut with a ruler."""
    m = c["m"]; t = np.linspace(0, 1, m); zone = lambda P: (P[..., 2] > 6.8) & (np.abs(P[..., 0]) < 5.2) & (P[..., 1] < 8.6) & (P[..., 1] > c["trim"] - .6); over = zone(X).any(1); k = np.flatnonzero(over & (X[:, -1, 1] < c["trim"] + 1.6))
    if len(k) < 300:
        return X, tri, share, q, n
    bins = np.linspace(-4.7, 4.7, 48); P = X[k]; low = (P[..., 1] < 8.2) & (P[..., 1] > c["trim"]) & (P[..., 2] > 6.8); H = np.histogram(P[low][:, 0], bins)[0]; have = np.convolve(H, [.25, .5, .25], "same"); want = np.percentile(have, 70); lack = np.clip(want * 1.45 - have, 0, None); mid = (bins[1:] + bins[:-1]) / 2
    per = max(low.sum() / max(low.any(1).sum(), 1), 1); add = np.round(lack / per).astype(int); to = np.repeat(mid, add) + r.normal(size=add.sum()) * .12
    if len(to):
        at = P[:, -1, 0]; j = np.abs(at[None, :] - to[:, None]) + r.random((len(to), len(k))) * 1.6; j = j.argmin(1); Y = P[j].copy(); s = t[None] ** 1.3; Y[..., 0] += (to - at[j])[:, None] * s; new = k[j]; X, tri, share, q, n = np.concatenate([X, Y]), np.concatenate([tri, tri[new]]), np.concatenate([share, share[new]]), np.concatenate([q, q[new]]), np.concatenate([n, n[new]]); k = np.concatenate([k, np.arange(len(X) - len(to), len(X))])
    # the ends: by locks, some hairs much shorter, all bent in and to a side
    P = X[k]; e = P[:, -1, 0]; lock = np.round((e + .18 * np.sin(e * 7)) / .42).astype(int) + 40; L = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1); less = np.clip(.55 * r.random(120)[lock] + 1.7 * r.random(len(k)) ** 2.6, 0, .4 * L); y = t[None] * (1 - less / np.maximum(L, 1))[:, None] * (m - 1); i = np.minimum(y.astype(int), m - 2); f = (y - i)[..., None]; row = np.arange(len(k))[:, None]; P = P[row, i] * (1 - f) + P[row, i + 1] * f
    tip = step(3.2, 0, (1 - t)[None] * (L - less)[:, None]); P[..., 0] += tip ** 1.5 * ((r.random(120) - .5) * .75)[lock][:, None] + tip * r.normal(size=(len(k), 1)) * .16; P[..., 2] -= tip ** 2 * (.10 + .25 * r.random((len(k), 1))); X[k] = P; print("fringe", len(k), "drawn in", len(to)); return X, tri, share, q, n


def on_scalp(head, r, many, covered=False):
    """Roots spread evenly over the scalp, thinner towards the hairline."""
    p, t = head.middle, head.t; w = head.area * (bh.growth(p) if covered else stands(p)) * (p[:, 1] > -9) * ~bare_ear(p);  # covered: a fringe hides the line, and must not show skin behind itself
    i = r.choice(len(p), many, p=w / w.sum()); a = r.random((many, 2)); a = np.where(a.sum(1, keepdims=True) > 1, 1 - a, a); share = np.stack([1 - a.sum(1), a[:, 0], a[:, 1]], 1); q = (head.p[t[i]] * share[..., None]).sum(1); n = unit((head.n[t[i]] * share[..., None]).sum(1)); return t[i], share, q, n


def between(S, q, r, reach=.55):
    """Strands for new roots out of the few beside them that run the same way."""
    d, j = cKDTree(S[:, 0]).query(q, k=8); first = j[np.arange(len(q)), r.integers(0, 2, len(q))]; O = S - S[:, :1]; at = [S.shape[1] // 3, 2 * S.shape[1] // 3, S.shape[1] - 1]
    apart = np.linalg.norm(O[j][:, :, at] - O[first][:, None][:, :, at], axis=3).mean(2); w = np.exp(-(d / reach) ** 2) * np.exp(-(apart / 1.6) ** 2) * (.3 + r.random(d.shape)); w[np.arange(len(q)), (j == first[:, None]).argmax(1)] += .15; w /= w.sum(1, keepdims=True)
    return (O[j] * w[..., None, None]).sum(1)


def styled(X, r, c):
    """What a drawn haircut lacks: locks that part, hairs that stray, ends that are not one length."""
    n, m = X.shape[:2]; t = np.linspace(0, 1, m); size = np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1)
    # ends: each a little shorter, some much
    cut = 1 - c.get("ragged", .10) * r.random(n) ** 1.5 - .22 * (r.random(n) < .10) * r.random(n); y = t[None] * cut[:, None] * (m - 1); i = np.minimum(y.astype(int), m - 2); f = (y - i)[..., None]; row = np.arange(n)[:, None]; X = X[row, i] * (1 - f) + X[row, i + 1] * f
    grown = (t[None] * size[:, None])
    for many, pull, start in ((c.get("locks", 420), c.get("clump", .42), 5.0), (c.get("locks", 420) * 9, .38, 2.5)):
        F = np.concatenate([X[:, 0] * 1.1, X[:, m // 2] * .8, X[:, -1] * .6], 1); some = r.choice(n, min(many, n), replace=False); lock = cKDTree(F[some]).query(F)[1]; C = np.zeros((len(some), m, 3)); np.add.at(C, lock, X); C /= np.maximum(np.bincount(lock, minlength=len(some)), 1)[:, None, None]
        k = pull * (.35 + 1.1 * r.random(len(some)))[lock][:, None] * step(0, 1, grown / (start * 2.6)); X = X + (C[lock] - X) * np.clip(k, 0, .92)[..., None]
        X = X + (r.normal(size=(len(some), 1, 3)) * .16 * c.get("mess", 1.0))[lock] * step(1, 12, grown)[..., None]
    stray = r.random(n) < .03; amp = np.where(stray, .24, .05) * c.get("frizz", 1.0) * (.4 + r.random(n)); a, b = r.random((2, n, 1, 3)) * 6.28; k1, k2 = 3 + 5 * r.random((2, n, 1, 3))
    X = X + (np.sin(t[None, :, None] * k1 + a) - np.sin(a) + .35 * np.sin(t[None, :, None] * k2 * 2 + b) - .35 * np.sin(b)) * (amp[:, None] * step(.3, 6, grown))[..., None]; out = unit(X - np.array([0, 4.0, -1.0])); X = X + out * (np.where(stray, .14 * r.random(n), 0)[:, None] * step(1, 8, grown))[..., None]
    return X


def plaited(c, head, D, r):
    """Box braids: the scalp in small squares, from each one braid of three ropes that cross over and under one another, laid beside its neighbours."""
    s_, m = c["plait"], c["m"]; tri, share, q, n = on_scalp(head, r, 9000); pick = []  # the first two rows run along the parting
    for z in np.arange(q[np.abs(q[:, 0]) < 1.5][:, 2].max() - .4, -5.5, -s_["apart"]):
        for side in (1, -1):
            pick.append(int(np.argmin(np.where(q[:, 1] > 6, np.abs(q[:, 0] - side * s_["apart"] * .32) * 2 + np.abs(q[:, 2] - z), 99))))
    far = np.linalg.norm(q[:, None] - q[pick][None], axis=2).min(1)
    while far.max() > s_["apart"]:
        ok = np.flatnonzero(far > s_["apart"]); pick.append(int(ok[far[ok].argmin()])); far = np.minimum(far, np.linalg.norm(q - q[pick[-1]], axis=1))
    q0 = q[pick]; S = drawn(c["src"], 48); own = smooth_field(S[::3, 0], ground(head, S[::3, 0])[2] - S[::3, 0], S[:, 0], 40); S = S + own[:, None]; S = closed(S); g = lambda p: np.concatenate([p, np.sign(p[:, :1]) * 6 * (p[:, 1:2] > 7)], 1); d, j = cKDTree(g(S[:, 0])).query(g(q0), k=8); O = S - S[:, :1]; same = np.exp(-(np.linalg.norm(O[j][:, :, 16] - O[j[:, 0]][:, None, 16], axis=2) / 2.5) ** 2); C = q0[:, None] + (O[j] * same[..., None, None]).sum(1) / same.sum(1)[:, None, None]; wide = s_["round_"] * 2.5
    for _ in range(130):  # a braid more wherever the scalp still shows
        far, i = cKDTree(C.reshape(-1, 3)).query(q); bare = np.where((q[:, 1] > 1) & (q[:, 2] < 6), far, 0); k = int(bare.argmax())
        if bare[k] < s_["round_"] * 2.7:
            break
        i = int(cKDTree(C[:, 0]).query(q[k])[1]); C = np.concatenate([C, (q[k] + (C[i] - C[i, 0]))[None]]); q0 = np.concatenate([q0, q[k][None]])
    low = C[..., 1] < c["hem"] + r.normal(size=(len(C), 1)) * .8
    if "trim" in c:  # those over the forehead end above the brows
        low |= (C[..., 1] < c["trim"] + r.normal(size=(len(C), 1)) * .25) & (C[..., 2] > 5.5) & (np.abs(C[..., 0]) < 6.4)
    C = above(C, low, 48); C = clear(D, LOW, CELL, C, wide * .55, 20)
    for _ in range(40):  # none lies in another
        P = C[:, 3:].reshape(-1, 3); who = np.repeat(np.arange(len(C)), 45); pair = cKDTree(P).query_pairs(wide, output_type="ndarray"); pair = pair[who[pair[:, 0]] != who[pair[:, 1]]]
        if not len(pair):
            break
        v = P[pair[:, 0]] - P[pair[:, 1]]; l = np.linalg.norm(v, axis=1, keepdims=True) + 1e-6; mv = np.zeros_like(P); w = np.zeros(len(P)); push = v / l * (wide - l) * .5; np.add.at(mv, pair[:, 0], push); np.add.at(mv, pair[:, 1], -push); np.add.at(w, pair.reshape(-1), 1); C[:, 3:] += (mv / np.maximum(w, 1)[:, None]).reshape(len(C), 45, 3)
        C[:, 2:-1] = C[:, 2:-1] * .7 + (C[:, 1:-2] + C[:, 3:]) * .15; C = clear(D, LOW, CELL, C, wide * .5, 2)
    C, L = lay_out(C.reshape(-1, 3), np.arange(0, len(C) * 48 + 1, 48), np.arange(len(C)), m, np.full(len(C), 1e9)); T = unit(np.gradient(C, axis=1)); out = unit(C - np.array([0, 3.0, -1.0])); A = unit(np.cross(T, out)); B = np.cross(A, T); s = L[:, None] * np.linspace(0, 1, m)[None]
    ang = s / s_["pitch"] * 2 * np.pi + r.random((len(C), 1)) * 6.28; size = s_["round_"] * (.92 + .16 * r.random((len(C), 1))) * step(0, 1.0, s) * (1 - .45 * step(.80, 1.0, s / L[:, None])); X, own_root = [], []
    for k in range(3):
        a = ang + k * 2 * np.pi / 3; mid = C + A * (np.sin(a) * size)[..., None] + B * (np.sin(2 * a) * size * .50)[..., None]
        for h in range(s_["hairs"]):
            u = 2 * np.pi * (h + r.random((len(C), 1))) / s_["hairs"] + a * .35; e = (.72 + .33 * r.random((len(C), 1))) * size * .62; at = q0 + (T[:, 2] * 0 + A[:, 4] * r.normal(size=(len(C), 1)) + T[:, 4] * r.normal(size=(len(C), 1))) * s_["apart"] * .30
            _, _, g, _ = ground(head, at); X.append(mid + A * (np.cos(u) * e)[..., None] + B * (np.sin(u) * e * .9)[..., None] + (g - q0)[:, None] * np.exp(-(s / .95) ** 1.5)[..., None])
    X = np.concatenate(X); tri, share, on, n = ground(head, X[:, 0]); print("braids", len(C)); return X, tri, share, n


def lonely(X, fine=.40, cell=.45):
    """For each point of each strand how many others run close by (about)."""
    from scipy.ndimage import uniform_filter
    n = np.maximum(1, int(np.ceil(np.percentile(np.linalg.norm(np.diff(X, axis=1), axis=2), 90) / fine))); f = np.arange(n) / n; P = (X[:, :-1, None] * (1 - f)[None, None, :, None] + X[:, 1:, None] * f[None, None, :, None]).reshape(-1, 3); low = X.reshape(-1, 3).min(0) - 1; size = ((X.reshape(-1, 3).max(0) + 1 - low) / cell).astype(int) + 2
    at = lambda p: np.ravel_multi_index(tuple(((p - low) / cell).astype(int).T), size); step_ = np.repeat(np.linalg.norm(np.diff(X, axis=1), axis=2).reshape(-1) / n, n); V = np.bincount(at(P), step_, minlength=int(np.prod(size))).reshape(size); return uniform_filter(V, 3)[tuple(np.moveaxis(((X - low) / cell).astype(int), -1, 0))] * 27 / (3 * cell)


def tamed(X, r, loose, ears=False):
    """Leaves out hairs that run by themselves: all before the face, most of those that stand off the head. loose: the part of these that may stay."""
    many = lonely(X); x, y, z = np.moveaxis(X, -1, 0); face = (z > 2.5) & (np.abs(x) < 8.2) & (y < 8.8) & (y > -9.5); t = np.arange(X.shape[1])[None] / X.shape[1]; alone = (many < 5) & (t > .06); size = np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1)
    before = (face & (many < 9) & (t > .06)).any(1) & (size > 2.5); off = alone.mean(1) > .14; eye = ((z > 7.6) & (np.abs(x) > 1.2) & (np.abs(x) < 5.0) & (y > 2.0) & (y < 4.9)).any(1); shell = ((np.abs(x) > 6.6) & (y < 3.5) & (y > -2.6) & (z > -1.3) & (z < 1.0)).any(1) & (size > 2.5) & ears; return ~before & ~eye & ~shell & (~off | (r.random(len(X)) < loose))  # and none hangs over an eye


def flung(X, room=.6, much=.12, cell=9.0):
    """Hairs that fly over all the others in a lock of their own: how far each point lies from the middle of the head, against its direction's own hair."""
    from scipy.ndimage import maximum_filter, uniform_filter
    v = X - np.array([0, 5.5, -1.0]); d = np.linalg.norm(v, axis=2); a = (np.degrees(np.arctan2(v[..., 0], v[..., 2])) + 180) / cell; b = np.degrees(np.arccos(np.clip(v[..., 1] / np.maximum(d, 1e-6), -1, 1))) / cell; size = (int(360 / cell) + 1, int(180 / cell) + 1); at = np.minimum(a.astype(int), size[0] - 1) * size[1] + np.minimum(b.astype(int), size[1] - 1)
    f, g = at.reshape(-1), d.reshape(-1); o = np.lexsort((g, f)); f, g = f[o], g[o]; n = np.bincount(f, minlength=size[0] * size[1]); start = np.concatenate([[0], np.cumsum(n)[:-1]]); top = np.where(n > 0, g[np.minimum(start + (n * .95).astype(int), len(g) - 1)], 0).reshape(size); top = uniform_filter(np.where(top > 0, top, maximum_filter(top, 3)), 3, mode=("wrap", "nearest"))
    return (d > top.reshape(-1)[at] + room).mean(1) > much


def tucked(X, r):
    """Hair combed back goes over the ear and down behind it, not through its shell."""
    x, y, z = np.moveaxis(X, -1, 0); size = np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1); k = ((np.abs(x) > 6.4) & (y < 3.6) & (y > -2.8) & (z > -1.5) & (z < 1.1)).any(1) & (size > 2.5); P = X[k]; u = r.random((int(k.sum()), 1))
    low = (P[..., 1] < 3.9) & (P[..., 2] > -2.0) & (np.arange(P.shape[1]) > 0)[None]; P[..., 2] = np.where(low, -2.0 - .7 * u, P[..., 2]); P[..., 0] = np.where(low, np.sign(P[..., 0]) * np.minimum(np.abs(P[..., 0]), 7.1), P[..., 0])
    over = (P[..., 2] > -1.9) & (P[..., 2] < 1.3) & (np.arange(P.shape[1]) > 0)[None]; P[..., 1] = np.where(over, np.maximum(P[..., 1], 4.0 + .5 * u), P[..., 1])
    for _ in range(5):
        P[:, 1:-1] = P[:, 1:-1] * .5 + (P[:, :-2] + P[:, 2:]) * .25
    X[k] = P; return X


def unkinked(X, most):
    """Takes corners out of hairs: where one piece turns from the last by more than so many degrees its point moves towards the middle of its neighbours."""
    limit = np.cos(np.radians(most))
    for _ in range(24):
        T = unit(np.diff(X, axis=1)); bad = (T[:, 1:] * T[:, :-1]).sum(2) < limit; bad[:, 0] = False
        if not bad.any():
            break
        X[:, 1:-1] += np.where(bad[..., None], .6, 0) * ((X[:, :-2] + X[:, 2:]) / 2 - X[:, 1:-1])
    return X


def coiled(X, r, wide, turn):
    """Winds the hair of each lock round the way it falls: ringlets, looser at the root."""
    n, m = X.shape[:2]; F = np.concatenate([X[:, 0] * 1.1, X[:, m // 2] * .8, X[:, -1] * .6], 1); some = r.choice(n, 700, replace=False); lock = cKDTree(F[some]).query(F)[1]; s = np.concatenate([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=2), 1)], 1); T = unit(np.gradient(X, axis=1)); up = np.array([.31, .2, .93]); A = unit(np.cross(T, up)); B = np.cross(T, A)
    a = (s / (turn * (.8 + .45 * r.random(700))[lock][:, None]) + r.random(700)[lock][:, None] + .10 * r.normal(size=(n, 1))) * 2 * np.pi * np.where(r.random(700) < .5, 1, -1)[lock][:, None]; w = wide * (.7 + .6 * r.random(700))[lock][:, None] * (.8 + .4 * r.random((n, 1))) * step(1.5, 8, s); C = np.zeros((700, m, 3)); np.add.at(C, lock, X); C /= np.maximum(np.bincount(lock, minlength=700), 1)[:, None, None]; X = X + (C[lock] - X) * (.30 * step(3, 14, s))[..., None]
    return X + (A * np.cos(a)[..., None] + B * np.sin(a)[..., None]) * w[..., None]


def closed(X):
    """Loose hair that all went forward over the shoulders leaves the back open: what hangs behind is spread until its halves meet."""
    X = X.copy(); heights = np.arange(-8, -60, -1.5); gap = np.zeros(len(heights)); far = np.ones(len(heights)) * 9.0; P = X.reshape(-1, 3); behind = P[:, 2] < -3.5
    for i, y in enumerate(heights):
        s = behind & (np.abs(P[:, 1] - y) < 1.2); x = P[s, 0]
        if (x > 0).sum() > 60 and (x < 0).sum() > 60:
            gap[i] = max(min(np.percentile(x[x > 0], 4), 6), 0) if np.percentile(x[x > 0], 4) > .5 or np.percentile(-x[x < 0], 4) > .5 else 0; far[i] = np.percentile(np.abs(x), 97); gap[i] = max(gap[i], min(np.percentile(-x[x < 0], 4), 6) if gap[i] else 0)
        elif i:
            gap[i], far[i] = gap[i - 1], far[i - 1]
    gap = np.convolve(np.pad(gap, 3, mode="edge"), np.ones(7) / 7, "valid"); far = np.convolve(np.pad(far, 3, mode="edge"), np.ones(7) / 7, "valid")
    if gap.max() < .5:
        return X
    g = np.interp(-X[..., 1], -heights, gap) * step(-6, -13, X[..., 1]) * step(-2.0, -4.5, X[..., 2]); w = np.maximum(np.interp(-X[..., 1], -heights, far), g + 1); a = np.abs(X[..., 0])
    X[..., 0] = np.sign(X[..., 0]) * np.where(a < w, np.maximum(a - g, 0) * w / (w - g), a); print("back closed", gap.max().round(1)); return X


def cover(X, Q, width=.0145, cell=.028):
    """How many times over the hair hides the skin at the places Q: strands laid out on a globe round the head, their width times their length against the ground."""
    from scipy.ndimage import gaussian_filter
    c = np.array([0, 4.0, -1.0]); f = np.arange(6) / 6; P = (X[:, :-1, None] * (1 - f)[None, None, :, None] + X[:, 1:, None] * f[None, None, :, None]).reshape(-1, 3); W = np.repeat(np.linalg.norm(np.diff(X, axis=1), axis=2).reshape(-1) / 6, 6) * width
    def at(p):
        d = p - c; l = np.linalg.norm(d, axis=1); return np.arctan2(d[:, 2], d[:, 1]), np.arcsin(np.clip(d[:, 0] / l, -1, 1)), l
    a, b, l = at(P); na, nb = int(2 * np.pi / cell) + 1, int(np.pi / cell) + 1; ij = lambda a, b: (np.clip(((a + np.pi) / cell).astype(int), 0, na - 1), np.clip(((b + np.pi / 2) / cell).astype(int), 0, nb - 1)); H = np.zeros((na, nb)); near = l < 14.5; np.add.at(H, ij(a[near], b[near]), W[near] / l[near] ** 2)
    H = gaussian_filter(H, .8, mode=("wrap", "nearest")) / (cell * cell * np.maximum(np.cos(-np.pi / 2 + (np.arange(nb) + .5) * cell), .05))[None]; a, b, _ = at(Q); return H[ij(a, b)]


def salon_cut(c, head, r):
    """(strands, m, 3) with the triangle, shares and normal of each root; a fringe from another cut can take the front's place."""
    m = c["m"]; tri, share, q, n = on_scalp(head, r, c["count"], "trim" in c); S = drawn(c["src"], m); own = smooth_field(S[::3, 0], (ground(head, S[::3, 0])[2] - S[::3, 0]), S[:, 0], 40); own_ = own[:, None]; X = q[:, None] + between(S + own_, q, r)
    if c.get("front"):
        B = drawn(c["front"], m); own = smooth_field(B[::3, 0], (ground(head, B[::3, 0])[2] - B[::3, 0]), B[:, 0], 40); B = B + own[:, None]; e = B[:, -1]; falls = (e[:, 2] > 5.5) & (e[:, 1] > 1.5) & (np.abs(e[:, 0]) < 7.2) & (B[:, 0, 2] > 1.5); F = B[falls]; d, j = cKDTree(B[:, 0]).query(q, k=9); mine = r.random(len(q)) < step(.35, .85, falls[j].mean(1)) * step(5.6, 2.6, np.abs(q[:, 0]) + .35 * r.normal(size=len(q)))
        if mine.any():
            X[mine] = q[mine][:, None] + between(F, q[mine], r)
    # where hair parts or leaves the line, little hair lies over the skin: more grows there
    many = int(c["count"] * (.34 if c["kind"] == "short" else .22)); T2, B2, Q2, N2 = on_scalp(head, r, many * 7, "trim" in c); thin = np.clip(1.15 - cover(X, Q2), 0, 1) ** 1.3 + 1e-6; k = r.choice(len(Q2), many, replace=False, p=thin / thin.sum()); X = np.concatenate([X, Q2[k][:, None] + between(S + own_, Q2[k], r)]); tri, share, q, n = np.concatenate([tri, T2[k]]), np.concatenate([share, B2[k]]), np.concatenate([q, Q2[k]]), np.concatenate([n, N2[k]])
    if c["kind"] == "fall":
        X = closed(X)
    # no single hairs across the eyes, and what sweeps over the forehead is dense
    x, y, z = np.moveaxis(X, -1, 0); on = (z > 7.8) & (np.abs(x) < 5.6) & (y < 6.5) & (y > -9); eyes = np.zeros(len(X), bool); i_, j_ = np.nonzero(on)
    if len(i_):  # alone: few others run beside it there
        P_ = X[i_, j_]; near_ = cKDTree(P_).query_ball_point(P_, .45, return_length=True); eyes[i_[near_ < 14]] = True
    front = ((z > 6.5) & (np.abs(x) < 6) & (y < 9.3)).any(1) & ~eyes; more = r.choice(np.flatnonzero(front), int(front.sum() * (1.3 if "trim" in c else .7))) if front.sum() > 200 else np.zeros(0, int); shift = r.normal(size=(len(more), 1, 3)) * .11; shift -= n[more][:, None] * (shift * n[more][:, None]).sum(2, keepdims=True)
    X, tri, share, q, n = (np.concatenate([v[~eyes], w]) for v, w in ((X, X[more] + shift), (tri, tri[more]), (share, share[more]), (q, q[more] + shift[:, 0]), (n, n[more])))
    if c.get("burn"):  # hair drawn back takes none from before the ear: there it is short and points down
        rough = q[:, 1] + .45 * np.sin(q[:, 2] * 5.1) + .35 * r.normal(size=len(q)); k = np.flatnonzero((rough < 3.3) & (q[:, 2] > -1.2)); gone = np.zeros(len(q), bool); gone[k] = (q[k, 2] < .3) | (r.random(len(k)) < c.get("thin", .25)); way = np.array([0, -1.0, -.30]) + r.normal(size=(len(k), 3)) * .16; way = unit(way - n[k] * ((way * n[k]).sum(1, keepdims=True) - .16)); s = np.linspace(0, 1, m)[None, :, None] * (.35 + .45 * r.random((len(k), 1, 1))) * np.clip((q[k, 1] - .3) / 2.0, .35, 1)[:, None, None]; X[k] = q[k][:, None] + way[:, None] * s; burnt = k; short_ = X[k].copy()
    if "trim" in c:  # a fringe lies in thin locks close together, the skin does not show in stripes
        c = dict(dict(clump=.24, locks=900), **c)
    X = styled(X, r, c)
    if "trim" not in c:
        X = short_front(X, q, n, r)
    if c["kind"] in ("fall", "tie"):
        X = ends(X, r, c)
    if c.get("burn"):  # before a fringe is cut, which adds hairs
        X[burnt] = short_; X, tri, share, q, n = (v[~gone] for v in (X, tri, share, q, n))
    if "trim" in c:
        X, tri, share, q, n = fringed(X, tri, share, q, n, c, r)
        # behind its roots, where it and the rest part, the crown stays covered
        T2, B2, Q2, N2 = on_scalp(head, r, 60000, True); thin = np.clip(1.5 - cover(X, Q2), 0, 1.5) * step(6.5, 8.5, Q2[:, 1]) * step(4.5, 2.5, Q2[:, 2]) + 1e-9; many = int(min(6000, (thin > .3).mean() * 60000 * .5)); k = r.choice(len(Q2), many, replace=False, p=thin / thin.sum())
        if many > 40:
            Y = Q2[k][:, None] + between(S + own_, Q2[k], r); X, tri, share, q, n = (np.concatenate(v) for v in ((X, Y), (tri, T2[k]), (share, B2[k]), (q, Q2[k]), (n, N2[k])))
        print("crown filled with", many)
    if c.get("coil"):
        X = coiled(X, r, *c["coil"])
    if c["clip"]:
        limit = shorn(head, q, c)[0] * (.9 + .2 * r.random(len(q))); size = np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1); ok = limit > min(1.1, .5 * c.get("cap", 9)); y = np.linspace(0, 1, m)[None] * np.minimum(limit / size, 1)[:, None] * (m - 1); i = np.minimum(y.astype(int), m - 2); f = (y - i)[..., None]; row = np.arange(len(X))[:, None]; X = (X[row, i] * (1 - f) + X[row, i + 1] * f)[ok]; tri, share, n = tri[ok], share[ok], n[ok]
    if c["kind"] == "short":
        X, tri, share, n = (np.concatenate(v) for v in zip((X, tri, share, n), under(head, X, np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1), c, r, c["under"])))
    return X, tri, share, n


def baby(head, X, r, many, m):
    """The fine short hairs of the hairline, so that hair does not start at a line."""
    tri, share, q, n = on_scalp(head, r, many * 30); d = line(q); g = step(-.5, .5, d); ok = np.flatnonzero((d < .45) & (q[:, 2] > 0) & (r.random(len(q)) < .75))[:many]; tri, share, q, n = tri[ok], share[ok], q[ok], n[ok]; long = np.linalg.norm(X[:, -1] - X[:, 0], axis=1) > 2; k = max(1, m // 6); way = unit(X[long, k] - X[long, 0]); way = unit(smooth_field(X[long, 0], way, q, 40, 1.5)); way = unit(way + r.normal(size=way.shape) * .36); way = unit(way - (way * n).sum(1, keepdims=True) * n * .85); size = (.30 + 1.7 * r.random(len(q)) ** 2.0) * (.4 + .8 * g[ok]); s = np.linspace(0, 1, m)[None, :, None] * size[:, None, None]
    side = np.cross(way, n) * (r.normal(size=(len(q), 1)) * .20); return q[:, None] + way[:, None] * s + side[:, None] * s * s + n[:, None] * (np.minimum(s * .4, .10 + s * .10) - s * s / 19), tri, share, n


def pulled(head, X, r, many, m):
    """The hair between braids, drawn flat over the scalp into the nearest one."""
    tri, share, q, n = on_scalp(head, r, many); P = X[::3, 1:m // 6]; row, col = np.divmod(cKDTree(P.reshape(-1, 3)).query(q + n * .1)[1], P.shape[1]); on = P[row, np.minimum(col + r.integers(2, 6, len(q)), P.shape[1] - 1)]; ok = np.linalg.norm(on - q, axis=1) < 2.6; tri, share, q, n, on = (v[ok] for v in (tri, share, q, n, on))
    t = np.linspace(0, 1, m)[None, :, None]; C = np.array([0, 4.5, -.5]); L = q[:, None] * (1 - t) + on[:, None] * t; a, b = np.linalg.norm(q - C, axis=1)[:, None, None], np.linalg.norm(on - C, axis=1)[:, None, None]; side = np.cross(on - q, n)[:, None] * (r.normal(size=(len(q), 1, 1)) * .10) * t * (1 - t) * 4
    U = L - C + side; U /= np.linalg.norm(U, axis=2, keepdims=True); return C + U * (a * (1 - t) + b * t + .10 * np.sin(np.pi * np.minimum(t * 2, 1) / 2)), tri, share, n


def eased(X):
    """What is taken out of the skin point by point leaves kinks in short hairs: a hair bends evenly."""
    L = np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1)
    for limit, rounds in ((9, 3), (5, 8), (2.5, 14)):
        k = L < limit; P = X[k]
        for _ in range(rounds):
            P[:, 1:-1] = P[:, 1:-1] * .5 + (P[:, :-2] + P[:, 2:]) * .25; P[:, -1] = P[:, -1] * .7 + (2 * P[:, -2] - P[:, -3]) * .3
        X[k] = P
    return X


def build(name, head, D):
    c = dict(BASE, **SOURCES[name]); r = np.random.default_rng(5); yaw, cost, k = 0, 0, 1
    if c.get("plait"):
        X, tri, share, n = plaited(c, head, D, r); X, tri, share, n = (np.concatenate(v) for v in zip((X, tri, share, n), pulled(head, X, r, 5200, c["m"]))); below = baby(head, X, r, 500, c["m"]); X, tri, share, n = (np.concatenate(v) for v in zip((X, tri, share, n), below))
    elif c["src"].startswith(("usc/", "own/")):
        X, tri, share, n = salon_cut(c, head, r); below = baby(head, X, r, 900, c["m"]) if c.get("cap", 9) > 1 else None
        if below:
            X, tri, share, n = (np.concatenate(v) for v in zip((X, tri, share, n), below))
        if "hem" in c:
            X = above(X, X[..., 1] < c["hem"] + (r.random(len(X))[:, None] - .35) * 2.2, c["m"])
        if c.get("tidy"):  # the nape's own hair ends where the rest does
            e = X[(X[:, 0, 1] > 5) & (X[:, -1, 2] < -3)][:, -1, 1]; low = np.median(e); back = (X[:, 0, 1] < 3.5) & (X[:, 0, 2] < .5); X[back] = above(X[back], X[back][..., 1] < low + (r.random((int(back.sum()), 1)) - .2) * 1.3, c["m"])
        if name.startswith("bob"):  # the longest front locks end beside the jaw, not across the neck
            u = r.random((len(X), 2)); X = above(X, (X[..., 2] > -.5) & (X[..., 1] < -5) & ((np.abs(X[..., 0]) < 6.1 + 1.1 * u[:, :1]) | (X[..., 1] < -7.2 - 1.6 * u[:, 1:])), c["m"])
        if "nape" in c:
            X = above(X, X[..., 1] < c["nape"] + (r.random(len(X))[:, None] - .5) * 1.2, c["m"])
        if c.get("trim"):
            X = above_eyes(X, c, r)
        if c["kind"] == "fall":
            X = flat_roots(D, LOW, X); low_ = (X[:, 0, 1] < 2.6) & (X[:, 0, 2] < -1); X[low_] = held_in(D, LOW, CELL, X[low_], .60)
        if c.get("burn") and c["kind"] != "short":
            X = tucked(X, r)
        if c.get("flat"):
            X = laid(D, LOW, CELL, X, c["flat"], np.zeros((0, 0)))
        X = unkinked(eased(clear(D, LOW, CELL, X, .10, 14)), c.get("bend", 16 if c["m"] < 34 else 34)); stays = tamed(X, r, .0 if c["kind"] == "fall" else .05, bool(c.get("burn"))); stays &= ~flung(X) if c.get("calm") else True; X, tri, share, n = X[stays], tri[stays], share[stays], n[stays]; print(name, "left out", int((~stays).sum()))
    else:
        X, tri, share, n, yaw, cost, k = scanned(name, c, head, D, r)
    stored(name, c, X, n, head, D, r, "facing %s miss %.2f scale %.3f" % (yaw, cost, k))


def bundled(X, g, r):
    """The middle paths of g bundles of strands that run together, and the five each strand lies nearest to, with how far."""
    m = X.shape[1]; at = [0, int(m * .3), int(m * .6), m - 1]; f = np.concatenate([X[:, 0] * 1.3, X[:, at[1]] * .7, X[:, at[2]] * .6, X[:, at[3]] * .5], 1)
    t20 = np.linspace(0, 1, K); idx = t20 * (m - 1); i0 = np.minimum(idx.astype(int), m - 2); fr = (idx - i0)[None, :, None]; X20 = X[:, i0] * (1 - fr) + X[:, i0 + 1] * fr
    some = r.choice(len(X), min(14000, len(X)), replace=False); mid, _ = kmeans2(f[some], g, iter=12, minit="points", seed=4); d, tie = cKDTree(mid).query(f, k=5)
    near = np.exp(-(d[:, 0] / (np.median(d[:, 0]) * 1.2)) ** 2) + 1e-4; Q = np.zeros((g, K, 3)); W = np.zeros(g); np.add.at(Q, tie[:, 0], X20 * near[:, None, None]); np.add.at(W, tie[:, 0], near)
    lost = W < 1e-3; Q = Q / np.maximum(W, 1e-9)[:, None, None]
    if lost.any():
        Q[lost] = X20[some[cKDTree(f[some]).query(mid[lost])[1]]]
    return Q, d, tie, int(lost.sum())


def stored(name, c, X, n, head, D, r, note="", own=None, short=0, **more):
    """Ties strands to guides of their own and writes the cut. own: a tag a strand and how many guides each tag has ((tags, {tag: guides})), for locks that must not mix with the rest. short: up to this length a hair is told from the guide beside its root: among long ones its few millimetres would drown in the rounding."""
    far = {}  # from afar the hair is one skin
    for level, faces, lock in ((2, 900, 7.0), (3, 170, 13.0)):
        hp, ht, hu = hair_hull.hull(X, D, LOW, CELL, faces, lock, np.random.default_rng(level)); tied = bh.ties(head, bh.anchors(head), hp); far.update({"hull_%d" % level: hp.astype("f4"), "hull_index_%d" % level: ht.astype("u4"), "hull_uv_%d" % level: hu.astype("f4"), "hull_tie_%d" % level: tied["tie"], "hull_share_%d" % level: tied["tie_share"]})
    # guides: the middle paths of bundles that run together
    m = c["m"]; g = G
    if own is None:
        Q, d, tie, lost = bundled(X, g, r)
    else:
        tag, share_ = own; Q, d, tie, lost = np.zeros((0, K, 3)), np.zeros((len(X), 5)), np.zeros((len(X), 5), int), 0; rest = g - sum(v for v in share_.values() if v)
        for t, many in share_.items():
            i = np.flatnonzero(tag == t); q, d_, tie_, l_ = bundled(X[i], many or rest, r); d[i], tie[i] = d_, tie_ + len(Q); Q = np.concatenate([Q, q]); lost += l_
    # a guide is smooth: curls belong to the strands
    for _ in range(6 if m > 24 else 2):
        Q[:, 1:-1] = Q[:, 1:-1] * .5 + (Q[:, :-2] + Q[:, 2:]) * .25
    gt, gs, gp, gn = ground(head, Q[:, 0]); Q = Q + (gp - Q[:, 0])[:, None] * np.exp(-np.arange(K) * .6)[None, :, None]; Q = clear(D, LOW, CELL, Q, .12, 14)
    w = np.maximum(1 - d[:, :4] / d[:, 4:], 1e-3) ** 1.5 / (d[:, :4] + .4); w /= w.sum(1, keepdims=True); tie = tie[:, :4]
    base = (Q[tie] * w[..., None, None]).sum(1); LG = np.linalg.norm(np.diff(Q, axis=1), axis=2).sum(1); LS = np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1)
    # a strand ends where its own length says, not where the guides do
    reach = np.clip(LS / np.maximum((LG[tie] * w).sum(1), 1e-6), .05, 1) if c["clip"] is None and m < 24 else np.ones(len(X))
    few = np.flatnonzero(LS < short)
    if len(few):
        tie[few] = cKDTree(Q[:, 0]).query(X[few, 0])[1][:, None]; w[few] = [1, 0, 0, 0]; base[few] = Q[tie[few, 0]]; reach[few] = 2 / 255
    h = np.linspace(0, 1, m)[None] * reach[:, None]; y = h * (K - 1); i = np.clip(y.astype(int), 0, K - 2); e = (y - i)[..., None]; row = np.arange(len(X))[:, None]
    full = np.concatenate([2 * base[:, :1] - base[:, 1:2], base, 2 * base[:, -1:] - base[:, -2:-1]], 1); a, b, cc, dd = (full[row, i + k_] for k_ in range(4)); q2, q3 = 2 * a - 5 * b + 4 * cc - dd, 3 * b - a - 3 * cc + dd
    B = .5 * (2 * b + (cc - a) * e + q2 * e * e + q3 * e ** 3)
    off = X - B; print(name, note, "strands", len(X), "beside", np.abs(off).max().round(1), np.percentile(np.linalg.norm(off, axis=2), [50, 95]).round(2), "length", np.percentile(LS, [5, 50, 95]).round(1), "lost", lost)
    deep = covered(head, X)[:, m // 3:].mean(1); deep = 1 - np.exp(-deep / np.percentile(deep, 60) * .8)
    big = np.maximum(np.abs(off).max(2), .02); a8 = np.clip(np.ceil(np.log2(big / .02) * 20), 0, 255); unit8 = np.clip(np.round(off / (.02 * 2 ** (a8 / 20))[..., None] * 127) + 128, 1, 255)
    order = r.permutation(len(X)); hue = r.random(g)[tie[:, 0]]; edge = np.where(X[:, 0, 2] > 0, .20 + .80 * step(-.25, 1.15, line(X[:, 0])), np.clip(bh.growth(X[:, 0]) * 1.4, .25, 1))
    shape = np.concatenate([unit8, a8[..., None]], 2).astype("u1")[order]; seeds = np.stack([r.random(len(X)), hue, r.random(len(X)), reach], 1)[order]; big_seed = np.stack([hue, hue, deep, edge], 1)[order]
    sets = [Q]; names = ["base"]; v = np.zeros(3); fat = Q.copy()
    for i_ in range(g):
        for j_ in range(1, K):
            wd = bh.away(D, LOW, CELL, Q[i_, j_], v); fat[i_, j_] += v * np.clip(wd, 0, 3.0) * .55
    sets.append(fat); names.append("full")
    if c.get("fringe"):
        sets.append(let_down(head, D, Q)); names.append("fringe")
    qq = np.stack(sets); i2 = lambda v_, s_: np.clip(np.round(v_ * s_), -32767, 32767).astype("i2")
    style = dict(name=c.get("name", name), kind=c["kind"], clump=0, wave=0, wave_step=10, curl=0, curl_step=3.2, frizz=0, points=m if m <= 20 else max(20, round(m * .7)), bends=c.get("bends", 4 if m <= 6 else min(m, 11) if c["kind"] == "short" else 19 if m <= 20 else 20 if m < 34 else 24), share=1.0, taper=0, width=c["width"], firm=c["firm"], body=1.5, spread=6, bind=0, drift=0)
    game = pack_strands(tie[order], w[order], n[order], seeds, big_seed)
    f = os.path.join(bh.OUT, name + ".people"); size = pack.write(f + ".new", dict(**far, strands_game=game, guides=i2(qq, 500), group=np.full((len(qq), g), 2, "u1"), **bh.ties(head, bh.anchors(head), Q), guide_point=gt.astype("u4"), guide_share=gs.astype("f4"),
        strand_guide=tie[order].astype("u2"), strand_share=np.round(w[order] * 65535).astype("u2"), strand_seed=np.round(seeds * 255).astype("u1"), big_seed=np.round(big_seed * 255).astype("u1"), strand_normal=np.round(n[order] * 127).astype("i1"), shape=shape),
        step=.002, sets=names, tail_from=0, style=style, cut=name, strands=len(X), shape_points=m, **{"class": "hair"}, **more); os.replace(f + ".new", f)
    print(name, size)


def let_down(head, D, Q):
    """The guides that grow at the forehead, laid over it down to the brows."""
    out = Q.copy(); front = head.middle[(head.middle[:, 2] > 5) & (head.middle[:, 1] < 7)]; r = np.random.default_rng(8)
    x, y, z = Q[:, 0].T; pick = np.flatnonzero((z > 2.2) & (np.abs(x) < 4.6 + .25 * (y - 9)) & (y > 7)); t = np.linspace(0, 1, K)[:, None]
    for i in pick:
        a = Q[i, 0]; end = np.array([a[0] * 1.12, 5.3 - .10 * abs(a[0]) + r.normal() * .25, 0]); near = np.argmin((front[:, 0] - end[0]) ** 2 + (front[:, 1] - end[1]) ** 2); lift = .35 + .16 * max(a[1] - 8.5, 0); end[2] = front[near, 2] + lift
        c = np.array([a[0] * 1.08, a[1] + .8, end[2] + .7]); out[i] = a * (1 - t) ** 2 + c * 2 * t * (1 - t) + end * t ** 2
    q = out[pick]; q = clear(D, LOW, CELL, q, .30, 30); out[pick] = q
    return out


def parted(name):
    """Where hair above the forehead goes to either side, in centimetres; above zero is the right of who looks on."""
    h, a = pack.read(os.path.join(bh.OUT, name + ".people")); G = a["guides"][0].astype(float) * h["step"]; r = G[:, 0]; way = (G[:, 5] - r)[:, 0]; top = (r[:, 1] > np.percentile(r[:, 1], 55)) & (r[:, 2] > 0); c = np.linspace(-6, 6, 49)
    return float(c[np.argmin([((way[top] > 0) != (r[top, 0] > x)).mean() for x in c])])


def book():
    """Tells page and game which cuts there are, what can be changed on each, and which file holds it parted at the side or with a fringe. Hair that is drawn back, shorn or curled all round has no parting to move."""
    out = {}
    for k, c in SOURCES.items():
        if "of" not in c:
            out[k] = dict(name=c["name"], volume=True, partings=c["kind"] not in ("tie", "bun") and k not in ("swept", "bangs", "braids", "quiff", "slick_back", "fade", "buzz", "afro", "curls", "curly_top"), **{v: k + "_" + v for v in ("side", "middle", "fringe") if k + "_" + v in SOURCES})
            if "side" in out[k] and parted(out[k]["side"]) > 0:
                out[k]["turned"] = True  # measured on a head parted on the right of the picture: it is the left one that is mirrored
    json.dump(out, open(os.path.join(bh.OUT, "hair.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    head = bh.Head(); D = head.d.astype("f8")
    for k in ([a for a in sys.argv[1:] if a != "-v"] or SOURCES):
        build(k, head, D)
    book()
