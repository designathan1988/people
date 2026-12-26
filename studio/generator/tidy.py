"""Last look at a garment before it is written: points that stick out of the cloth go back, and no skin is hidden that an opening shows."""
import functools
import os

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import pack
import paths
from cloth import adjacency, unit

REF = dict(f=0, m=8, g=6, b=14)


@functools.lru_cache(None)
def skin(k):
    return pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % REF[k]))[1]["points"].astype(float)


def even(fits, ti, tw, index):
    """A point far off the middle of its neighbours is an accident of the simplifying: it returns to them. Only in the cloth itself, not in buttons or collars."""
    t = index.astype(int).reshape(-1, 3); found = 0
    for k, v in fits.items():
        base = (skin(k)[ti.astype(int)] * tw[..., None]).sum(1); p = base + v; _, inv = np.unique(np.round(p * 1e5).astype(int), axis=0, return_inverse=True); inv = inv.reshape(-1); T = inv[t]; m = inv.max() + 1; q = np.zeros((m, 3)); q[inv] = p; A = adjacency(T, m); part = connected_components(A != 0)[1]; main = part == np.bincount(part).argmax()
        size = np.linalg.norm(q[T[:, 0]] - q[T[:, 1]], axis=1).mean(); f = unit(np.cross(q[T[:, 1]] - q[T[:, 0]], q[T[:, 2]] - q[T[:, 0]])); n = np.zeros((m, 3)); np.add.at(n, T.reshape(-1), np.repeat(f, 3, 0)); turned = np.linalg.norm(n, axis=1) < .55 * np.maximum(np.bincount(T.reshape(-1), minlength=m), 1)
        for _ in range(2):  # a hem is folded on purpose: it and what lies beside it stay as they are
            turned = (A @ turned.astype(float)) + turned > 0
        main &= ~turned
        for _ in range(6):
            f = np.cross(q[T[:, 1]] - q[T[:, 0]], q[T[:, 2]] - q[T[:, 0]]); n = np.zeros((m, 3)); np.add.at(n, T.reshape(-1), np.repeat(f, 3, 0)); n = unit(A @ unit(n)); d = A @ q - q; d = n * (d * n).sum(1, keepdims=True); l = np.linalg.norm(d, axis=1)  # only out of the cloth: along it the points lie as the picture wants them
            bad = main & (l > max(.007, .9 * size)) & (l >= .8 * (A != 0).multiply(l[None]).max(1).toarray()[:, 0]); found += int(bad.sum())
            if not bad.any():
                break
            q[bad] += d[bad]
        v += q[inv] - p
    return found


def seen(hides, centre, normal, p, t, reach=.075):
    """Of the faces a garment would hide those stay hidden that cloth covers from straight ahead and from all sides."""
    i = np.flatnonzero(hides); A, B, C = (p[t[:, j]] for j in range(3)); e1, e2 = B - A, C - A; out = hides.copy(); mid = (A + B + C) / 3
    for f in i:
        c, n = centre[f], normal[f]; near = np.linalg.norm(mid - c, axis=1) < reach + .03; a, u, w = A[near], e1[near], e2[near]; s = unit(np.cross(n, [.31, .87, .2])[None])[0]; r = np.cross(n, s); hit = 0; ways = [n] + [unit((n + 1.2 * (np.cos(x) * s + np.sin(x) * r))[None])[0] for x in np.arange(6) * np.pi / 3]
        for d in ways:
            h = np.cross(d, w); det = (u * h).sum(1); ok = np.abs(det) > 1e-14; det = np.where(ok, det, 1); x = c - .004 * n - a; g = (x * h).sum(1) / det; q = np.cross(x, u); z = (q * d).sum(1) / det; l = (q * w).sum(1) / det; hit += bool((ok & (g >= -.01) & (z >= -.01) & (g + z <= 1.01) & (l > 0) & (l < reach * 1.6)).any())
        out[f] = hit >= len(ways) - 1
    return out


@functools.lru_cache(None)
def _net():
    """Which faces of the body touch which, and those no outfit ever shows."""
    import core
    import headfit
    q = headfit.body_quads()[0]; e = np.concatenate([np.c_[np.sort(q[:, [i, (i + 1) % 4]], 1), np.arange(len(q))[:, None]] for i in range(4)]); e = e[np.lexsort((e[:, 1], e[:, 0]))]; same = (e[1:, :2] == e[:-1, :2]).all(1) & (e[1:, 0] != e[1:, 1])
    return q, coo_matrix((np.ones(same.sum()), (e[:-1][same, 2], e[1:][same, 2])), (len(q), len(q))).tocsr(), core.always_clothed()


def doubled(P, t, near=.007, hops=5):
    """Points where cloth lies on cloth (collar, lapel, cuff, hem): thinned out on their own, one layer would come through the other."""
    _, r = np.unique(np.round(P, 6), axis=0, return_inverse=True); r = r.reshape(-1); n = r.max() + 1; q = np.zeros((n, 3)); q[r] = P; e = r[t.astype(int)]; a = np.concatenate([e[:, [0, 1]], e[:, [1, 2]], e[:, [2, 0]]]); g = ((coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), (n, n)).tocsr() + coo_matrix((np.ones(n), (np.arange(n),) * 2), (n, n))) > 0).astype("f4"); g = ((g + g.T) > 0).astype("f4"); far = g
    for _ in range(hops - 1):
        far = ((far @ g) > 0).astype("f4")
    k = cKDTree(q).query_pairs(near, output_type="ndarray"); two = np.asarray(far[k[:, 0], k[:, 1]]).reshape(-1) == 0; out = np.zeros(n, bool); out[k[two].reshape(-1)] = True
    return out[r]


def cuts(q, T):
    """Pairs of faces that pass through each other."""
    A, B, C = (q[T[:, k]] for k in range(3)); c = (A + B + C) / 3; r = np.maximum.reduce([np.linalg.norm(x - c, axis=1) for x in (A, B, C)]); pair = cKDTree(c).query_pairs(np.percentile(r, 99) * 1.6, output_type="ndarray")
    pair = pair[np.linalg.norm(c[pair[:, 0]] - c[pair[:, 1]], axis=1) < r[pair[:, 0]] + r[pair[:, 1]]]; pair = pair[~(T[pair[:, 0]][:, :, None] == T[pair[:, 1]][:, None, :]).any((1, 2))]; hit = np.zeros(len(pair), bool)
    for s in (0, 1):
        f, g = pair[:, s], pair[:, 1 - s]; e1, e2 = B[g] - A[g], C[g] - A[g]
        for a, b in ((0, 1), (1, 2), (2, 0)):
            o = q[T[f, a]]; d = q[T[f, b]] - o; h = np.cross(d, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-16; det = np.where(ok, det, 1); w = o - A[g]; u = (w * h).sum(1) / det; k = np.cross(w, e1); v = (d * k).sum(1) / det; t = (e2 * k).sum(1) / det; hit |= ok & (u > 1e-3) & (v > 1e-3) & (u + v < .999) & (t > 1e-3) & (t < .999)
    return pair[hit]


def untangle(fits, ti, tw, index, two_legs=False, steps=60):
    """Where a crease runs through itself the cloth is drawn smooth, just there, until it no longer does. Collars, hems and the like, laid double on purpose, stay."""
    t = index.astype(int).reshape(-1, 3); before = after = 0
    for k, v in fits.items():
        body = skin(k); base = (body[ti.astype(int)] * tw[..., None]).sum(1); p = base + v; _, inv = np.unique(np.round(p * 1e5).astype(int), axis=0, return_inverse=True); inv = inv.reshape(-1); T = inv[t]; m = inv.max() + 1; q = np.zeros((m, 3)); q[inv] = p; A = adjacency(T, m); two = np.zeros(m, bool); two[inv] = doubled(p, t)
        f = unit(np.cross(q[T[:, 1]] - q[T[:, 0]], q[T[:, 2]] - q[T[:, 0]])); part = connected_components(A != 0)[1]; main = part == np.bincount(part).argmax(); rim = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, c = np.unique(rim, axis=0, return_counts=True); edge = np.zeros(m, bool); edge[u[c == 1].reshape(-1)] = True
        far = cKDTree(q[two & ~edge]).query(q)[0] > .012 if two.any() else np.ones(m, bool); free = main & (far | (two.mean() < .1)) & ~edge
        net = _net()[0]; n = np.zeros_like(body); g = np.cross(body[net[:, 2]] - body[net[:, 0]], body[net[:, 3]] - body[net[:, 1]]); np.add.at(n, net.reshape(-1), np.repeat(g, 4, 0)); n = unit(n); tree = cKDTree(body[np.unique(net)]); of = np.unique(net)
        for i in range(steps):
            pair = cuts(q, T); pair = pair[free[T[pair]].any((1, 2))]
            if two_legs:
                pair = pair[np.sign(q[T[pair[:, 0]]].mean(1)[:, 0]) == np.sign(q[T[pair[:, 1]]].mean(1)[:, 0])]
            before += len(pair) if i == 0 else 0
            if not len(pair):
                break
            bad = np.zeros(m); bad[T[pair].reshape(-1)] = 1; bad = np.clip(A @ np.clip(A @ bad * 3 + bad, 0, 1) * 2 + bad, 0, 1) * free; q += (A @ q - q) * bad[:, None] * .6
            w = np.flatnonzero(bad > 0); d, j = tree.query(q[w]); j = of[j]; low = ((q[w] - body[j]) * n[j]).sum(1); push = np.where((d < .03) & (low < .003), .003 - low, 0); q[w] += n[j] * push[:, None]
        after += len(pair); v += q[inv] - p
    return before, after


def within(x, p, t):
    """How far each point x is shut in by the cloth: 1 deep inside, 0 outside, about a half in the mouth of a sleeve (the winding number)."""
    out = np.zeros(len(x)); A, B, C = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    for i in range(0, len(x), 200):
        y = x[i:i + 200, None]; a, b, c = A[None] - y, B[None] - y, C[None] - y; la, lb, lc = (np.linalg.norm(v, axis=2) for v in (a, b, c)); det = (a * np.cross(b, c)).sum(2); low = la * lb * lc + (a * b).sum(2) * lc + (b * c).sum(2) * la + (c * a).sum(2) * lb; out[i:i + 200] = np.arctan2(det, low).sum(1) / (2 * np.pi)
    return out


def shut_in(hides, p, t, body, margin=.024, least=.66):
    """Skin deep inside a garment with sleeves is seen by nobody, but it comes through the cloth when an arm swings: it is hidden too."""
    from cloth import loops
    q, _, never = _net(); c = body[q].mean(1); n = unit(np.cross(body[q[:, 2]] - body[q[:, 0]], body[q[:, 3]] - body[q[:, 1]])); _, first, inv = np.unique(np.round(p * 2e4).astype(int), axis=0, return_index=True, return_inverse=True); inv = inv.reshape(-1); T = inv[t]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]; P = p[first]; rim = P[np.concatenate([np.array(l) for l in loops(T)])]
    box = (c > P.min(0) - .02).all(1) & (c < P.max(0) + .02).all(1) & ~hides & ~never & (cKDTree(rim).query(c)[0] > margin); i = np.flatnonzero(box); w = within(c[i] - n[i] * .004, P, T); out = hides.copy(); out[i[w > least]] = True; return out


def limbs(places, bones, shares, index, most=.14):
    """A point that follows other bones than its neighbours tears a hole when a limb bends: it learns from them. places: what tells points apart (doubled ones move as one)."""
    n = len(bones); W = np.zeros((n, 53)); np.add.at(W, (np.arange(n)[:, None], bones.astype(int)), shares / 255.0); _, first, inv = np.unique(places, axis=0, return_index=True, return_inverse=True); inv = inv.reshape(-1); w = W[first]; A = adjacency(inv[index.astype(int).reshape(-1, 3)], len(w)); lone = np.asarray((A != 0).sum(1))[:, 0] == 0; found = 0
    for _ in range(40):
        bad = (np.abs(A @ w - w).sum(1) / 2 > most) & ~lone; found += int(bad.sum())
        if not bad.any():
            break
        near = np.clip(A @ bad.astype(float) + bad, 0, 1)[:, None] * .6; w = w * (1 - near) + (A @ w) * near
    o = np.argsort(-w, 1)[:, :4]; v = np.take_along_axis(w, o, 1); v = np.where(v < .02, 0, v); v = np.round(v / v.sum(1, keepdims=True) * 255); v[:, 0] += 255 - v.sum(1); o = np.where(v > 0, o, 0); return o[inv].astype("u1"), v[inv].astype("u1"), found


def places_of(d):
    k = next(x for x in d if x.startswith("fit_")); return np.c_[np.asarray(d[k]).reshape(-1, 3).astype(int), np.asarray(d["tie"]).reshape(-1, 4)[:, 0].astype(int)]


def places(d, step, k):
    b = skin(k); return b, d["fit_" + k].reshape(-1, 3) * step + (b[d["tie"].reshape(-1, 4).astype(int)] * (d["tie_share"].reshape(-1, 4) / 65535.0)[..., None]).sum(1)


def covered(d, step):
    """shut_in on every size: what all of them, or all but one, cover."""
    q = _net()[0]; old = np.unpackbits(d["hides"], bitorder="little")[:len(q)].astype(bool); t = d["index"].astype(int).reshape(-1, 3); new = np.zeros(len(q), int); sizes = [k for k in REF if "fit_" + k in d]
    for k in sizes:
        b, p = places(d, step, k); new += shut_in(old, p, t, b)
    new = new >= max(1, len(sizes) - 1)  # one size may let a spot out: there it has to be hidden all the more
    return np.packbits(old | new, bitorder="little"), int((new & ~old).sum())


def smooth(d, step, slot):
    """untangle for a garment of one layer that is written already, or about to be."""
    k = next(x for x in REF if "fit_" + x in d); t = d["index"].astype(int).reshape(-1, 3)
    if slot == "shoes" or doubled(places(d, step, k)[1], t).mean() > .1:
        return 0, 0
    fits = {x: d["fit_" + x].reshape(-1, 3).astype(float) * step for x in REF if "fit_" + x in d}; r = untangle(fits, d["tie"].reshape(-1, 4), d["tie_share"].reshape(-1, 4) / 65535, d["index"], slot == "bottom")
    for x, v in fits.items():
        d["fit_" + x] = np.round(v / step).astype(d["fit_" + x].dtype).reshape(d["fit_" + x].shape)
    return r


ROUND = ("tee", "tee_fitted", "tee_long", "tee_wide", "sweater")  # garments with a knitted band round the neck


def neckline(d, step, k):
    """A knitted band lies in one even curve round the neck: what each point of its upper edge strays from that curve is taken off, and less and less of it from the cloth down to four centimetres below."""
    b, p = places(d, step, k); high = p[:, 1] > p[:, 1].max() - .03; q = p - [0, 0, p[high, 2].mean()]; a = np.arctan2(q[:, 0], q[:, 2]); r = np.hypot(q[:, 0], q[:, 2]); near = (r < .14) & (p[:, 1] > p[:, 1].max() - .14)
    turn = np.radians(np.arange(0, 360, 5) - 180.0); wide = np.abs((a[None] - turn[:, None] + np.pi) % (2 * np.pi) - np.pi) < np.radians(9); y = np.where(wide & near[None], p[None, :, 1], -9); at = y.argmax(1); base = lambda x: np.stack([np.ones_like(x)] + [f(n * x) for n in range(1, 5) for f in (np.cos, np.sin)], 1)
    rim = np.unique(at); keep = np.ones(len(rim), bool)
    for _ in range(4):  # an even curve: four waves round the neck, what lies far below it is not its edge
        X = base(a[rim[keep]]); wy = np.linalg.lstsq(X, p[rim[keep], 1], rcond=None)[0]; wr = np.linalg.lstsq(X, r[rim[keep]], rcond=None)[0]; keep = np.abs(p[rim, 1] - base(a[rim]) @ wy) < .012
    cy, cr = base(a) @ wy, base(a) @ wr; edge = np.flatnonzero(near & (p[:, 1] > cy - .0045) & (np.abs(r - cr) < .012)); e = np.stack([np.sin(a[edge]) * (cr - r)[edge] * .7, (cy - p[:, 1])[edge], np.cos(a[edge]) * (cr - r)[edge] * .7], 1)
    far, j = cKDTree(p[edge]).query(p, k=min(8, len(edge))); w = np.exp(-(far / .010) ** 2) + 1e-9; move = (e[j] * w[..., None]).sum(1) / w.sum(1, keepdims=True); f = np.clip(1 - far[:, 0] / .040, 0, 1) * near; move *= (f * f * (3 - 2 * f))[:, None]; move[edge] = e
    v = d["fit_" + k].reshape(-1, 3).astype(float) + move / step; return np.clip(np.round(v), -32767, 32767).astype("i2"), np.abs(e[:, 1]).max(), len(edge)


COLLARED = ("blazer_fitted",)  # looked at one by one: an open neck is no throat


def hits(o, d, p, t, far):
    """For each ray from o along d: how far off it meets the triangles, or `far`."""
    out = np.full(len(o), far); A, E1, E2 = p[t[:, 0]], p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
    for i in range(len(o)):
        h = np.cross(d[i], E2); det = (E1 * h).sum(1); ok = np.abs(det) > 1e-14; det = np.where(ok, det, 1); w = o[i] - A; u = (w * h).sum(1) / det; k = np.cross(w, E1); v = (k * d[i]).sum(1) / det; x = (E2 * k).sum(1) / det; m = ok & (u > -1e-4) & (v > -1e-4) & (u + v < 1.0001) & (x > 1e-6); out[i] = min(far, x[m].min()) if m.any() else far
    return out


BODIES = dict(f=range(0, 6), g=(6, 7), m=range(8, 14), b=(14, 15))  # who wears which size


@functools.lru_cache(None)
def body_of(i):
    return pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % i))[1]["points"].astype(float)


def worn_by(d, step, k, i):
    """The skin of body i and a garment on it."""
    b = body_of(i); return b, d["fit_" + k].reshape(-1, 3) * step + (b[d["tie"].reshape(-1, 4).astype(int)] * (d["tie_share"].reshape(-1, 4) / 65535.0)[..., None]).sum(1)


def throat(d, step, clear=.0032, sides=9):
    """What a collar leaves open shows skin, not the hollow beneath; and the cloth round it lies in front of the skin that is there. Returns the hidden faces, the faces shown again and how far cloth had to give way, millimetres."""
    names = pack.read(os.path.join(paths.PEOPLE, "library", "core.people"))[0]["bone_names"]; nk = names.index("neck"); net = _net()[0]; old = np.unpackbits(d["hides"], bitorder="little")[:len(net)].astype(bool); t = d["index"].astype(int).reshape(-1, 3); shown = np.zeros(len(net), bool); most = 0; every = [(k, x) for k, g in BODIES.items() if "fit_" + k in d for x in g]
    for k, body in every:
        J = pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % body))[1]["joints"].reshape(-1, 3)[nk]; b, p = worn_by(d, step, k, body); size = J[1] / 1.367; c = b[net].mean(1); n = unit(np.cross(b[net[:, 2]] - b[net[:, 0]], b[net[:, 3]] - b[net[:, 1]]))
        at = (np.abs(c[:, 0]) < .024 * size) & (c[:, 1] > J[1] - .055 * size) & (c[:, 1] < J[1] + .06 * size) & (c[:, 2] > J[2]) & old; T = t[(np.abs(p[t].mean(1)[:, 1] - J[1]) < .16) & (np.abs(p[t].mean(1)[:, 0]) < .16)]
        for y in np.radians([-40, -15, 0, 15, 40]):
            for up in (0, .45):
                i = np.flatnonzero(at & ~shown); w = unit(np.array([[np.sin(y), up, np.cos(y)]]))[0]; f = hits(c[i] + n[i] * .001, np.repeat(w[None], len(i), 0), p, T, 1.0); shown[i[f > .9]] = True
    hides = old & ~shown; under = np.zeros(len(net), int); half = len(every) / 2
    for k, body in every:  # skin that nobody sees from the front, whatever comes through the cloth when a shoulder moves, is not needed
        J = pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % body))[1]["joints"].reshape(-1, 3)[nk]; b, p = worn_by(d, step, k, body); c = b[net].mean(1); n = unit(np.cross(b[net[:, 2]] - b[net[:, 0]], b[net[:, 3]] - b[net[:, 1]])); T = t[(np.abs(p[t].mean(1)[:, 1] - J[1]) < .18) & (np.abs(p[t].mean(1)[:, 0]) < .18)]
        f = np.flatnonzero(~hides & (c[:, 1] > J[1] - .16) & (c[:, 1] < J[1] - .030 * J[1] / 1.367) & (np.abs(c[:, 0]) < .13) & ((np.abs(c[:, 0]) > .024) | (c[:, 1] < J[1] - .060)) & (c[:, 2] > J[2])); q = b[net[f]]; seen = np.zeros(len(f), bool)
        for y in np.radians([-65, -35, 0, 35, 65]):
            for up in (-.2, .35, 1.0):
                w = unit(np.array([[np.sin(y), up, np.cos(y)]]))[0]
                for e in range(4):
                    i = np.flatnonzero(~seen); x = q[i, e] * .85 + q[i].mean(1) * .15; seen[i] |= hits(x - w * .012, np.repeat(w[None], len(i), 0), p, T, 1.0) > .9
        under[f[~seen]] += 1
    hides |= (under >= half) & ~shown
    for k, body in every:
        J = pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % body))[1]["joints"].reshape(-1, 3)[nk]; b, p = worn_by(d, step, k, body); p0 = p.copy(); _, inv = np.unique(np.round(p * 1e5).astype(int), axis=0, return_inverse=True); inv = inv.reshape(-1); near = (np.abs(p[:, 1] - J[1] + .03) < .12) & (np.abs(p[:, 0]) < .13); T = t[near[t].all(1)]
        F = net[~hides & (np.abs(b[net].mean(1)[:, 1] - J[1] + .03) < .12) & (np.abs(b[net].mean(1)[:, 0]) < .13)]; g = np.linspace(.0, 1, sides // 2 + 1); S = np.concatenate([((b[F[:, 0]] * (1 - u) + b[F[:, 1]] * u) * (1 - v) + (b[F[:, 3]] * (1 - u) + b[F[:, 2]] * u) * v) for u in g for v in g]); N = unit(np.cross(b[F[:, 2]] - b[F[:, 0]], b[F[:, 3]] - b[F[:, 1]])); N = np.tile(N, (len(g) ** 2, 1)); front = S[:, 2] > J[2]; S, N = S[front], N[front]
        for _ in range(6):
            x = hits(S - N * .012, N, p, T, 9.0) - .012; bad = np.flatnonzero(x < clear)  # cloth from 12 mm within to a little above the skin
            if not len(bad):
                break
            spot = S[bad] + N[bad] * x[bad, None]; dist, i = cKDTree(spot).query(p, k=min(6, len(bad))); dist, i = dist.reshape(len(p), -1), i.reshape(len(p), -1); w = np.clip(1.4 - dist / .014, 0, 1) * near[:, None]; need = (clear + .0004 - x[bad])[i] * w; j_ = need.argmax(1); move = N[bad][i[np.arange(len(p)), j_]] * need.max(1)[:, None]; m = np.zeros((inv.max() + 1, 3)); np.maximum.at(m, inv, np.abs(move)); sg = np.zeros_like(m); np.add.at(sg, inv, move); p += (np.sign(sg) * m)[inv]
        most = max(most, np.linalg.norm(p - p0, axis=1).max()); v = d["fit_" + k].reshape(-1, 3).astype(float) + (p - p0) / step; d["fit_" + k] = np.clip(np.round(v), -32767, 32767).astype("i2").reshape(d["fit_" + k].shape)
    return np.packbits(hides, bitorder="little"), int(shown.sum()), most * 1000


if __name__ == "__main__":  # for garments that are written already
    import glob
    for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "outfits", "*.people"))):
        h, d = pack.read(f); d = dict(d); name = os.path.basename(f)[:-7]; crossed, left = smooth(d, h["step"], h["slot"]); b, s, found = limbs(places_of(d), d["bones"].reshape(-1, 4), d["shares"].reshape(-1, 4), d["index"]); more = 0
        if h["slot"] in ("top", "full", "bottom") and name not in ("tank", "dress_long"):  # wide armholes show the skin beside them
            d["hides"], more = covered(d, h["step"])
        if found or more or crossed:
            d["bones"], d["shares"] = b, s; keep = {k: v for k, v in h.items() if k != "arrays"}; pack.write(f + ".new", d, **keep); os.replace(f + ".new", f); print(name, found, more, "crossed %d, left %d" % (crossed, left), flush=True)
