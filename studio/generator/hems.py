"""hems.py [garment ...] : takes away the narrow strip under a hem, a cuff, the end of a leg or a neckline that was left with a few long pieces. It looks down and in, so nobody sees it; but its points are the
points of the cloth above it, and its long narrow faces bent the light on them: a row of small dark teeth along every hem. Where the strip is as fine as the cloth (jackets, collars) it stays, for there it is the thickness one sees.
What is gone is gone, so it may run again. Without writing: hems.py look [garment ...]"""
import glob
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

import compose
import pack
import paths

POINTED = {"jersey", "blouse"}  # a neckline with a point in front: there it stays a point
SEWN = {"blazer", "blazer_fitted", "coat", "denim_jacket", "track_jacket", "shirt", "shirt_fitted", "shirt_short", "polo", "hoodie"}  # what opens in front has corners along its edge
WHO = dict(f=0, m=8, g=6, b=14)


def rows(T):
    """Edges that only one face has, each with that face: (from, to, the face's third point)."""
    e = np.stack([T, np.roll(T, -1, 1)], 2).reshape(-1, 2); third = np.roll(T, 1, 1).reshape(-1); _, inv, n = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True); m = n[inv.reshape(-1)] == 1
    return np.concatenate([e[m], third[m][:, None]], 1), np.flatnonzero(m) // 3


def welded(P):
    _, first, one = np.unique(np.round(P, 5), axis=0, return_index=True, return_inverse=True); return first, one.reshape(-1)


def teeth(P, T):
    """The angle, in degrees, between each face at an edge and the cloth it hangs from."""
    first, one = welded(P); t = one[T]; rim, _ = rows(t); on = np.zeros(len(first), bool); on[rim[:, :2]] = True; touch = on[t].any(1); n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); size = np.linalg.norm(n, axis=1)
    above = np.zeros((len(first), 3)); np.add.at(above, t[~touch].reshape(-1), np.repeat(n[~touch], 3, 0)); s = np.linalg.norm(above, axis=1, keepdims=True); above = np.where(s > 0, above / np.maximum(s, 1e-12), 0)
    want = np.where(on[t][..., None], 0, above[t]).sum(1); k = np.linalg.norm(want, axis=1); ok = touch & (k > 0) & (size > 1e-9); angle = np.zeros(len(T)); angle[ok] = np.degrees(np.arccos(np.clip((n[ok] / size[ok][:, None] * want[ok] / k[ok][:, None]).sum(1), -1, 1))); return angle


def edges_of(t, faces, others):
    """Which of `faces` share a whole edge with one of the `others`."""
    code = lambda x: np.sort(np.stack([x, np.roll(x, -1, 1)], 2), 2)[..., 0] * 1000003 + np.sort(np.stack([x, np.roll(x, -1, 1)], 2), 2)[..., 1]
    return np.isin(code(t[faces]), code(t[others])).any(1) if len(faces) else np.zeros(0, bool)


def heights(Q, r, faces, on):
    """How far each face reaches up from the edge `r`: the strip is some millimetres high, a face of the outside centimetres."""
    line = np.concatenate([Q[r[:, 0]] + (Q[r[:, 1]] - Q[r[:, 0]]) * k for k in np.linspace(0, 1, 9)]); d = cKDTree(line).query(Q[faces])[0]; return np.where(on[faces], 0, d).max(1)


def coarse(P, T, name, done, more=1.2, bottom=False):
    """The faces of the strips to take away: a strip is one run of edge pieces with the faces that touch it. Coarse is one whose row above has `more` times as many points as its edge."""
    first, one = welded(P); t = one[T]; Q = P[first]; n = len(first); r, _ = rows(t); on = np.zeros(n, bool); on[r[:, :2]] = True; own = np.arange(n)
    def head(i):
        while own[i] != i:
            own[i] = own[own[i]]; i = own[i]
        return i
    for i, j in r[:, :2]:
        own[head(i)] = head(j)
    label = np.array([head(i) if on[i] else -1 for i in range(n)]); touch = np.flatnonzero(on[t].any(1)); mine = label[t[touch]].max(1); off = teeth(P, T); gone = np.zeros(len(T), bool); told = []
    touching = np.zeros(len(T), bool); touching[touch] = True
    for g in np.unique(mine):
        k = touch[mine == g]; v = np.unique(t[k]); below = np.count_nonzero(on[v]); above = np.count_nonzero(~on[v]); turned = (off[k] > 25).mean(); high = np.linalg.norm(Q[t[k]] - np.roll(Q[t[k]], 1, 1), axis=2).min(1)
        neck = not done and name not in SEWN and np.median(Q[v][:, 1]) > P[:, 1].min() + .6 * np.ptp(P[:, 1]) and np.abs(Q[v][:, 0]).max() < .15 and abs(Q[v][:, 0].mean()) < .03  # there it comes through the band outside of it
        leg = below > 9 and np.median(Q[v][:, 1]) < P[:, 1].max() - .25 and bottom
        if done:  # what is still folded back behind the cloth, on a part of the edge only
            back = k[(off[k] > 95) & (heights(Q, r[label[r[:, 0]] == g], t[k], on) < .0095)]
            if len(back) and name not in SEWN:
                gone[back] = True; told.append((len(back), 0, float(np.median(Q[v][:, 1]))))
            continue
        if (above > more * below or neck or leg) and turned > (.4 if neck else .7) and np.median(high) < .014:
            tall = heights(Q, r[label[r[:, 0]] == g], t[k], on); strip = (off[k] > 20) & (tall < .0095) | (off[k] > 50) & (tall < .017); gone[k[strip]] = True; loose = k[~strip]; held = ~touching
            while len(loose):  # what is left of the strip hangs on nothing; the outside holds together
                on_ = edges_of(t, loose, held)
                if not on_.any():
                    break
                held[loose[on_]] = True; loose = loose[~on_]
            gone[loose] = True; told.append((below, above, float(np.median(Q[v][:, 1]))))  # a face of the outside that reaches down to the edge stays: without it the hem has a notch
    return gone, told


def loops(rim):
    """The edges as closed runs of points."""
    after = {int(i): int(j) for i, j in rim[:, :2]}; out = []
    while after:
        run = [next(iter(after))]
        while run[-1] in after:
            run.append(after.pop(run[-1]))
        if len(run) > 9 and run[0] == run[-1]:
            out.append(np.array(run[:-1]))
    return out


def even(P, T, name, wave=.05):
    """How far each point has to go for the edges to run without kinks: what is shorter than `wave` metres along an edge goes, longer folds stay. The rows next to an edge go along, less and less."""
    from scipy.interpolate import make_smoothing_spline
    first, one = welded(P); t = one[T]; Q = P[first]; n = len(first); go = np.zeros((n, 3)); e = np.unique(np.sort(np.stack([t, np.roll(t, -1, 1)], 2).reshape(-1, 2), 1), axis=0); told = []
    for run in loops(rows(t)[0]):
        q = Q[run]; l = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1); long = l.sum()
        if long < .12 or np.ptp(q, axis=0).max() < .05 or name in SEWN and (np.ptp(q[:, 1]) > .10 * long or np.ptp(q[:, 0]) < .2):
            continue
        neck = q[:, 1].mean() > 1.1 * P[:, 1].min() + .5 * np.ptp(P[:, 1]) and abs(q[:, 0].mean()) < .03; start = int(np.argmin(q[:, 1] - 9 * (q[:, 2] > np.median(q[:, 2])))) if name in POINTED and neck else 0
        run = np.roll(run, -start); q = Q[run]; l = np.roll(l, -start); s = np.concatenate([[0], np.cumsum(l)]); fine = np.concatenate([q[k] + (q[(k + 1) % len(q)] - q[k]) * np.linspace(0, 1, 8, endpoint=False)[:, None] for k in range(len(q))]); at = np.concatenate([s[k] + l[k] * np.linspace(0, 1, 8, endpoint=False) for k in range(len(q))]); tree = cKDTree(fine)
        ring = np.full(n, 99); ring[run] = 0
        for r in range(1, 4):
            m = np.zeros(n, bool); near = ring == r - 1; m[e[near[e[:, 0]], 1]] = True; m[e[near[e[:, 1]], 0]] = True; ring[m & (ring == 99)] = r
        u = s[:-1]; pointed = name in POINTED and neck; U = u if pointed else np.concatenate([u - long, u, u + long]); y = q if pointed else np.concatenate([q] * 3); w = np.ones(len(U))
        for _ in range(5):  # what stands out of line is not what the line is drawn by
            f = make_smoothing_spline(U, y, w=w, lam=len(run) / long * (wave / 6.2832) ** 4); w = np.maximum(1 / (1 + (np.linalg.norm(f(U) - y, axis=1) / .003) ** 2), .06)
        go[run] = f(u) - q
        for r, share in ((1, .6), (2, .3), (3, .1)):  # what is next to it goes along: its picture, with the seams on it, stays where it lies on the cloth
            i = np.flatnonzero(ring == r); d, k = tree.query(Q[i]); i, k = i[d < .05], k[d < .05]; go[i] += (f(at[k]) - fine[k]) * share
        told.append((len(run), float(np.linalg.norm(go[run], axis=1).max() * 1000)))
    return go[one], told


def height(P, T):
    """How high each face stands on its longest side, on whom it is lowest, and that side's length there. P: the points on every build."""
    e = P[:, T] - np.roll(P[:, T], 1, 2); l = np.linalg.norm(e, axis=3).max(2); h = np.linalg.norm(np.cross(P[:, T[:, 1]] - P[:, T[:, 0]], P[:, T[:, 2]] - P[:, T[:, 0]]), axis=2) / np.maximum(l, 1e-9); k = h.argmin(0); r = np.arange(len(T)); return h[k, r], l[k, r]


def needles(P, T):
    h, l = height(P, T); return (h < .0006) | (h < .0015) & (h < l / 22)


def whole(P, uv, T):
    """No needles: a face under a millimetre high and centimetres long shows as a scratch, for which way its picture runs cannot be told there. Its long edge is turned, so that its middle point joins the face beyond; where
    its points nearly fall together they become one; along an open edge it goes. The form stays: nothing moves by more than that height."""
    T = [tuple(x) for x in T.tolist()]; turned = joined = 0; spot = np.unique(np.round(P[0], 5), axis=0, return_inverse=True)[1].reshape(-1); up = lambda t: np.cross(P[:, t[:, 1]] - P[:, t[:, 0]], P[:, t[:, 2]] - P[:, t[:, 0]])
    for _ in range(16):
        T = [g for g in T if len({int(spot[x]) for x in g}) == 3]; A = np.array(T); hgt, _ = height(P, A); thin = np.flatnonzero(needles(P, A))
        if not len(thin):
            break
        by = {}
        for k, (x, y, z) in enumerate(T):
            for u, v in ((x, y), (y, z), (z, x)):
                by.setdefault((u, v), []).append(k)
        r, _ = rows(spot[A]); open_ = {frozenset(x) for x in r[:, :2].tolist()}; busy, drop, new, one = set(), set(), [], {}
        for k in thin[np.argsort(hgt[thin])]:
            f = T[k]; e = [np.linalg.norm(P[:, f[i]] - P[:, f[(i + 1) % 3]], axis=1).max() for i in range(3)]; i = int(np.argmax(e)); a, b, c = f[i], f[(i + 1) % 3], f[(i + 2) % 3]; j = int(np.argmin(e)); p, q = f[j], f[(j + 1) % 3]
            if k in busy:
                continue
            if e[j] < .0015 and np.abs(uv[p].astype(int) - uv[q].astype(int)).max() < 220:  # two of its points nearly in one place
                near = [m for m, g in enumerate(T) if q in g or p in g]
                if not busy & set(near) and p not in one and q not in one:
                    one[q] = p; busy |= set(near); joined += 1
                continue
            over = by.get((b, a), [])
            if not over and frozenset((int(spot[a]), int(spot[b]))) in open_:  # along an open edge it only makes the edge crooked
                drop.add(k); busy.add(k); turned += 1
                continue
            if len(over) != 1 or over[0] in busy:
                continue
            m = over[0]; d = next(x for x in T[m] if x not in (a, b)); two = np.array([(a, d, c), (d, b, c)])
            if height(P, two)[0].min() > min(hgt[k], hgt[m]) and ((up(two) * up(np.array([T[m]]))).sum(2) > 0).all():
                drop |= {k, m}; busy |= {k, m}; new += [tuple(x) for x in two.tolist()]; turned += 1
        if not drop and not one:
            break
        T = [tuple(one.get(x, x) for x in g) for m, g in enumerate(T) if m not in drop] + new; T = [g for g in T if len(set(g)) == 3]
    return np.array(T), turned, joined


def notches(P, T, name, deep=.009):
    """Places where an edge goes in and out again by more than `deep` within some centimetres: faces are missing there."""
    first, one = welded(P); Q = P[first]; out = []
    for run in loops(rows(one[T])[0]):
        q = Q[run]; l = np.linalg.norm(np.roll(q, -1, 0) - q, axis=1); long = l.sum()
        if long < .12 or np.ptp(q, axis=0).max() < .05 or name in SEWN and (np.ptp(q[:, 1]) > .10 * long or np.ptp(q[:, 0]) < .2):
            continue
        s = np.concatenate([[0], np.cumsum(l)])[:-1]
        for i in range(len(q)):
            d = np.abs((s - s[i] + long / 2) % long - long / 2); near = (d > .012) & (d < .05)
            if name in SEWN and abs(q[i, 0]) < .03:  # where it opens in front an edge has corners
                continue
            if near.sum() > 3 and np.linalg.norm(q[i] - q[near].mean(0)) > .5 * d[near].max() + deep - .012 and l[i] + l[i - 1] > 1.6 * np.linalg.norm(q[(i + 1) % len(q)] - q[i - 1]) and l[i] > .004:
                out.append(np.round(q[i], 2).tolist())
    return out


def main(name, look):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f)
    if h.get("slot") == "shoes":
        return
    a = dict(a); fits = {k: compose.Body(compose.cast()[w]["appearance"]) for k, w in WHO.items() if "fit_" + k in a}; first = next(iter(fits)); T = a["index"].astype(int); P = {k: np.asarray(compose.garment_points(a, h, k, b)) for k, b in fits.items()}; gone = np.zeros(len(T), bool); told = []
    for turn in range(5 if not h.get("even") else 0):  # some hems were turned in twice
        k = np.flatnonzero(~gone); more, said = coarse(P[first], T[k], name, turn > 0, bottom=h["slot"] == "bottom"); gone[k[more]] = True; told += said
        if not more.any():
            break
    print("%-15s %5d faces, %4d under hems taken away: %s" % (name, len(T), gone.sum(), ", ".join("%d under %d at %.2f m" % x for x in told)))
    a["index"] = a["index"][~gone]; was = a["index"].astype(int); at = np.stack(list(P.values())); new, turned, joined = whole(at, a["uv"], was); print("   needles %d, now %d; %d edges turned, %d points joined" % (needles(at, was).sum(), needles(at, new).sum(), turned, joined)); a["index"] = new.astype(a["index"].dtype)
    if not h.get("even"):
        off = {}
        for k in fits:
            go, runs = even(P[k], a["index"].astype(int), name); off[k] = a["fit_" + k] * h["step"] + go; print("   evened for", k, ", ".join("%d points, most %.1f mm" % x for x in runs))
        h["step"] = max(h["step"], float(max(np.abs(v).max() for v in off.values()) / 32700))
        for k, v in off.items():
            a["fit_" + k] = np.round(v / h["step"]).astype("i2")
    for k in fits:
        bad = notches(np.asarray(compose.garment_points(a, h, k, fits[k])), a["index"].astype(int), name)
        if bad:
            print("   NOTCH on", k, bad)
    if not look:
        h.pop("arrays"); h["even"] = True; pack.write(f, a, **h)


def beneath(P, T, which, way, far=.022):
    """Which faces have another layer of the cloth over them, looked for from their middle along `way`."""
    from scipy.spatial import cKDTree
    A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; tree = cKDTree((A + B + C) / 3); out = np.zeros(len(which), bool)
    for i, (f, d) in enumerate(zip(which, way)):
        for p in (P[T[f]].mean(0), P[T[f]].mean(0) * .5 + P[T[f]][0] * .5, P[T[f]].mean(0) * .5 + P[T[f]][1] * .5):
            k = np.array([x for x in tree.query_ball_point(p + d * far / 2, .035) if x != f and not set(T[x]) & set(T[f])])
            if not len(k):
                continue
            e, g = B[k] - A[k], C[k] - A[k]; h = np.cross(d, g); det = (e * h).sum(1); det = np.where(np.abs(det) < 1e-14, 1e-14, det); s = p - A[k]; u = (s * h).sum(1) / det; q = np.cross(s, e); v = (d * q).sum(1) / det; t = (g * q).sum(1) / det; out[i] |= ((u > -.02) & (v > -.02) & (u + v < 1.02) & (t > .0002) & (t < far)).any()
    return out


def necks(name):
    """Once more round the neck alone: what is left there of a turned-in band, pieces of it bent by more than sixty degrees, showed as torn paper inside the neckline. Then the edge is drawn anew. Once (flag "neck")."""
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f)
    if h.get("slot") not in ("top", "full") or name in SEWN or name in ("blazer", "blazer_fitted", "coat") or h.get("neck"):
        return
    a = dict(a); fits = {k: compose.Body(compose.cast()[w]["appearance"]) for k, w in WHO.items() if "fit_" + k in a}; k0 = next(iter(fits)); T = a["index"].astype(int); P = np.asarray(compose.garment_points(a, h, k0, fits[k0])); n0 = len(T); J = fits[k0].joints; import clear; skin = clear.body(WHO[k0])[1:]
    near = lambda c: (c[:, 1] > J[26, 1] - .12) & (np.abs(c[:, 0]) < .135)
    for _ in range(8):
        first, one = welded(P); t = one[T]; Q = P[first]; r, _ = rows(t); on = np.zeros(len(first), bool); on[r[:, :2]] = True; k = np.flatnonzero(on[t].any(1) & near(P[T].mean(1))); off = teeth(P, T); c = np.cross(P[T[k][:, 1]] - P[T[k][:, 0]], P[T[k][:, 2]] - P[T[k][:, 0]]); c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12); way = skin[2][skin[0].query(P[T[k]].mean(1))[1]]; lean = (c * way).sum(1); bad = k[((off[k] > 45) | (lean < .45)) & (heights(Q, r, t[k], on) < .0125)]; bad = bad[beneath(P, T, bad, way[np.searchsorted(k, bad)]) | (lean[np.searchsorted(k, bad)] < -.35)]  # only what has cloth over it, or shows its wrong side: what lies outside stays, whichever way it looks
        if not len(bad):
            break
        T = np.delete(T, bad, 0)
        import scipy.sparse as sp
        import scipy.sparse.csgraph as cg
        t = one[T]; c = cg.connected_components(sp.csr_matrix((np.ones(t.size), (t.ravel(), np.roll(t, 1, 1).ravel())), (len(first),) * 2), False)[1][t[:, 0]]; T = T[np.bincount(c)[c] > 24]  # shreds that hang on nothing now
    a["index"] = T.astype(a["index"].dtype); off = {}
    for k in fits:
        p = np.asarray(compose.garment_points(a, h, k, fits[k])); go, runs = even(p, T, name); go[~near(p)] = 0; off[k] = a["fit_" + k] * h["step"] + go
    h["step"] = max(h["step"], float(max(np.abs(v).max() for v in off.values()) / 32700))
    for k, v in off.items():
        a["fit_" + k] = np.round(v / h["step"]).astype("i2")
    P = np.asarray(compose.garment_points(a, h, k0, fits[k0])); left = (teeth(P, T)[near(P[T].mean(1))] > 60).sum(); print("%-14s %d faces of the neck band taken away, %d still bent" % (name, n0 - len(T), left), *["NOTCH %s %s" % (k, x) for k in fits for x in notches(np.asarray(compose.garment_points(a, h, k, fits[k])), T, name) if abs(x[0]) < .14 and x[1] > J[26, 1] - .12]); h.pop("arrays"); h["neck"] = True; pack.write(f, a, **h)


if __name__ == "__main__":
    if sys.argv[1:2] == ["neck"]:
        [necks(n) for n in sys.argv[2:] or [os.path.basename(f)[:-7] for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "outfits", "*.people")))]]; sys.exit()
    names = [a for a in sys.argv[1:] if a != "look"] or [os.path.basename(f)[:-7] for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "outfits", "*.people")))]
    for name in names:
        main(name, "look" in sys.argv[1:])
