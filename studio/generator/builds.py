"""builds.py : every man and child has a build of his own, hands have flesh, calves their line, men an Adam's apple. Once a file, after build_core.py.

The builds are made of the shapes that anatomists and artists drew for the body we use (MPFB, folder targets): belly, back, thigh, calf, upper arm, forearm, neck. How much of each was found so that a tape round
chest, waist, hips, limbs and neck gives what ANSUR II says of people of that height and weight, with the figure each is meant to have. Joints never move; points keep their order.
The women's builds are in women.py; hands(), fingers() and calves() serve every body, theirs too. Run it after women.py, once a file."""
import functools
import os
import sys

import numpy as np
from scipy import sparse
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial import cKDTree

import pack
import paths

SHAPES = os.path.join(paths.PEOPLE, "library", "shapes"); FINGERS = ("thumb", "index", "middle", "ring", "pinky")
BUILD = {
    8: {"arms/l-upperarm-shoulder-muscle-decr": .50, "torso/measure-waist-circ-incr": .62, "stomach/stomach-pregnant-incr": .20, "stomach/stomach-tone-decr": .60, "hip/hip-scale-horiz-incr": .52, "torso/torso-scale-depth-incr": .25, "buttocks/buttocks-volume-incr": .10, "legs/measure-thigh-circ-incr": .35, "legs/l-upperleg-fat-incr": .33, "legs/measure-calf-circ-incr": .15, "arms/l-upperarm-fat-incr": .27, "arms/l-lowerarm-fat-incr": .12, "neck/measure-neck-circ-incr": .40},  # 80 kg, the beginning of a belly
    9: {"torso/torso-vshape-incr": .80, "torso/torso-muscle-dorsi-incr": .45, "torso/torso-muscle-pectoral-incr": .70, "arms/l-upperarm-shoulder-muscle-incr": .60, "stomach/stomach-tone-incr": .60, "neck/neck-back-scale-depth-incr": .50, "torso/measure-waist-circ-incr": .30, "buttocks/buttocks-volume-incr": .60, "legs/l-upperleg-muscle-incr": .90, "legs/measure-thigh-circ-incr": .35, "legs/l-lowerleg-muscle-incr": .33, "arms/l-upperarm-muscle-incr": .59, "arms/l-lowerarm-muscle-incr": .48, "neck/measure-neck-circ-incr": .59},  # 82 kg of an athlete
    10: {"neck/neck-double-incr": .60, "stomach/stomach-tone-decr": 1.0, "stomach/stomach-pregnant-incr": .22, "torso/measure-waist-circ-incr": .92, "torso/torso-scale-depth-incr": 1.10, "torso/torso-scale-horiz-incr": .52, "torso/measure-underbust-circ-incr": .29, "hip/hip-scale-horiz-incr": .66, "hip/hip-scale-depth-incr": 1.0, "legs/measure-thigh-circ-incr": .56, "legs/l-upperleg-fat-incr": .30, "legs/l-lowerleg-fat-incr": .10, "legs/measure-calf-circ-incr": .47, "arms/l-upperarm-fat-incr": .67, "arms/l-lowerarm-fat-incr": .35, "neck/measure-neck-circ-incr": 1.02},  # 98 kg
    11: {"arms/l-upperarm-shoulder-muscle-decr": 1.0, "torso/measure-shoulder-dist-decr": 1.0, "torso/torso-muscle-pectoral-decr": .50, "torso/torso-muscle-dorsi-decr": .49, "torso/torso-scale-depth-decr": .12, "torso/measure-waist-circ-incr": .05, "buttocks/buttocks-volume-decr": .16, "hip/hip-scale-horiz-decr": .16, "legs/measure-thigh-circ-decr": .28, "legs/l-upperleg-fat-decr": .31, "legs/l-lowerleg-muscle-decr": .06, "legs/measure-calf-circ-decr": .15, "arms/l-upperarm-muscle-decr": .10, "arms/l-upperarm-fat-decr": .20, "arms/l-lowerarm-muscle-decr": .12, "arms/l-lowerarm-fat-decr": .13},  # 66 kg, narrow
    12: {"arms/l-upperarm-shoulder-muscle-decr": 1.0, "torso/measure-shoulder-dist-decr": .80, "torso/torso-muscle-pectoral-decr": .40, "torso/torso-muscle-dorsi-decr": .11, "torso/measure-waist-circ-incr": .24, "legs/measure-thigh-circ-incr": .20, "arms/l-upperarm-muscle-decr": .18},  # 59 kg, young and slight
    13: {"arms/l-upperarm-shoulder-muscle-decr": 1.0, "torso/torso-muscle-pectoral-decr": .80, "torso/torso-muscle-dorsi-decr": .50, "torso/measure-shoulder-dist-decr": 1.0, "stomach/stomach-tone-decr": 1.1, "stomach/stomach-pregnant-incr": .30, "torso/measure-waist-circ-incr": 1.25, "torso/torso-scale-depth-incr": .87, "torso/measure-underbust-circ-incr": .14, "buttocks/buttocks-volume-decr": .82, "legs/l-upperleg-muscle-decr": .40, "legs/l-lowerleg-muscle-decr": .42, "legs/l-lowerleg-fat-decr": .23, "neck/neck-double-incr": .50},  # 80 kg at seventy: a belly, a hollow chest, thin legs
    # children: shoulders, waist and neck of a child of that height (Snyder 1977), nothing else
    6: {"torso/measure-waist-circ-incr": .55, "arms/l-upperarm-shoulder-muscle-decr": 1.0, "torso/measure-shoulder-dist-decr": 1.0, "neck/measure-neck-circ-incr": .35},
    14: {"arms/l-upperarm-shoulder-muscle-decr": 1.3, "torso/measure-shoulder-dist-decr": 1.3, "torso/torso-vshape-decr": .50, "torso/torso-muscle-dorsi-decr": .30, "neck/measure-neck-circ-decr": .75, "arms/l-upperarm-fat-decr": .40},
}
BUILD[7], BUILD[15] = BUILD[6], BUILD[14]


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


@functools.lru_cache(None)
def core_():
    """Of the shared body: bones by name, each point's share of each bone, the net of neighbours, the faces, which points are skin."""
    h, c = pack.read(os.path.join(paths.PEOPLE, "library", "core.people")); n = len(c["bones"]); W = np.zeros((n, 53)); np.add.at(W, (np.arange(n)[:, None], c["bones"].astype(int)), c["shares"] / 65535.0)
    q, s = c["body_quads"].astype(int), c["skin_triangles"].astype(int); e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]], s[:, [0, 1]], s[:, [1, 2]], s[:, [2, 0]]]); e = np.unique(np.sort(e[e[:, 0] != e[:, 1]], 1), axis=0)
    A = sparse.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr(); d = np.asarray(A.sum(1)).ravel(); return {b: i for i, b in enumerate(h["bone_names"])}, W, sparse.diags(1 / np.maximum(d, 1)) @ A, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]], s]), d > 0, h["body_points"]


def share(*names):
    I, W = core_()[:2]; return W[:, [i for n, i in I.items() if n.startswith(names)]].sum(1)


def outward(P):
    t = core_()[3]; q = P[t]; f = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); n = np.stack([np.bincount(t.reshape(-1), np.repeat(f[:, e], 3), len(P)) for e in range(3)], 1); return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def even(P, on, rounds):
    """Evened out without shrinking: a step towards the neighbours, a little more back."""
    A, skin = core_()[2], core_()[4]; m = (on * skin)[:, None]; Q = P.copy()
    for _ in range(rounds):
        Q += .50 * m * (A @ Q - Q); Q -= .53 * m * (A @ Q - Q)
    return Q


def level(P, on, rounds, fill=0.0, trim=0.0):
    """Against the smooth form through its surroundings: what is hollow fills up, what stands out goes back."""
    A, skin = core_()[2], core_()[4]; m = (np.minimum(on * 1.5, 1) * skin)[:, None]; Q = P.copy()
    for _ in range(rounds):
        Q += .6 * m * (A @ Q - Q)
    n = outward(P); d = ((Q - P) * n).sum(1); return P + n * ((np.maximum(d, 0) * fill + np.minimum(d, 0) * trim) * on)[:, None]


def hands(P, J):
    """No step from forearm to thumb, flesh between the roots of the fingers, no collar where they bend."""
    I = core_()[0]; S = np.linalg.norm(J[I["middle_01_l"]] - J[I["hand_l"]]) / .113; at = lambda x: np.linalg.norm(P - x, axis=1)
    for c in ("_l", "_r"):
        j = lambda n: J[I[n + c]]; hand = sum(share(n + c) for n in ("hand", "forearm") + tuple(f"{f}_0{k}" for f in FINGERS for k in (1, 2, 3))) > .5; u = j("middle_01") - j("forearm"); t = (P - j("hand")) @ u / np.linalg.norm(u) / S
        on = step(-.055, -.015, t) * step(.062, .030, t) * hand; P = even(level(P, on, 90, fill=.85), on, 10)
        on = np.zeros(len(P))
        for a, b in zip(FINGERS[1:], FINGERS[2:] + (None,)):
            on = np.maximum(on, step(.024 * S, .012 * S, at(j(a + "_01"))))
            if b:
                on = np.maximum(on, step(.024 * S, .010 * S, at((j(a + "_01") + j(b + "_01")) * .325 + (j(a + "_02") + j(b + "_02")) * .175)))
        P = even(level(P, on * hand, 40, fill=.7), on * hand, 8); on = step(.030 * S, .014 * S, at(j("thumb_01"))) * hand; P = even(level(P, on, 40, fill=.5), on, 8)
        for f in FINGERS:
            for k in ("_02", "_03"):
                on = step(.017 * S, .006 * S, at(j(f + k))) * hand; P = even(level(P, on, 14, fill=.3, trim=.75), on * .7, 4)
    return P


def cut(P, tri, o, u):
    """Where the plane through o, across u, cuts the faces."""
    d = (P - o) @ u; m = (d[tri] > 0).sum(1); t = tri[(m > 0) & (m < 3)]; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); e = e[(d[e[:, 0]] > 0) != (d[e[:, 1]] > 0)]; return P[e[:, 0]] + (P[e[:, 1]] - P[e[:, 0]]) * (d[e[:, 0]] / (d[e[:, 0]] - d[e[:, 1]]))[:, None] - o


@functools.lru_cache(None)
def opened():
    """The points of the body on the model's open hand, where no finger is folded."""
    return pack.read(os.path.join(paths.PEOPLE, "library", "core.people"))[1]["own"].astype(float)


def slices(P, J, f, c):
    """A finger along a smooth axis through its joints, millimetre by millimetre: its points and their places (along, across, towards the pads), the axis, and how far each slice reaches."""
    I, _, _, tri, skin, _ = core_(); j = [J[I[f"{f}_0{k}{c}"]] for k in (1, 2, 3)]; own = share(f + "_01" + c, f + "_02" + c, f + "_03" + c); k = np.flatnonzero((own > .4) & skin); u = (j[2] - j[1]) / np.linalg.norm(j[2] - j[1]); end = share(f + "_03" + c)[k] > .5; j.append(j[2] + u * ((P[k][end] - j[2]) @ u).max())
    L = np.r_[0, np.cumsum([np.linalg.norm(b - a) for a, b in zip(j, j[1:])])]; at = np.arange(0, L[3], .0005); axis = np.stack([np.interp(at, L, np.array(j)[:, e]) for e in range(3)], 1); ends = np.concatenate([2 * axis[0] - axis[24:0:-1], axis, 2 * axis[-1] - axis[-2:-26:-1]]); axis = np.stack([gaussian_filter1d(ends[:, e], 8)[24:-24] for e in range(3)], 1); go = np.gradient(axis, axis=0); go /= np.linalg.norm(go, axis=1, keepdims=True)
    faces = tri[(own > .4)[tri].all(1)]; rows = np.arange(0, len(at) - 2, 2); cuts = [cut(P, faces, axis[i], go[i]) for i in rows]; ok = np.array([len(x) > 7 for x in cuts])
    # the joints lie under the back of a finger: the pads are on the other side
    pad = sum((x.max(0) + x.min(0)) / 2 for i, x in zip(rows, cuts) if len(x) > 7 and L[1] + .004 < at[i] < L[3] - .010); up = pad - go * (go @ pad)[:, None]; up /= np.linalg.norm(up, axis=1, keepdims=True); side = np.cross(go, up)
    box = np.array([[(x @ side[i]).min(), (x @ side[i]).max(), (x @ up[i]).min(), (x @ up[i]).max()] if len(x) > 7 else [np.nan] * 4 for i, x in zip(rows, cuts)]); s = at[rows]; box = np.stack([median_filter(np.interp(s, s[ok], b[ok]), 5, mode="nearest") for b in box.T], 1)
    near = cKDTree(axis).query(P[k])[1]; along = at[near] + ((P[k] - axis[near]) * go[near]).sum(1); near = np.clip(np.round(along / .0005).astype(int), 0, len(at) - 1); q = P[k] - axis[near]; place = np.stack([along, (q * side[near]).sum(1), (q * up[near]).sum(1)], 1)

    def put(place):
        i = np.clip(np.round(place[:, 0] / .0005).astype(int), 0, len(at) - 1); return axis[i] + go[i] * (place[:, 0] - at[i])[:, None] + side[i] * place[:, 1:2] + up[i] * place[:, 2:]
    return k, L, s, box, place, put


def fingers(P, J, knuckles):
    """A finger is no string of beads: it grows evenly thinner, its pads bulge on the side of the palm, the knuckles keep the share `knuckles` of what they stood out, the tip is round.

    The body's own knuckles lie a centimetre beyond the joints of the skeleton: it bent where it was thin and bulged where it did not, and at the first joint the net lay folded over itself. So the rings of
    the net are first laid one after the other as on the open hand; then every slice is made as wide, as high on the back and as deep on the pads as it should be. Nails go along."""
    I = core_()[0]; P = P.copy(); blur = lambda v, w: gaussian_filter1d(v, w, mode="nearest"); S = np.linalg.norm(J[I["middle_01_l"]] - J[I["hand_l"]]) / .113
    for c in ("_l", "_r"):
        for f in FINGERS:
            thumb = f == "thumb"

            def leaves(L, s, box):
                """Where it leaves the hand: from there on it is no wider than its own taper says."""
                wide, thick = box[:, 1] - box[:, 0], box[:, 3] - box[:, 2]; body = (s > L[1] + (.024 if thumb else .006) * S) & (s < L[3] - .013 * S); line = lambda v: np.polyval(np.polyfit(s[body], v[body], 1), s); return s[(s < (L[2] - .006 if thumb else L[1] + .006 * S)) & ((wide > 1.12 * line(wide)) | (thick > 1.28 * line(thick)))].max(initial=.004)
            k, L, s, box, place, put = slices(P, J, f, c); root = min(leaves(L, s, box), L[1]) if not thumb else leaves(L, s, box); o = opened()[k]; far = share(f + "_03" + c)[k] > .8; d = np.linalg.svd(o - o.mean(0), full_matrices=False)[2][0]; o = (o - o.mean(0)) @ (d * np.sign(d @ (o[far].mean(0) - o.mean(0)))); near = np.exp(-((o[:, None] - o[None]) / .42) ** 2); even_ = (near @ place[:, 0]) / near.sum(1); order = np.argsort(o)
            # skin that belongs to two bones alike lies over their joint, or it stands out like a sleeve when the finger bends
            part = [share(f"{f}_0{i}{c}")[k] for i in (1, 2, 3)]; half = lambda a, b: np.median(o[np.argsort(np.abs(part[a] - .5) + np.abs(part[b] - .5))[:14]]); start = np.interp(min(root, L[1] - .006) if not thumb else root, np.maximum.accumulate(even_[order]), o[order]); pins = ([] if thumb else [half(0, 1)]) + [half(1, 2), o.max()]; pins = [min(start, pins[0] - .4)] + pins; even_ = np.where(o > pins[0], PchipInterpolator(pins, [np.interp(pins[0], o[order], even_[order])] + list(L[2:4] if thumb else L[1:4]))(np.clip(o, pins[0], pins[-1])), even_)
            to = place.copy(); to[:, 0] = even_ + np.clip(.35 * (place[:, 0] - even_), -.0012, .0012); low = root if thumb else min(root, L[1] - .004); on = step(low - .005, low + .002, place[:, 0]) * step(L[3] - .010 * S, L[3] - .020 * S, place[:, 0]); to = place + (to - place) * on[:, None]; P[k] += put(to) - put(place)
            k, L, s, box, place, put = slices(P, J, f, c); root = leaves(L, s, box); wide, thick = box[:, 1] - box[:, 0], box[:, 3] - box[:, 2]; body = (s > root + .002) & (s < L[3] - .013 * S); line = lambda v: np.polyval(np.polyfit(s[body], v[body], 1), s)
            lw, lb, lp = line(wide), line(box[:, 2]), line(box[:, 3]); less = lambda v, l: l + np.where(v > l, knuckles, .15) * (v - l); half, back = less(wide, lw * 1.012) / 2, -less(-box[:, 2], -lb); joints = [max(root, .004)] + ([] if thumb else [L[1]]) + [L[2], L[3] - .004 * S]; swell = np.zeros(len(s))
            for n, (a, b) in enumerate(zip(joints, joints[1:])):
                if b - a > .008:
                    swell += np.where((s > a) & (s < b), np.sin(np.pi * np.clip((s - a) / (b - a), 0, 1)) ** 1.5, 0) * (.0011 if n == len(joints) - 2 else .0007) * S
            half, back, palm = (blur(v, 2.0) for v in (half, back, lp + .2 * np.clip(box[:, 3] - lp, -.002, .002) + swell)); a = np.interp(L[3] - .009 * S, s, half) * 1.32; t = np.clip((s - L[3] + a) / a, 0, 1); last = s < L[3] - a; half, back, palm = (np.where(last, v, v[last][-1]) for v in (half, back, palm)); round_ = np.sqrt(1 - t ** 2)
            old = (box[:, 0] + box[:, 1]) / 2, wide / 2, (box[:, 2] + box[:, 3]) / 2, thick / 2; new = blur(old[0], 6), half * round_, (back + palm) / 2, (palm - back) / 2 * round_; O, N = ([np.interp(place[:, 0], s, v) for v in m] for m in (old, new)); grow = lambda n, o: np.clip(n / np.maximum(o, 1e-5), .6, 1.7)
            to = np.stack([place[:, 0], N[0] + (place[:, 1] - O[0]) * grow(N[1], O[1]), N[2] + (place[:, 2] - O[2]) * grow(N[3], O[3])], 1); to = place + (to - place) * step(root, root + .007 * S, place[:, 0])[:, None]
            # the last ring lies on the round of the tip, or the finger ends as if cut off; under the nail only from side to side
            w_, t_, m_, x_ = half[-1], (palm[-1] - back[-1]) / 2, (palm[-1] + back[-1]) / 2, new[0][-1]; rim = L[3] - a * (1 - np.sqrt(np.clip(1 - ((to[:, 1] - x_) / w_) ** 2 - (np.maximum(to[:, 2] - m_, 0) / t_) ** 2, 0, 1))); to[:, 0] += .9 * np.clip(rim - to[:, 0], -.003 * S, .003 * S) * step(L[3] - .0055 * S, L[3] - .0025 * S, place[:, 0])
            # then the last joint as a whole, skin and nail together, comes nearer to a round: the fold and the edge of the nail stood out as corners
            w_, t_, m_, x_ = (np.interp(to[:, 0], s, v) for v in (half, (palm - back) / 2, (palm + back) / 2, new[0])); d = to - np.stack([np.full(len(to), L[3] - a), x_, m_], 1); d[:, 0] = np.maximum(d[:, 0], 0); out = np.sqrt((d[:, 0] / a) ** 2 + (d[:, 1] / w_) ** 2 + (d[:, 2] / t_) ** 2); end = to[:, 0] > L[3] - .026 * S; near = np.exp(-(np.linalg.norm(to[:, None] - to[None, end], axis=2) / (.0018 * S)) ** 2); out = near @ out[end] / np.maximum(near.sum(1), 1e-9)
            to += d * ((1 / np.clip(out, .85, 1.4) - 1) * step(L[3] - .024 * S, L[3] - .017 * S, to[:, 0]) * (.5 + .4 * step(L[3] - a, L[3] - a + .003 * S, to[:, 0])))[:, None]; P[k] += put(to) - put(place)
            on = np.zeros(len(P)); on[k] = step(root, root + .006 * S, place[:, 0]) * step(L[3] - .013 * S, L[3] - .021 * S, place[:, 0]); P = even(P, on * .7, 3)
    return P


def calves(P, J, much=.011):
    """A straight leg: the calf swells inwards as much as outwards."""
    I = core_()[0]; tall = J[I["head"], 1] / 1.476; P = P.copy()
    for c, sg in (("_l", 1), ("_r", -1)):
        k, f = J[I["calf" + c]], J[I["foot" + c]]; t = (k[1] - P[:, 1]) / (k[1] - f[1]); P[:, 0] -= sg * much * tall * step(-.08, .22, t) * (1 - step(.62, 1.0, t)) * ((share("calf" + c, "thigh" + c, "foot" + c)) > .5)
    return P


def apple(P, J, high):
    """The larynx of a grown man: a small ridge in the middle of the throat."""
    I = core_()[0]; n = J[I["neck"]]; S = n[1] / 1.515; y = (P[:, 1] - n[1]) / S; ridge = np.where(y > -.024, step(.006, -.018, y), step(-.060, -.026, y)); P = P.copy(); P[:, 2] += high * ridge * step(.019 * S, .002, np.abs(P[:, 0])) * step(.03, .05, P[:, 2] - n[2]); return P


def shoulders(P, J, much):
    """Children's joints stand as wide as a small grown-up's and must stay there: only the round of the shoulder can come in, towards the bone."""
    I = core_()[0]; P = P.copy()
    for c in ("_l", "_r"):
        o, e = J[I["upperarm" + c]], J[I["forearm" + c]]; l = np.linalg.norm(e - o); u = (e - o) / l; q = P - o; t = q @ u / l; r = q - np.outer(q @ u, u); up = np.array([0, 1.0, 0]) - u * u[1]; out = step(-.03, .02, r @ up / np.linalg.norm(up)); P -= r * (much * share("upperarm" + c) * step(-.45, -.05, t) * step(.72, .30, t) * (.45 + .55 * out))[:, None]
    return P


def calm(D, P, J, rounds=30):
    """Clothes follow the body point by point: under them a build is a change of girth, not every muscle's edge (as in build_core.one_body)."""
    I, _, A, _, _, n = core_(); y = P[:n, 1]; arm = share("upperarm", "forearm", "hand", *FINGERS)[:n]; k = (step(J[I["neck"], 1] - .01, J[I["neck"], 1] - .09, y) * (1 - step(.15, .6, arm)) * step(J[I["calf_l"], 1], J[I["thigh_l"], 1] - .10, y))[:, None]; A = A[:n, :n]; D = D.copy()
    for _ in range(rounds):
        D[:n] += .55 * k * (A @ D[:n] - D[:n])
    return D


def shape(ref):
    f = os.path.join(SHAPES, "shape_%02d.people" % ref); h, a = pack.read(f)
    if h.get("fingers"):
        return
    a = {k: np.array(v) for k, v in a.items()}; P = a["points"].astype(float); J = a["joints"].astype(float); was = P.copy(); child, man = h["age"] == "child", h["sex"] == "m"
    if ref in BUILD and not h.get("build"):
        import build_core
        wish = tuple((n.replace("/l-", "/%s-" % s), w) for n, w in BUILD[ref].items() for s in ("lr" if "/l-" in n else "l")); P = P + calm(build_core.points_of(ref, extra=wish)[0] - build_core.points_of(ref)[0], P, J)
        if child:
            P = shoulders(P, J, .15 if man else .09)
    if not h.get("limbs"):
        P = calves(hands(P, J), J, .005 if child else .010)
        if man and not child:
            P = apple(P, J, {12: .0030, 13: .0055}.get(ref, .0045))
    P = fingers(P, J, .20 if child else {5: .45, 13: .60}.get(ref, .45 if man else .25))  # age shows in the knuckles
    a["points"] = P.astype("f4"); h.pop("arrays"); h["build"] = h["limbs"] = h["fingers"] = True; pack.write(f, a, **h); print("shape %02d" % ref, h["sex"], h["age"], "moved up to %.1f mm" % (np.linalg.norm(P - was, axis=1).max() * 1000))


if __name__ == "__main__":
    for ref in [int(x) for x in sys.argv[1:]] or range(16):  # after women.py
        shape(ref)
