"""Cuts garments on the two dressmaker's dummies (a woman and a man), sews them, lets them fall and bakes folds and seams.

A garment is a shell of the smoothed body, cut on exact lines, with room given to the cloth; the room becomes folds when it falls.
What goes out: points tied to points of the body (so it fits every body and follows every live control), weights, and two small maps."""
import functools

import numpy as np
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

import core
import headfit
import meshes
import mh
import os
import pack
import paths
from cloth import *  # noqa: F401,F403
from cloth import CELL, adjacency, body_grid, compact, cut, edges, fall, loops, normals, unit


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Dummy:
    """A body to sew on, once subdivided, with its own measures: along arms and legs, around, height."""

    def __init__(self, ref):
        h, a = pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % ref))
        self.ref, self.sex = ref, h["sex"]
        self.body = a["points"][:core.BODY].astype(float)
        self.J = dict(zip(mh.bone_names(), a["joints"].astype(float)))
        self.S = self.J["neck"][1] / 1.367
        q, tq = headfit.body_quads()
        # the old head has no true places: only its neck stays
        loop, above = headfit.neck_loop(); c = self.body[q]
        good = ~above | ((np.linalg.norm(c - np.roll(c, 1, 1), axis=2).max(1) < .05) & (c[:, :, 1].max(1) < self.body[loop][:, 1].max() + .07) & (c[:, :, 1].min(1) > self.body[loop][:, 1].min() - .02))
        q, tq = q[good], tq[good]
        nv, nt = mh.BODY_VERTS, len(mh.base()["vt"])
        q1, tq1, m1, u1 = meshes.catmull(q, tq, nv, nt)
        self.up = m1.tocsr()  # one round is enough to sew on; pieces are refined as they fall
        self.tri0 = np.concatenate([q[:, :3], q[q[:, 2] != q[:, 3]][:, [0, 2, 3]]])
        full = self.body if len(self.body) == nv else self.body[:nv]
        self.tri = np.concatenate([q1[:, [0, 1, 2]], q1[:, [0, 2, 3]]])
        self.p = self.up @ full
        W = mh.weights()[:nv]
        names = mh.bone_names(); self.names = names
        self.w = self.up @ W
        arm = [i for i, n in enumerate(names) if any(k in n for k in ("upperarm", "forearm", "hand", "thumb", "index", "middle", "ring", "pinky"))]
        self.arm_w = self.w[:, arm].sum(1)
        self.head_w = self.w[:, [names.index("head")]].sum(1)
        self.used = np.unique(self.tri)
        # the cloth rests on a smoothed trunk, as over underwear
        t0 = np.unique(self.tri0); A = adjacency(self.tri0, len(full))
        soft = full.copy(); a0 = W[:, arm].sum(1)
        k = (step(self.J["neck"][1] - .02, self.J["neck"][1] - .10, full[:, 1]) * (1 - step(.2, .7, a0)) * step(self.J["calf_l"][1], self.J["thigh_l"][1] - .1, full[:, 1]))[:, None]
        for _ in range(9):
            soft = soft + .5 * k * (A @ soft - soft)
        n = normals(soft, self.tri0); inward = np.maximum(((full - soft) * n).sum(1), 0)
        for _ in range(5):
            inward = np.maximum(inward * .97, A @ inward)
        soft = soft + n * (np.minimum(inward, .022) * k[:, 0] * .8)[:, None]; del t0
        self.soft = soft; self.arm0 = a0
        self.D, self.low = body_grid(soft, self.tri0, "%02d_dressed" % ref)

    @functools.cached_property
    def skin(self):
        """The true skin, head and neck too, as close-lying places with the way out."""
        c = pack.read(os.path.join(paths.PEOPLE, "library", "core.people"))[1]; p = pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % self.ref))[1]["points"].astype(float)
        t = np.concatenate([c["skin_triangles"].astype(int).reshape(-1, 3), self.tri0]); a, b, d = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]; n = normals(p, t); e = [(a + b) / 2, (b + d) / 2, (d + a) / 2, (a + b + d) / 3]; m = [n[t[:, 0]] + n[t[:, 1]], n[t[:, 1]] + n[t[:, 2]], n[t[:, 2]] + n[t[:, 0]], n[t].sum(1)]
        P, N = np.concatenate([p[np.unique(t)], *e]), unit(np.concatenate([n[np.unique(t)], *m])); return P, N, cKDTree(P)

    def off(self, x):
        """How far points stand off the skin, and the way out there."""
        P, N, tree = self.skin; q, i = tree.query(x, k=5); w = 1 / (q + 2e-3) ** 2; w /= w.sum(1, keepdims=True); return (((x[:, None] - P[i]) * N[i]).sum(2) * w).sum(1), unit((N[i] * w[..., None]).sum(1))

    def hug(self, x, room, rounds=3):
        """Lays points at a distance from the skin."""
        for _ in range(rounds):
            h, n = self.off(x); x = x + n * (room - h)[:, None]
        return x

    def limb(self, p, chain):
        """Where along a chain of joints: 0 at the first, 1 at the second...; and the axis there."""
        best, at, axis = np.full(len(p), 1e9), np.zeros(len(p)), np.zeros_like(p)
        for i in range(len(chain) - 1):
            a, b = chain[i], chain[i + 1]
            d = b - a; t = ((p - a) @ d) / (d @ d)
            lo, hi = (-9 if i == 0 else 0), (9 if i == len(chain) - 2 else 1)
            c = np.clip(t, lo, hi); r = np.linalg.norm(p - a - c[:, None] * d, axis=1)
            m = r < best; best[m] = r[m]; at[m] = i + c[m]; axis[m] = unit(d)
        return at, axis

    def places(self, p, arm_w):
        J = self.J
        side = np.where(p[:, 0] > 0, "l", "r")
        m = p.copy(); m[:, 0] = np.abs(m[:, 0])
        arm, aa = self.limb(m, [J["upperarm_l"], J["forearm_l"], J["hand_l"]])
        leg, la = self.limb(m, [J["thigh_l"], J["calf_l"], J["foot_l"]])
        for ax in (aa, la):
            ax[:, 0] *= np.where(p[:, 0] > 0, 1, -1)
        on_arm = arm_w > .5
        axis = np.where(on_arm[:, None], aa, np.where((p[:, 1] < J["thigh_l"][1] - .04)[:, None], la, np.array([0, 1.0, 0])))
        del side
        return dict(arm=arm, leg=leg, on_arm=on_arm, axis=axis)


@functools.lru_cache(None)
def dummy(sex):
    return Dummy(0 if sex == "f" else 8)


class Piece:
    """A shell under work: points p, triangles t, and what is known of each point (own body weights w, arm share)."""

    def __init__(self, d, keep, smooth=8, gap=.004, widen=None):
        self.d = d
        S = d.S
        head = d.J["neck"][1] + .06 * S
        t = d.tri[(d.p[d.tri][:, :, 1] < head).all(1)]
        t, p, w, arm = compact(t, d.p, d.w, d.arm_w)
        A = adjacency(t, len(p))
        s = p.copy()
        for _ in range(smooth):
            s += .5 * (A @ s - s)
        n = normals(s, t)
        inward = np.maximum(((p - s) * n).sum(1), 0)
        for _ in range(6):
            inward = np.maximum(inward, A @ inward)
        s += n * (inward + gap)[:, None]
        if widen is not None:
            s = self.widened(s, arm, *widen); y = d.J["pelvis"][1]; self.mould = (widen[0], (widen[1] - y) / S, (widen[2] - y) / S)
        self.p, self.t, self.w, self.arm = s, t, w, arm
        for f in keep:
            v = f(self)
            self.p, self.t, (self.w, self.arm), _ = cut(self.p, self.t, v, [self.w, self.arm[:, None]])
            self.arm = self.arm[:, 0]
        self.tidy()
        self.extra = np.zeros(len(self.p), bool)  # added below a border: further from the body

    def widened(self, p, arm, slope, top, low):
        """Cloth hangs from the widest place above it: hollows of the trunk are bridged, all round and downwards."""
        J, S = self.d.J, self.d.S
        zc = J["spine_02"][2] + .012 * S
        ny, na = 120, 96
        ys = np.linspace(top, low, ny)
        m = (arm < .3) & (p[:, 1] < top + .02) & (p[:, 1] > low - .02)
        q = p[m]
        R = np.zeros((ny, na)); u = np.linspace(-np.pi, np.pi, na, endpoint=False)
        dirs = np.stack([np.sin(u), np.cos(u)], 1)
        for i, y in enumerate(ys):
            b = q[np.abs(q[:, 1] - y) < .012]
            if len(b) < 8:
                R[i] = R[i - 1]; continue
            xz = b[:, [0, 2]] - [0, zc]
            sup = (xz @ dirs.T).max(0)  # support of the slice: its hull
            c = np.cos(u[:, None] - u[None])
            R[i] = np.where(c > .2, sup[None] / np.maximum(c, .2), 9).min(1)
        fall_ = (ys[0] - ys[1]) * slope
        for i in range(1, ny):
            hung = R[i - 1] - fall_
            for _ in range(2):  # what hangs from one place spreads as it falls: no ridge runs down from the chest
                hung = .5 * hung + .25 * (np.roll(hung, 1) + np.roll(hung, -1))
            R[i] = np.maximum(R[i], hung)
        # the mould has no corner where the cloth leaves the chest: evened out widely, then let out again until the body fits in
        def even(R, up, round_):
            for _ in range(up):
                R[1:-1] = .5 * R[1:-1] + .25 * (R[2:] + R[:-2])
            for _ in range(round_):
                R = .5 * R + .25 * (np.roll(R, 1, 1) + np.roll(R, -1, 1))
            return R
        E = even(R.copy(), 60, 14)
        for _ in range(6):
            E = E + even(np.maximum(R - E, 0) * 1.5, 30, 8)
        R = E
        a = np.arctan2(p[:, 0], p[:, 2] - zc)
        fa = (a + np.pi) / (2 * np.pi) * na; i0 = np.floor(fa).astype(int) % na; ka = fa - np.floor(fa)
        fy = np.clip((top - p[:, 1]) / (top - low), 0, 1) * (ny - 1); j0 = np.minimum(fy.astype(int), ny - 2); ky = fy - j0
        r = lambda j, i: R[j, i % na]
        want = (r(j0, i0) * (1 - ka) + r(j0, i0 + 1) * ka) * (1 - ky) + (r(j0 + 1, i0) * (1 - ka) + r(j0 + 1, i0 + 1) * ka) * ky
        have = np.hypot(p[:, 0], p[:, 2] - zc)
        k = step(top, top - .07 * S, p[:, 1]) * step(low - .03, low, p[:, 1]) * (1 - step(.15, .6, arm))
        d_ = want - have; grow = 1 + (np.where(d_ > 0, d_, 0) / np.maximum(have, 1e-6)) * k  # where the body stands out of the mould it is let through later, by the gap alone
        out = p.copy(); out[:, 0] *= grow; out[:, 2] = zc + (p[:, 2] - zc) * grow
        return out

    def refine(self):
        """Four faces from each; the cloth and the shell it is measured on stay smooth."""
        e = np.sort(np.concatenate([self.t[:, [0, 1]], self.t[:, [1, 2]], self.t[:, [2, 0]]]), 1)
        u, inv = np.unique(e, axis=0, return_inverse=True); inv = inv.reshape(-1); n = len(self.p); m = len(self.t)
        a, b, c = n + inv[:m], n + inv[m:2 * m], n + inv[2 * m:]
        t = self.t
        self.t = np.concatenate([np.stack([t[:, 0], a, c], 1), np.stack([a, t[:, 1], b], 1), np.stack([c, b, t[:, 2]], 1), np.stack([a, b, c], 1)])
        mid = lambda x: np.concatenate([x, .5 * (x[u[:, 0]] + x[u[:, 1]])])
        for k in ("p", "w", "arm", "shell"):
            setattr(self, k, mid(getattr(self, k)))
        self.extra = np.concatenate([self.extra, self.extra[u].all(1)])
        A = adjacency(self.t, len(self.p)); edge = np.zeros(len(self.p), bool)
        for l in loops(self.t):
            edge[l] = True
        for x in (self.p, self.shell):
            for s in (.5, -.52):
                x[:] = np.where(edge[:, None], x, x + s * (A @ x - x))
        return self

    def tidy(self):
        """Keeps the largest piece of cloth and evens the borders."""
        n = len(self.p)
        a = np.concatenate([self.t[:, 0], self.t[:, 1]]); b = np.concatenate([self.t[:, 1], self.t[:, 2]])
        k, lab = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)
        big = np.bincount(lab[self.t[:, 0]]).argmax()
        self.t, self.p, self.w, self.arm = compact(self.t[lab[self.t[:, 0]] == big], self.p, self.w, self.arm)
        for l in loops(self.t):
            for _ in range(6):
                x = self.p[l]; self.p[l] = x + .5 * (.5 * (np.roll(x, 1, 0) + np.roll(x, -1, 0)) - x)

    def flare(self, limb, radius):
        """Room round the arms or the legs: radius(t) metres from the limb's axis, at least."""
        J, S = self.d.J, self.d.S
        chain = [J[k] for k in (("upperarm_l", "forearm_l", "hand_l") if limb == "arm" else ("thigh_l", "calf_l", "foot_l"))]
        m = self.p.copy(); sx = np.where(m[:, 0] > 0, 1.0, -1.0); m[:, 0] = np.abs(m[:, 0])
        t, ax = self.d.limb(m, chain)
        i = np.clip(t.astype(int), 0, 1); a = np.array(chain)[i]; b = np.array(chain)[i + 1]
        c = a + (b - a) * (np.where(t < 0, t, t - i))[:, None]
        off = m - c; r = np.linalg.norm(off, axis=1)
        want = np.array([radius(x) for x in t]) * S
        k = step(.25, .75, self.arm) * step(.10, .45, t) if limb == "arm" else step(.16, .42, t) * (self.arm < .4)
        if limb == "arm":  # the side of a sleeve that lies at the trunk when the arm hangs has no room to spare; its fullness goes outwards and behind
            u = off / np.maximum(r, 1e-6)[:, None]; inn = unit(np.cross(np.stack([np.abs(ax[:, 0]), ax[:, 1], ax[:, 2]], 1), np.array([0, 0, 1.0]))); inn = inn * np.where(inn[:, 1:2] > 0, -1, 1); side = (u * inn).sum(1); close = step(-.55, .55, side) * step(1.75, 1.25, t); want = want * (1 - close) + np.minimum(want, r + .006 * S) * close
        g = 1 + (np.maximum(want, r) / np.maximum(r, 1e-6) - 1) * k
        m = c + off * g[:, None]
        if limb == "leg":
            m[:, 0] = np.maximum(m[:, 0], .004)  # the legs do not meet
        m[:, 0] *= sx
        self.p = m
        return self

    @property
    def at(self):
        return self.d.places(self.p, self.arm)

    def loop(self, where):
        """The border whose middle is the best for `where` (a function of the middle)."""
        ls = [l for l in loops(self.t) if len(l) > 12]
        return min(ls, key=lambda l: where(self.p[l].mean(0)))

    def extend(self, loop, rings, path, weights=None):
        """New cloth from a border: ring k (1..rings) lies at path(places of the border, k/rings)."""
        n0, m = len(self.p), len(loop)
        p0 = self.p[loop]
        new = np.concatenate([path(p0, (k + 1) / rings) for k in range(rings)])
        idx = np.concatenate([np.asarray(loop)[None], n0 + np.arange(rings * m).reshape(rings, m)])
        a, b = idx[:-1], idx[1:]
        a1, b1 = np.roll(a, -1, 1), np.roll(b, -1, 1)
        t = np.concatenate([np.stack([a1, a, b], -1).reshape(-1, 3), np.stack([a1, b, b1], -1).reshape(-1, 3)])
        self.p = np.concatenate([self.p, new]); self.t = np.concatenate([self.t, t])
        self.w = np.concatenate([self.w, np.tile(self.w[loop], (rings, 1))]); self.arm = np.concatenate([self.arm, np.tile(self.arm[loop], rings)])
        self.extra = np.concatenate([self.extra, np.ones(rings * m, bool)])
        return idx

    def drape(self, around=1.08, along=1.02, gap=.004, hold=None, stiff=.9, bend=.12, steps=160, gravity=.00022, local=None, friction=.35, seed=3, inner=7, noise=.0006):
        """Gives the cloth its room (rest lengths longer than the shell's) and lets it fall."""
        if not hasattr(self, "shell") or len(self.shell) != len(self.p):
            self.shell = self.p.copy()
        e, o = edges(self.t)
        v = self.shell[e[:, 1]] - self.shell[e[:, 0]]
        l = np.linalg.norm(v, axis=1)
        ax = self.d.places(self.shell, self.arm)["axis"][e[:, 0]]
        c = np.abs((unit(v) * ax).sum(1))
        x = np.full(len(self.p), float(around)); y = np.full(len(self.p), float(along))
        if local is not None:
            x, y = local(self, x, y)
        ex, ey = x[e].mean(1), y[e].mean(1)
        rest = l * np.sqrt((c * ey) ** 2 + (1 - c * c) * ex ** 2)
        two = o[:, 1] >= 0
        b = o[two]
        # an open book of two faces wants to lie flat
        bl = np.linalg.norm(self.shell[b[:, 0]] - self.shell[b[:, 1]], axis=1) * np.sqrt(ex * ey)[two]
        r = np.random.default_rng(seed)
        k = r.permutation(len(e)); kb = r.permutation(len(b))
        h = np.zeros(len(self.p)) if hold is None else hold(self)
        g = np.full(len(self.p), float(gap)) if not callable(gap) else gap(self)
        p = self.p + r.normal(0, noise, self.p.shape)
        self.p = fall(p, e[k], rest[k], np.full(len(e), stiff), b[kb], bl[kb], bend, self.d.D, self.d.low, g, h, self.p.copy(), steps, inner, self.weight(gravity), friction, .93)
        return self

    def ease(self, hold=None, rounds=60, sharp=.60, gap=.004):
        """Opens the places where the cloth fell over itself: a fold may be deep, but it does not turn under."""
        turned = getattr(self, "turned", np.zeros(len(self.p), bool))
        t = self.t[~turned[self.t].any(1)]
        A = adjacency(self.t, len(self.p)); fixed = turned.copy()
        for l in loops(t):
            fixed[l] = True
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); f = np.tile(np.arange(len(t)), 3)
        o = np.lexsort((e[:, 1], e[:, 0])); e, f = e[o], f[o]
        two = np.flatnonzero((e[1:] == e[:-1]).all(1)); pair, line = np.stack([f[two], f[two + 1]], 1), e[two]
        free = 1.0 if hold is None else 1 - np.clip(hold(self) * 3, 0, 1)
        for _ in range(8 if hold is not None else 0):
            free = np.minimum(free, A @ free)
        for _ in range(rounds):
            v = self.p[t]; n = unit(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]))
            bad = (n[pair[:, 0]] * n[pair[:, 1]]).sum(1) < sharp
            if not bad.any():
                break
            w = np.zeros(len(self.p)); w[line[bad].reshape(-1)] = 1
            for _ in range(3):
                w = np.maximum(w, .75 * (A @ w))
            w[w < .12] = 0; w = w * free
            self.p = np.where(fixed[:, None], self.p, self.p + .5 * w[:, None] * (A @ self.p - self.p))
            self.clear(gap, w > 0)
        return self

    def clear(self, gap, which):
        """No point of the cloth nearer to the skin than the gap."""
        at = lambda x: ndimage.map_coordinates(self.d.D, ((x - self.d.low) / CELL).T, order=1, mode="nearest")
        x = self.p[which]; d = at(x); gap = gap[which] if np.ndim(gap) else np.full(len(x), float(gap)); near = d < gap
        if near.any():
            y = x[near]; h = CELL * .5
            g = unit(np.stack([at(y + h * u) - at(y - h * u) for u in np.eye(3)], 1))
            x[near] = y + g * (gap[near] - d[near])[:, None]; self.p[which] = x

    def weight(self, gravity):
        """Where the weight of each point draws. People live with their arms down, not spread as they stand on the dummy: a sleeve hangs towards the hand and its fullness stays round the arm, not below it."""
        J = self.d.J; w = np.zeros_like(self.p); w[:, 1] = -1; a = self.d.places(self.shell, self.arm); k = step(.25, .85, self.arm) * step(-.05, .25, a["arm"]); s = np.where(self.shell[:, 0] > 0, 1.0, -1.0)
        ax = unit(J["hand_l"] - J["upperarm_l"]); w = w * (1 - k[:, None]) + k[:, None] * np.stack([ax[0] * s, np.full(len(s), ax[1]), np.full(len(s), ax[2])], 1); return w * gravity

    def soften(self, rounds=2, k=.4):
        A = adjacency(self.t, len(self.p))
        b = np.zeros(len(self.p), bool)
        for l in loops(self.t):
            b[l] = True
        for _ in range(rounds):
            self.p = np.where(b[:, None], self.p, self.p + k * (A @ self.p - self.p))
        return self
