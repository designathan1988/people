"""pony.py : the ponytail is really tied. Hair lies on the head as far as a small knot at its back; from there the tail falls by its own weight.

Once a file, after sleek.py and before build_crowd.py; the skins for afar are made again from the same strands."""
import os

import numpy as np

import build_hair as bh
import build_scan_hair as bs
import comb
import hair_hull
import pack
import paths

C = np.array([0, 4.5, -.5]); UP = 7.6  # middle of the head, and how high the knot sits, centimetres
KNOT = .95; OFF = 1.15  # half the width of the knot, and how far its middle is from the skin


def skin(D, X):
    """How far points are from the head, and the way out."""
    X = X.reshape(-1, 3); g = np.zeros(3); d = np.empty(len(X)); n = np.empty((len(X), 3))
    for i, x in enumerate(X):
        d[i] = bh.away(D, bh.LOW, bh.CELL, x, g); n[i] = g
    return d, n


def tail(length, m):
    """The middle line of the tail and the directions across it: out from the head a little, then down."""
    s = np.linspace(0, length, m); a = np.radians(-18 + 104 * (1 - np.exp(-s / 2.6))); d = np.stack([0 * a, -np.sin(a), -np.cos(a)], 1); p = np.concatenate([np.zeros((1, 3)), np.cumsum((d[1:] + d[:-1]) * .5 * np.diff(s)[:, None], 0)]); return s, p, np.array([1.0, 0, 0]), np.stack([0 * a, np.cos(a), -np.sin(a)], 1)


def gathered(head, D, root, length, m, seeds, layer):
    """Paths of m points from every root over the head, through the knot, down the tail; length: how much of each is tail."""
    z = np.linspace(-6, -14, 400); d, _ = skin(D, np.stack([0 * z, 0 * z + UP, z], 1)); T = np.array([0, UP, z[np.argmin(np.abs(d - OFF))]]); n = len(root)
    r0 = np.linalg.norm(root - C, axis=1); u0 = (root - C) / r0[:, None]; k = T - C; k /= np.linalg.norm(k); w = np.arccos(np.clip(u0 @ k, -1, 1)); many = 24; t = np.linspace(0, 1, many)[None, :, None]; sw = np.sin(w)[:, None, None]
    U = (np.sin((1 - t) * w[:, None, None]) * u0[:, None] + np.sin(t * w[:, None, None]) * k) / np.maximum(sw, 1e-3); U /= np.linalg.norm(U, axis=2, keepdims=True)
    side = u0 - (u0 @ k)[:, None] * k; side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-3)  # hair from above comes in at the top of the knot, from below at its foot
    a = np.arctan2(side @ np.array([0, 1.0, 0]), side[:, 0]); deep = np.sqrt(np.clip(.25 + .75 * layer, 0, 1)); disc = np.stack([np.cos(a), np.sin(a)], 1) * deep[:, None]
    X = C + U * r0[:, None, None]; lift = .06 + .55 * layer[:, None] * np.sin(np.pi * np.clip(t[0, :, 0], 0, 1))[None] ** .7
    for _ in range(4):  # on the skin, as high above it as its layer
        d, g = skin(D, X); X += (g * (lift.reshape(-1) - d)[:, None]).reshape(X.shape); X[:, 0] = root
    end = T + disc[:, :1] * KNOT * np.array([1.0, 0, 0]) + disc[:, 1:] * KNOT * np.array([0, 1.0, 0]); e = bh.step(.62, 1, t[..., 0])[..., None]; X = X * (1 - e) + (X + (end[:, None] - X[:, -1:])) * e; X[:, -1] = end
    d, g = skin(D, X); X += (g * np.maximum(.05 - d, 0)[:, None]).reshape(X.shape); X[:, 0] = root
    s, p, across, over = tail(1.0, 40); long = length.max(); s, p, across, over = tail(long, 60); wide = KNOT * (1 + 1.0 * (1 - np.exp(-s / 5)) - .55 * bh.step(.55, 1, s / long)); wander = (seeds - .5) * .5
    Y = T + p[None] + disc[:, :1, None] * wide[None, :, None] * across + disc[:, 1:, None] * wide[None, :, None] * over[None] * .8 + np.concatenate([wander, wander[:, :1] * 0], 1)[:, None, [0, 2, 1]] * bh.step(2, 14, s)[None, :, None]
    out = np.empty((n, m, 3))
    for i in range(n):
        j = max(2, int(np.searchsorted(s, length[i]))); Z = np.concatenate([X[i], Y[i, 1:j + 1]]); q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Z, axis=0), axis=1))]); at = np.linspace(0, q[many - 1] + length[i] if q[-1] > q[many - 1] + length[i] else q[-1], m); out[i] = np.stack([np.interp(at, q, Z[:, c]) for c in range(3)], 1)
    for _ in range(2):
        out[:, 1:-1] = out[:, 1:-1] * .5 + (out[:, 2:] + out[:, :-2]) * .25
    return out


def main():
    head = bh.Head(); D = head.d.astype("f8")
    for name in ("ponytail", "ponytail_fringe"):
        f = os.path.join(paths.PEOPLE, "hair", name + ".people"); h, a = pack.read(f)
        if h.get("gathered") or h.get("groomed"):
            continue
        a = {k: np.array(v) for k, v in a.items()}; B, P = comb.strands(h, a); G = a["guides"].astype("f8") * h["step"]; r = np.random.default_rng(4); L = lambda X: np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1); back = lambda X: (X[:, -1, 2] < -9) & (L(X) > 14)
        gs = back(G[0]); ps = back(P); cut = lambda X: np.clip(L(X) - 17, 15, 34) * .86
        g = gathered(head, D, G[0, gs, 0], cut(G[0, gs]), G.shape[2], r.random((gs.sum(), 2)), r.random(gs.sum())); fat = g + (G[1] - G[0])[gs] * .25; G[0, gs], G[1, gs] = g, fat
        x = gathered(head, D, P[ps, 0].astype("f8"), cut(P[ps]), P.shape[1], r.random((ps.sum(), 2)), r.random(ps.sum())); P = P.astype("f8"); P[ps] = x
        # each strand follows the guides whose path is nearest its own
        from scipy.spatial import cKDTree
        m = P.shape[1]; key = lambda X, n: np.concatenate([X[:, 0] * 1.2, X[:, int(n * .3)], X[:, int(n * .6)], X[:, -1] * .5], 1); own = np.flatnonzero(gs); d, i = cKDTree(key(G[0, gs], G.shape[2])).query(key(P[ps], m), k=5); w = np.maximum(1 - d[:, :4] / d[:, 4:], 1e-3) ** 1.5 / (d[:, :4] + .4); w /= w.sum(1, keepdims=True)
        a["strand_guide"][ps] = own[i[:, :4]]; a["strand_share"][ps] = np.round(w * 65535); a["strand_seed"][ps, 3] = 255; a["guides"] = np.clip(np.round(G / h["step"]), -32767, 32767).astype("i2"); B, _ = comb.strands(h, a); a["shape"] = comb.packed(P - B).astype("u1"); a.update(bh.ties(head, bh.anchors(head), G[0]))
        for level, faces, lock in ((2, 900, 7.0), (3, 170, 13.0)):
            hp, ht, hu = hair_hull.hull(P, D, bh.LOW, bh.CELL, faces, lock, np.random.default_rng(level)); k = bh.ties(head, bh.anchors(head), hp); a.update({"hull_%d" % level: hp.astype("f4"), "hull_index_%d" % level: ht.astype("u4"), "hull_uv_%d" % level: hu.astype("f4"), "hull_tie_%d" % level: k["tie"], "hull_share_%d" % level: k["tie_share"]})
        h.pop("arrays", None); h["gathered"] = True; pack.write(f, a, **h); print(name, "strands", int(ps.sum()), "guides", int(gs.sum()), "of", len(P), G.shape[1], "off", np.abs(P - B).max().round(1))


if __name__ == "__main__":
    main()
