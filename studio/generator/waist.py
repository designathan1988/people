"""waist.py [garment ...] : two things for the trunk of tops and dresses, once a file.
1. Creases of the cloth's fall that the points are too coarse for: from one face to the next it bent by up to sixty degrees, and that shows as torn steps across the belly. They are evened out, in and out only, so that the
picture of the cloth stays where it lies; folds longer than some centimetres stay, and the fine ones are in the picture of folds.
2. It evens out which bones carry the cloth of tops and dresses round the waist. Their shares had been taken point by point from the skin beneath, which bends in one narrow line there; cloth that hangs over it
does not. Without this a trunk that leans or turns breaks the front into a row of small dents. Collars, sleeves and hems keep theirs. A body may change later."""
import glob
import os
import sys

import numpy as np
import scipy.sparse as sp

import compose
import hems
import pack
import paths

ARM = [9, 10, 18, 19, 51, 52, 5, 6]


def calm(a, P, T, J, metres=.06):
    first, one = hems.welded(P); t = one[T]; Q = P[first]; n = len(Q); S = J[43, 1] / .84; W = np.zeros((n, 53)); np.add.at(W, (np.arange(n)[:, None], a["bones"][first]), a["shares"][first] / a["shares"][first].sum(1, keepdims=True))
    e = np.unique(np.sort(np.stack([t, np.roll(t, -1, 1)], 2).reshape(-1, 2), 1), axis=0); e = e[e[:, 0] != e[:, 1]]; l = np.linalg.norm(Q[e[:, 0]] - Q[e[:, 1]], axis=1); w = 1 / np.maximum(l, .003); A = sp.csr_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)); A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A
    arm = W[:, ARM].sum(1) + W[:, 12:26].sum(1) + W[:, 28:40].sum(1); up = J[43, 1]; f = compose.step(up - .16 * S, up - .06 * S, Q[:, 1]) * compose.step(up + .20 * S, up + .10 * S, Q[:, 1]) * (1 - compose.step(.02, .25, arm)); step = np.median(l); k = int(round((metres / step) ** 2 * 2)); V = W.copy()
    for _ in range(min(k, 400)):
        V += (A @ V - V) * .6 * f[:, None]
    o = np.argsort(-V, 1)[:, :4]; s = np.take_along_axis(V, o, 1); s /= s.sum(1, keepdims=True); q = np.floor(s * 255).astype(int); q[:, 0] += 255 - q.sum(1); return o[one].astype("u1"), q[one].astype("u1"), float(np.abs(V - W).max(1)[f > .5].mean()) if (f > .5).any() else 0


def soft(P, T, J, name, rounds=14, wide=.022):
    """How far each point goes in or out. Taubin's two steps: what is longer than `wide` a few times over keeps its form and its size."""
    first, one = hems.welded(P); t = one[T]; Q = P[first].copy(); n = len(Q); S = J[43, 1] / .84; e = np.unique(np.sort(np.stack([t, np.roll(t, -1, 1)], 2).reshape(-1, 2), 1), axis=0); e = e[e[:, 0] != e[:, 1]]
    r, _ = hems.rows(t); edge = np.zeros(n, bool); edge[r[:, :2]] = True; d = np.full(n, 9.0); d[edge] = 0; l = np.linalg.norm(Q[e[:, 0]] - Q[e[:, 1]], axis=1)
    for _ in range(12):
        np.minimum.at(d, e[:, 0], d[e[:, 1]] + l); np.minimum.at(d, e[:, 1], d[e[:, 0]] + l)
    y = Q[:, 1]; x = np.abs(Q[:, 0]); f = compose.step(.006, .030, d) * compose.step(J[43, 1] - .22 * S, J[43, 1] - .14 * S, y) * compose.step(J[51, 1] - .10 * S, J[51, 1] - .18 * S, y) * compose.step(.25 * S, .19 * S, x)
    w = np.exp(-(l / wide) ** 2) + 1e-6; A = sp.csr_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)); A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A; start = Q.copy()
    for k in range(rounds * 2):
        c = np.cross(Q[t[:, 1]] - Q[t[:, 0]], Q[t[:, 2]] - Q[t[:, 0]]); N = np.zeros((n, 3)); np.add.at(N, t.reshape(-1), np.repeat(c, 3, 0)); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); L = ((A @ Q - Q) * N).sum(1); Q += N * (L * f * (.62 if k % 2 == 0 else -.64))[:, None]
    return (Q - start)[one]


if __name__ == "__main__":
    for name in sys.argv[1:] or [os.path.basename(f)[:-7] for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "outfits", "*.people")))]:
        f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a)
        if h["slot"] not in ("top", "full") or h.get("waist"):
            continue
        off = {}; T = a["index"].astype(int)
        for k, w in hems.WHO.items():
            if "fit_" + k in a:
                b = compose.Body(compose.cast()[w]["appearance"]); P = np.asarray(compose.garment_points(a, h, k, b)); go = soft(P, T, b.joints, name); off[k] = a["fit_" + k] * h["step"] + go; print("%-15s %s creases evened, by %.1f mm at most" % (name, k, np.linalg.norm(go, axis=1).max() * 1000))
        h["step"] = max(h["step"], float(max(np.abs(v).max() for v in off.values()) / 32700))
        for k, v in off.items():
            a["fit_" + k] = np.round(v / h["step"]).astype("i2")
        fit = next(k for k in hems.WHO if "fit_" + k in a); b = compose.Body(compose.cast()[hems.WHO[fit]]["appearance"]); a = dict(a); a["bones"], a["shares"], d = calm(a, np.asarray(compose.garment_points(a, h, fit, b)), a["index"].astype(int), b.joints); h.pop("arrays"); pack.write(f, a, **{**h, "waist": True}); print("%-15s shares moved by %.2f on the mean" % (name, d))
