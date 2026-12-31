"""shares.py [garment ...] : which bones carry each point of a garment, without a step from thread to thread. Once a file (`shares`).
A point keeps four bones. Where a fifth is as strong as the fourth, two neighbours kept different ones (the head here, an arm there), and a pose drew them apart by up to a centimetre: a tooth in a neckline, a kink in a
sleeve. Here shares are first blended a little along the cloth (by the length of the threads, over about WIDE metres), and then all lose as much as the fifth had: a bone comes in and goes out through nothing."""
import glob
import os
import sys

import numpy as np
import scipy.sparse as sp

import compose
import hems
import pack
import paths

WIDE, ROUNDS = .012, 6


def even(P, T, bones, shares):
    first, one = hems.welded(P); Q = P[first]; n = len(Q); t = one[T]; e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0); e = e[e[:, 0] != e[:, 1]]
    W = np.zeros((n, 53)); np.add.at(W, (np.arange(n)[:, None], bones[first].astype(int)), shares[first] / shares[first].sum(1, keepdims=True)); l = np.linalg.norm(Q[e[:, 0]] - Q[e[:, 1]], axis=1); w = np.exp(-(l / WIDE) ** 2) + .02; A = sp.csr_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)); A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A; alone = np.bincount(e.ravel(), minlength=n) == 0; V = W.copy()
    for _ in range(ROUNDS):
        V = np.where(alone[:, None], V, V + (A @ V - V) * .5)
    o = np.argsort(-V, 1); v = np.take_along_axis(V, o, 1); s = np.maximum(v[:, :4] - v[:, 4:5], 0); s /= s.sum(1, keepdims=True); q = np.floor(s * 255).astype(int); q[:, 0] += 255 - q.sum(1); b = np.where(q > 0, o[:, :4], 0); return b[one].astype("u1"), q[one].astype("u1")


def main(name):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a)
    if h.get("shares") or "bones" not in a or h["slot"] == "top" and (a.get("layer", np.zeros(1)) > 0).any():  # a shirt within a jacket keeps to the jacket as it was sewn
        return
    fit = next(k for k in "mfgb" if "fit_" + k in a); b = compose.Body(compose.cast()[hems.WHO[fit]]["appearance"]); old = np.zeros((len(a["uv"]), 53)); new = old.copy(); i = np.arange(len(old))[:, None]; np.add.at(old, (i, a["bones"].astype(int)), a["shares"] / 255.); a["bones"], a["shares"] = even(np.asarray(compose.garment_points(a, h, fit, b), float), a["index"].astype(int), a["bones"], a["shares"]); np.add.at(new, (i, a["bones"].astype(int)), a["shares"] / 255.)
    h.pop("arrays"); pack.write(f, a, **{**h, "shares": True}); print("%-15s shares moved by %.3f on the mean, %.2f at most" % (name, np.abs(new - old).sum(1).mean() / 2, np.abs(new - old).sum(1).max() / 2), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or [os.path.basename(f)[:-7] for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "outfits", "*.people")))]:
        if pack.read(os.path.join(paths.PEOPLE, "outfits", name + ".people"))[0]["slot"] in ("top", "bottom", "full"):
            main(name)
