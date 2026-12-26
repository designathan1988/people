"""Takes the scribbles out of measured hair: strands that double back on themselves within a few millimetres are drawn smooth, root and tip where they were.

Curly cuts and braids stay as they are, but for their short hairs. Run after build_scan_hair.py and before build_crowd.py.
Usage: python3 comb.py [cut ...]"""
import glob
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

import pack
import paths
from build_hair import step

SHORT = 3.5  # centimetres
CURLY = ("afro", "curls", "curly", "braids", "roots", "beard", "buzz")


def strands(h, a):
    """Every strand's points at rest on the neutral head, and where its guides run, in centimetres."""
    G = a["guides"][0].astype("f4") * h["step"]; n, m = a["shape"].shape[:2]; share = a["strand_share"] / 65535.0; share /= share.sum(1, keepdims=True); part = a["strand_seed"][:, 3] / 255.0
    y = np.linspace(0, 1, m)[None] * part[:, None] * 19; i = np.minimum(y.astype(int), 18); f = (y - i)[..., None]; B = np.zeros((n, m, 3), "f4")
    for k in range(4):
        g = a["strand_guide"][:, k].astype(int)[:, None]; B += ((G[g, i] * (1 - f) + G[g, i + 1] * f) * share[:, k, None, None]).astype("f4")
    s = a["shape"].astype("f4"); return B, B + (s[..., :3] - 128) * np.exp2(s[..., 3:] * .05) * .02 / 127


def packed(o):
    big = np.abs(o).max(-1) + 1e-6; e = np.clip(np.ceil(np.log2(big / .02) / .05), 0, 255); q = np.round(o / (np.exp2(e * .05)[..., None] * .02 / 127)) + 128; return np.concatenate([np.clip(q, 0, 255), e[..., None]], -1).astype("u1")


def turns(X):
    d = np.diff(X, axis=1); l = np.linalg.norm(d, axis=2, keepdims=True); u = d / np.maximum(l, 1e-5); return np.degrees(np.arccos(np.clip((u[:, 1:] * u[:, :-1]).sum(-1), -1, 1))), l[..., 0]


def main():
    want = sys.argv[1:]
    for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "hair", "*.people"))):
        name = os.path.basename(f)[:-7]
        if want and name not in want or name.startswith(("roots", "beard")):
            continue
        h, a = pack.read(f)
        if "shape" not in a or h.get("combed") or h.get("groomed"):  # once only: a second time would shorten the down of the nape again
            continue
        a = {k: np.array(v) for k, v in a.items()}; B, X = strands(h, a); t, l = turns(X); before = (t > 40).sum(1); X0 = X.copy()
        for _ in range(0 if name.startswith(CURLY) else 60):
            t, _l = turns(X); w = np.pad(step(16, 42, t), ((0, 0), (1, 1))); w = np.maximum(w, .6 * np.maximum(np.roll(w, 1, 1), np.roll(w, -1, 1))); X[:, 1:-1] += ((X[:, 2:] + X[:, :-2]) * .5 - X[:, 1:-1]) * w[:, 1:-1, None] * .8
        # drawn smooth a hair takes the chord, and on the crown that runs through the skin: near the head none comes to lie lower than it did
        C = np.array([0, 4.5, -.5], "f4"); R0, R1 = (np.linalg.norm(Q - C, axis=2) for Q in (X0, X)); k_ = np.arange(X.shape[1])[None]; low = np.maximum(R0 - .02 - R1, 0) * (k_ < X.shape[1] * .45) * (X0[..., 1] > 1.5) * (R0 < 15); X = X + (X - C) / np.maximum(R1, 1e-3)[..., None] * low[..., None]
        if name.startswith(("bun", "ponytail")):  # what is drawn back lies smooth as far as the knot
            hold = step(.62, .40, np.linspace(0, 1, X.shape[1]))[None, 1:-1, None]
            R = np.linalg.norm(X - C, axis=2, keepdims=True); U = (X - C) / R  # height over the head and direction by themselves: a chord would sink into it
            for _ in range(24):
                for Q in (R, U):
                    Q[:, 1:-1] += ((Q[:, 2:] + Q[:, :-2]) * .5 - Q[:, 1:-1]) * hold * .7
            U /= np.linalg.norm(U, axis=2, keepdims=True); X[:, 1:-1] = np.where(hold > 0, (C + U * R)[:, 1:-1], X[:, 1:-1])
        # what is short is told from the guide that grows beside it: from one far off its few millimetres drown in the rounding
        size = np.linalg.norm(np.diff(X0, axis=1), axis=2).sum(1); few = np.flatnonzero(size < SHORT)
        if len(few):
            G = a["guides"][0].astype("f4") * h["step"]; near = cKDTree(G[:, 0]).query(X0[few, 0])[1]; S = X0[few]; e = np.linspace(0, 1, S.shape[1])[None, :, None]
            for _ in range(40):
                S[:, 1:-1] = (S[:, 2:] + S[:, :-2]) * .25 + S[:, 1:-1] * .5
            if h["style"].get("kind") == "fall":  # the down of the nape, which long hair no longer hides when it hangs by its own weight, is kept short
                nape = step(4.0, 1.5, S[:, :1, 1:2]) * step(4.5, 2.0, S[:, :1, 2:3]); S = S[:, :1] + (S - S[:, :1]) * (1 - .82 * nape)
            a["strand_guide"][few] = near[:, None]; a["strand_share"][few] = [65535, 0, 0, 0]; a["strand_seed"][few, 3] = 2; X[few] = S; B2, _ = strands(h, a); B[few] = B2[few]
        after = (turns(X)[0] > 40).sum(1); a["shape"] = np.where(((np.abs(X - X0).max((1, 2)) > 1e-4) | (size < SHORT))[:, None, None], packed(X - B), a["shape"]); head = {k: v for k, v in h.items() if k != "arrays"}; head["combed"] = True; pack.write(f, a, **head); print("%-22s short %5d scribbled %5d -> %4d of %d" % (name, len(few), (before > 1).sum(), (after > 1).sum(), len(X)))


if __name__ == "__main__":
    main()
