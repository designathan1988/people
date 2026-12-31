"""pressed.py [garment ...] : irons a garment. Where a garment of one layer is folded sharper than SHARP as it hangs on somebody who stands, it was crumpled when it was sewn (at necklines, under arms, beside seams): just there it is made even, thread by
thread, until it is not. An edge is evened along itself, and no point goes further than FAR.
Its pictures as well: where the drawn folds (_fold) lean further than LEAN they are crumples too, and what is round them goes on over them, in the shade (_info) likewise. Necklines, hems and cuffs are made to run evenly, once (`pressed` in the head). Not for what is folded on purpose: collars, plackets, lapels, hoods. May run again: what is smooth stays. outside.py after it."""
import os
import sys

import cv2
import numpy as np
import scipy.sparse as sp

import compose
import outside
import pack
import paths

SHARP, FAR, LEAN, CORNER = 60., .015, .60, 40.; FOLDED = ("blazer", "blazer_fitted", "coat", "denim_jacket", "hoodie", "polo", "shirt", "shirt_fitted", "shirt_short", "track_jacket")


def even(n, e):
    A = sp.coo_matrix((np.ones(len(e)), e.T), (n, n)).tocsr(); A = ((A + A.T) > 0).astype(float); return A, np.maximum(np.asarray(A.sum(1)).ravel(), 1)


def main(name):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a); T = a["index"].astype(int); told = []; changed = False; done = h.get("pressed", "")
    for fit, who in outside.WEARERS.items():
        if "fit_" + fit not in a:
            continue
        P = np.asarray(compose.garment_points(a, h, fit, outside.body(who[len(who) // 2])[0]), float); one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); n = one.max() + 1; Q = np.zeros((n, 3)); Q[one] = P; start = Q.copy(); t = one[T]; t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1); of = np.tile(np.arange(len(t)), 3); key = e[:, 0] * n + e[:, 1]; o = np.argsort(key, kind="stable"); two = np.flatnonzero(key[o][1:] == key[o][:-1]); f1, f2, E = of[o[two]], of[o[two + 1]], e[o[two]]; u, c = np.unique(key, return_counts=True); rim = np.stack([u[c == 1] // n, u[c == 1] % n], 1); on = np.zeros(n, bool); on[rim] = True
        A, d = even(n, e); R, r = even(n, rim) if len(rim) else (A, d); many = []
        for turn in range(80):
            N = np.cross(Q[t[:, 1]] - Q[t[:, 0]], Q[t[:, 2]] - Q[t[:, 0]]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); bad = (N[f1] * N[f2]).sum(1) < np.cos(np.radians(SHARP)); many.append(int(bad.sum()))
            if not bad.any():
                break
            w = np.zeros(n); w[E[bad]] = 1; w = np.maximum(w, .5 * ((A @ w) > 0)); mean = np.where(on[:, None], (R @ Q) / r[:, None], (A @ Q) / d[:, None]); Q += (.5 * w)[:, None] * (mean - Q); go = Q - start; l = np.linalg.norm(go, axis=1); Q = start + go * np.minimum(1, FAR / np.maximum(l, 1e-9))[:, None]
        jag = 0.
        if len(rim) and "hem" not in done:  # necklines, hems and cuffs run evenly (Taubin: they do not get shorter by it); a corner that is one over CORNER along the edge stays; the cloth beside goes along by half
            line = (np.bincount(rim.ravel(), minlength=n) == 2); far = Q.copy(); K = (R.multiply(1 / r[:, None])).tocsr()
            for _ in range(6):
                far = np.where(line[:, None], K @ far, far)
            nb = R.indices[np.repeat(R.indptr[:-1], 1)[line]], R.indices[(R.indptr[:-1] + 1)[line]]; d1, d2 = far[line] - far[nb[0]], far[nb[1]] - far[line]; turn = np.zeros(n); turn[line] = np.degrees(np.arccos(np.clip((d1 * d2).sum(1) / np.maximum(np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1), 1e-12), -1, 1))); held = ~line | (turn > CORNER); held |= (R @ held.astype(float)) > 0; X = Q.copy()
            for _ in range(10):
                for k in (.5, -.52):
                    X = np.where(held[:, None], X, X + k * (K @ X - X))
            D = X - Q; l = np.linalg.norm(D, axis=1); D *= np.minimum(1, .008 / np.maximum(l, 1e-9))[:, None]; jag = np.linalg.norm(D, axis=1).max() * 1000; beside = (A @ D) / np.maximum(A @ on.astype(float), 1)[:, None] * .5; Q = Q + np.where(on[:, None], D, beside)
        go = Q - start; go[np.linalg.norm(go, axis=1) < h["step"] / 2] = 0; told.append(f"{fit} {many[0]} -> {many[-1]} ({np.linalg.norm(go, axis=1).max() * 1000:.0f} mm, {(np.linalg.norm(go, axis=1) > .001).sum()} points; edge {jag:.0f} mm)")
        if go.any():
            changed = True; a["fit_" + fit] = np.round((a["fit_" + fit] * h["step"] + go[one]) / h["step"]).astype(a["fit_" + fit].dtype)
    print(f"{name:14}", *told, sep="  ", flush=True)
    if changed:
        h.pop("arrays"); h["pressed"] = "hem"; pack.write(f, a, **h)


def pictures(name):
    f = os.path.join(paths.PEOPLE, "outfits", name); fold, info = cv2.imread(f + "_fold.png", -1), cv2.imread(f + "_info.png", -1); n = fold[..., :3].astype("f4") / 127.5 - 1; knob = fold[..., 0] < 64; bad = (np.hypot(n[..., 1], n[..., 2]) > LEAN) & ~knob; k = max(3, len(fold) // 340)
    wide = cv2.dilate(bad.astype("u1"), np.ones((k, k), "u1")).astype(bool) & ~knob; w = (~wide & ~knob).astype("f4"); blur = lambda x: cv2.GaussianBlur(x, (0, 0), 2.2 * k); there = blur(w); soft = np.clip(cv2.GaussianBlur(wide.astype("f4"), (0, 0), .5 * k) * 1.6, 0, 1); soft[knob | (there < .02)] = 0
    for c in range(3):
        n[..., c] = n[..., c] * (1 - soft) + blur(n[..., c] * w) / np.maximum(there, .02) * soft
    big = soft if info.shape == fold.shape[:2] + info.shape[2:] else cv2.resize(soft, info.shape[1::-1]); wi = cv2.resize(w, info.shape[1::-1]); shade = info[..., 2].astype("f4"); kb = 2.2 * k * info.shape[0] / len(fold); info[..., 2] = np.round(shade * (1 - big) + cv2.GaussianBlur(shade * wi, (0, 0), kb) / np.maximum(cv2.GaussianBlur(wi, (0, 0), kb), .02) * big)
    l = np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6); out = fold.copy(); m = soft > 0; out[..., :3][m] = np.round((n / l * 127.5 + 127.5)[m]); cv2.imwrite(f + "_fold.png", out); cv2.imwrite(f + "_info.png", info); print(f"{name:14} crumples drawn on {bad.mean() * 100:.1f} % of the cloth", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or [n[:-7] for n in sorted(os.listdir(os.path.join(paths.PEOPLE, "outfits"))) if n.endswith(".people")]:
        if name not in FOLDED and pack.read(os.path.join(paths.PEOPLE, "outfits", name + ".people"))[0]["slot"] in ("top", "bottom", "full"):
            main(name); pictures(name)
