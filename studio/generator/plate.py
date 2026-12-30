"""plate.py [garment ...] : the back of a jacket is of stiff cloth: it has long, wide folds, no crumples. The fall of the cloth had left it bent by sixty degrees between faces of five centimetres, over the shoulder blades and below the arms.
Solved in one go as a thin plate over the pattern, so that the picture of the cloth does not stretch: what is longer than `LONG` stays, shorter bends go. Fronts, collar, lapels, buttons and shirt keep their place. Nobody's skin comes nearer than ROOM.
The picture of folds loses there most of the crumples it was measured with; seams keep theirs. Once per garment (flag "plate"), before collar.py."""
import os
import sys

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
from scipy.sparse.linalg import splu

import clear
import compose
import hems
import pack
import paths

LONG, ROOM = .20, .0055


def stiff(uv, T, t, n):
    """The Laplacian of the flat pattern, sewn together at the seams, and how much cloth belongs to each point."""
    U = uv[T]; e = [U[:, 2] - U[:, 1], U[:, 0] - U[:, 2], U[:, 1] - U[:, 0]]; A = np.abs(e[0][:, 0] * e[1][:, 1] - e[0][:, 1] * e[1][:, 0]) / 2; A = np.maximum(A, 1e-7); I, J, V = [], [], []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        w = np.clip(-(e[i] * e[j]).sum(1) / (2 * A) / 2, .02, 4.0); I += [t[:, i], t[:, j], t[:, i], t[:, j]]; J += [t[:, j], t[:, i], t[:, i], t[:, j]]; V += [-w, -w, w, w]
    m = np.zeros(n); np.add.at(m, t.reshape(-1), np.repeat(A / 3, 3)); return sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n, n)), np.maximum(m, 1e-7)


def main(name):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a); T = a["index"].astype(int); uv = a["uv"] / 65535 * h["metres"]; off = {k: a["fit_" + k] * h["step"] for k in clear.WEARERS if "fit_" + k in a}
    if h.get("plate"):
        return print(name, "has been done")
    for fit in off:
        w0 = clear.WEARERS[fit][0]; at = lambda w: np.asarray(compose.garment_points({**a, "fit_" + fit: off[fit] / h["step"]}, h, fit, clear.body(w)[0])); P = at(w0); J = clear.body(w0)[0].joints; S = J[43, 1] / .84; first, one = hems.welded(P); t = one[T]; part = cg.connected_components(sp.csr_matrix((np.ones(t.size), (t.ravel(), np.roll(t, 1, 1).ravel())), (len(first),) * 2), False)[1][t[:, 0]]; mine = part == np.bincount(part).argmax()
        ids = np.unique(t[mine]); new = np.full(len(first), -1); new[ids] = np.arange(len(ids)); tt = new[t[mine]]; Q = P[first][ids]; L, m = stiff(uv, T[mine], tt, len(ids)); r, _ = hems.rows(tt); edge = np.zeros(len(ids), bool); edge[r[:, :2]] = True
        from scipy.spatial import cKDTree
        d = cKDTree(Q[edge]).query(Q)[0]; x = np.abs(Q[:, 0]); y = Q[:, 1]; z = Q[:, 2] - J[26, 2]; free = compose.step(.050, .005, z) * compose.step(.004, .030, d) * compose.step(.31 * S, .25 * S, x) * compose.step(J[43, 1] - .24 * S, J[43, 1] - .16 * S, y)
        hold = m * ((2 * np.pi / LONG) ** 4 + 4e9 * (1 - free) ** 3); K = splu((L.T @ sp.diags(1 / m) @ L + sp.diags(hold)).tocsc()); was = Q.copy(); base = Q
        for turn in range(5):
            X = np.stack([K.solve(hold * base[:, i]) for i in range(3)], 1); go = np.zeros((len(P), 3)); back = new[one]; k = back >= 0; go[k] = (X - was)[back[k]]; keep = off[fit].copy(); off[fit] = keep + go; push = np.zeros((len(P), 3))
            for w in clear.WEARERS[fit]:
                g, way = clear.gap(at(w), w); lack = np.where(k & (g > -.05), np.clip(ROOM - g, 0, .05), 0); v = way * lack[:, None]; push = np.where((lack > np.linalg.norm(push, axis=1))[:, None], v, push)
            p = np.zeros((len(ids), 3)); c = np.zeros(len(ids)); np.add.at(p, back[k], push[k]); np.add.at(c, back[k], 1); p = p / c[:, None] * free[:, None]; worst = np.linalg.norm(p, axis=1).max()
            if worst < 6e-4 or turn == 4:
                break
            off[fit] = keep; base = base + p * 1.5  # where it would touch somebody the plate is held further out, and stays smooth
        n = lambda Q: (lambda c: c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12))(np.cross(Q[tt[:, 1]] - Q[tt[:, 0]], Q[tt[:, 2]] - Q[tt[:, 0]])); e = np.sort(np.stack([tt, np.roll(tt, -1, 1)], 2).reshape(-1, 2), 1); o = np.lexsort((e[:, 1], e[:, 0])); q = np.repeat(np.arange(len(tt)), 3)[o]; same = np.flatnonzero((e[o][1:] == e[o][:-1]).all(1)); ok = free[tt].min(1)[q[same]] > .8; bent = lambda N: int((np.degrees(np.arccos(np.clip((N[q[same]] * N[q[same + 1]]).sum(1), -1, 1)))[ok] > 35).sum())
        if fit == next(iter(off)):
            loose = np.where(k, free[np.maximum(back, 0)], 0)
        print("%-14s %s bends over 35 degrees on the back: %d -> %d; moved by %.0f mm at most, still %.1f mm too near" % (name, fit, bent(n(was)), bent(n(X)), np.linalg.norm(X - was, axis=1).max() * 1000, worst * 1000))
    F = cv2.imread(f[:-7] + "_fold.png"); n = len(F); ease = np.zeros((n, n), "f4"); U = np.stack([a["uv"][:, 0] / 65535 * n, (1 - a["uv"][:, 1] / 65535) * n], 1)
    for x in T[loose[T].min(1) > .02]:
        lo = np.maximum(np.floor(U[x].min(0)).astype(int) - 1, 0); hi = np.minimum(np.ceil(U[x].max(0)).astype(int) + 2, n); gx, gy = np.meshgrid(np.arange(lo[0], hi[0]) + .5, np.arange(lo[1], hi[1]) + .5); A, B, C = U[x]; det = (B[0] - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (B[1] - A[1])
        if abs(det) < 1e-9:
            continue
        v = ((gx - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (gy - A[1])) / det; w = ((B[0] - A[0]) * (gy - A[1]) - (gx - A[0]) * (B[1] - A[1])) / det; ok = (v > -.02) & (w > -.02) & (v + w < 1.02); s = ease[lo[1]:hi[1], lo[0]:hi[0]]; s[ok] = ((1 - v - w) * loose[x[0]] + v * loose[x[1]] + w * loose[x[2]])[ok]
    far = cv2.distanceTransform((ease > .02).astype("u1"), cv2.DIST_L2, 5) / n * h["metres"]; ease = (ease * np.clip((far - .010) / .010, 0, 1) * .75)[..., None]; F = np.concatenate([F[..., :1], np.round(128 + (F[..., 1:].astype("f4") - 128) * (1 - ease)).astype("u1")], 2); cv2.imwrite(f[:-7] + "_fold.png", F, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    h["step"] = max(h["step"], float(max(np.abs(v).max() for v in off.values()) / 32700)); h["plate"] = True
    for k, v in off.items():
        a["fit_" + k] = np.round(v / h["step"]).astype("i2")
    h.pop("arrays"); pack.write(f, a, **h)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["blazer", "blazer_fitted", "coat"]:
        main(name)
