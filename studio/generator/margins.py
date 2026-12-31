"""margins.py [garment ...] : the colour zones of a jacket's picture (_info, blue: jacket, shirt, tie) end at the pieces they belong to. What lies between two pieces of the pattern belongs to the nearer one; it had been given to the shirt, and from some metres
the edge of a lapel had white specks, for at an edge the picture is read a little beside the piece. May run again."""
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import pack
import paths


def main(name):
    f = os.path.join(paths.PEOPLE, "outfits", name); h, a = pack.read(f + ".people"); I = cv2.imread(f + "_info.png", -1); n = len(I); T = a["index"].astype(int); uv = a["uv"] / 65535. * n; uv[:, 1] = n - uv[:, 1]; L = a["layer"]; z = I[..., 0]

    def cover(F):
        m = np.zeros((n, n), "u1")
        for t in uv[F]:
            cv2.fillConvexPoly(m, np.round(t * 16).astype("i4"), 1, cv2.LINE_8, 4)
        return m > 0
    outer, inner = cover(T[L[T].max(1) == 0]), cover(T[L[T].min(1) > 0]); sure = outer & (z <= 64) & ~inner | inner & (z > 64) & ~outer; at = distance_transform_edt(~sure, return_distances=False, return_indices=True); new = z[at[0], at[1]]
    print(f"{name:14} {(new != z).sum()} points of the picture belong to another piece now"); I[..., 0] = new; cv2.imwrite(f + "_info.png", I)



def bands(name):
    """A band of another colour round a neck or a cuff runs all round, as wide as it is elsewhere: where the picture had left a piece of that edge out, it is drawn along it."""
    f = os.path.join(paths.PEOPLE, "outfits", name); h, a = pack.read(f + ".people"); I = cv2.imread(f + "_info.png", -1); n = len(I); T = a["index"].astype(int); uv = a["uv"] / 65535. * n; uv[:, 1] = n - uv[:, 1]; F = a["fit_" + next(k for k in "mfgb" if "fit_" + k in a)]; one = np.unique(np.c_[F, a["tie"][:, :1], a["tie_share"]] if "hang" in h else np.c_[F, a["tie"][:, :1]], axis=0, return_inverse=True)[1].reshape(-1); t = one[T]; m = one.max() + 1
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); c = np.concatenate([T[:, [0, 1, 2]], T[:, [1, 2, 0]], T[:, [2, 0, 1]]]); s = np.sort(e, 1); key, at, many = np.unique(s[:, 0] * m + s[:, 1], return_index=True, return_counts=True); e, c = e[at[many == 1]], c[at[many == 1]]; loop = connected_components(coo_matrix((np.ones(len(e)), e.T), (m, m)), False)[1][e[:, 0]]; z = I[..., 0].copy(); drawn = 0; at = lambda p: z[np.clip(p[..., 1], 0, n - 1).astype(int), np.clip(p[..., 0], 0, n - 1).astype(int)]
    A, B, C = uv[c[:, 0]], uv[c[:, 1]], uv[c[:, 2]]; along = (B - A) / np.maximum(np.linalg.norm(B - A, axis=1, keepdims=True), 1e-9); in_ = np.stack([-along[:, 1], along[:, 0]], 1); in_ *= np.sign(((C - A) * in_).sum(1))[:, None]; way = np.arange(2, n // 12); seen = at((A + B)[:, None] / 2 + in_[:, None] * way[None, :, None]); band = (seen > 64) & (seen <= 180); wide = np.where(band[:, :3].all(1), np.where(band.all(1), 0, band.argmin(1)), 0) + 2
    for k in np.unique(loop):
        mine = np.flatnonzero(loop == k); has = band[mine][:, :3].all(1)
        if len(mine) > 12 and .5 < has.mean() < 1:
            w = np.median(wide[mine][has]); col = int(np.median(seen[mine][has][:, :3]))
            for i in mine:
                if wide[i] < .8 * w:
                    q = np.array([A[i] - along[i] * w * .3, B[i] + along[i] * w * .3, B[i] + along[i] * w * .3 + in_[i] * w, A[i] - along[i] * w * .3 + in_[i] * w]); q[:2] -= in_[i] * 4; cv2.fillConvexPoly(z, np.round(q * 16).astype("i4"), col, cv2.LINE_8, 4); drawn += 1
    if drawn:
        I[..., 0] = z; cv2.imwrite(f + "_info.png", I); print(f"{name:14} the band drawn on along {drawn} pieces of its edges")


if __name__ == "__main__":
    for name in [x for x in sys.argv[1:] if x in ("blazer", "blazer_fitted", "coat")] if sys.argv[1:] else ("blazer", "blazer_fitted", "coat"):
        main(name)
    for name in [x for x in sys.argv[1:]] or [n[:-7] for n in sorted(os.listdir(os.path.join(paths.PEOPLE, "outfits"))) if n.endswith(".people")]:
        if name not in ("blazer", "blazer_fitted", "coat") and pack.read(os.path.join(paths.PEOPLE, "outfits", name + ".people"))[0]["slot"] in ("top", "bottom", "full"):
            bands(name)
