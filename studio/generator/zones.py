"""zones.py [garment ...] : the edges of a jacket have the jacket's colour. The narrow faces round its hem, fronts and lapels had been painted as the shirt or the lining, and showed as a white thread along every edge.
What is sewn to the jacket itself is jacket; the shirt, the tie and what is cut on their own keep their colours. In the garment's second picture; may run again. trims.py afterwards."""
import os
import sys

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg

import compose
import hems
import pack
import paths


def main(name):
    f = os.path.join(paths.PEOPLE, "outfits", name); h, a = pack.read(f + ".people"); fit = next(k for k in hems.WHO if "fit_" + k in a); P = np.asarray(compose.garment_points(a, h, fit, compose.Body(compose.cast()[hems.WHO[fit]]["appearance"]))); T = a["index"].astype(int); I = cv2.imread(f + "_info.png", -1); s = I.shape[0]; uv = a["uv"] / 65535
    c = uv[T].mean(1); zone = I[np.clip(((1 - c[:, 1]) * s).astype(int), 0, s - 1), np.clip((c[:, 0] * s).astype(int), 0, s - 1), 0]; other = zone > 64; t = hems.welded(P)[1][T]; n = t.max() + 1; _, part = cg.connected_components(sp.csr_matrix((np.ones(t.size), (t.ravel(), np.roll(t, 1, 1).ravel())), (n, n)), False); part = part[t[:, 0]]
    area = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1); own = np.zeros(part.max() + 1); all_ = np.zeros(part.max() + 1); np.add.at(own, part, area * ~other); np.add.at(all_, part, area); jacket = own / np.maximum(all_, 1e-12) > .45
    for k in np.unique(part):
        print("   part %3d: %5d faces, %.0f %% of the jacket's colour, y %.2f to %.2f" % (k, (part == k).sum(), own[k] / all_[k] * 100, P[T[part == k]][..., 1].min(), P[T[part == k]][..., 1].max())) if (part == k).sum() > 40 else None
    wrong = np.flatnonzero(other & jacket[part]); mask = np.zeros((s, s), "u1"); poly = lambda k: np.round(np.stack([uv[T[k]][:, 0] * s, (1 - uv[T[k]][:, 1]) * s], 1) * 16 - 8).astype("i4")
    for k in wrong:
        cv2.fillConvexPoly(mask, poly(k), 1, shift=4)
    mask = cv2.dilate(mask, np.ones((3, 3), "u1")); keep = np.zeros((s, s), "u1")
    for k in np.flatnonzero(other & ~jacket[part]):
        cv2.fillConvexPoly(keep, poly(k), 1, shift=4)
    I[(mask > 0) & (keep == 0), 0] = 0; cv2.imwrite(f + "_info.png", I); print("%-14s %d faces take the jacket's colour" % (name, len(wrong)))


if __name__ == "__main__":
    for name in sys.argv[1:] or ["blazer", "blazer_fitted", "coat"]:
        main(name)
