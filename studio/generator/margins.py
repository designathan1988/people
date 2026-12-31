"""margins.py [garment ...] : the colour zones of a jacket's picture (_info, blue: jacket, shirt, tie) end at the pieces they belong to. What lies between two pieces of the pattern belongs to the nearer one; it had been given to the shirt, and from some metres
the edge of a lapel had white specks, for at an edge the picture is read a little beside the piece. May run again."""
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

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


if __name__ == "__main__":
    for name in sys.argv[1:] or ("blazer", "blazer_fitted", "coat"):
        main(name)
