"""vee.py : round the point of the blouse's neck the picture of folds holds stains of a crease that the cloth itself no longer has. There it is drawn smooth, along the neckline only."""
import os

import cv2
import numpy as np
from scipy.spatial import cKDTree

import compose
import pack
import paths

WIDE, SOFT = .055, .030  # metres from the neckline: wholly smooth to there, as it was beyond


def smooth(name="blouse", who=2, fit="f"):
    f = os.path.join(paths.PEOPLE, "outfits", name); h, a = pack.read(f + ".people")
    if h.get("smooth_neck"):
        return
    b = compose.Body(compose.cast()[who]["appearance"]); P = np.asarray(compose.garment_points(a, h, fit, b.p)); uv = a["uv"] / 65535; neck = b.joints[26]; T = a["index"].astype(int); _, one = np.unique(np.round(P, 5), axis=0, return_inverse=True); one = one.reshape(-1)
    e = np.sort(np.stack([T, np.roll(T, -1, 1)], 2).reshape(-1, 2), 1); _, inv, n = np.unique(e, axis=0, return_inverse=True, return_counts=True); edge = np.unique(e[n[inv.reshape(-1)] == 1]); q = P[edge] - neck
    line = edge[(np.abs(q[:, 0]) < .085) & (q[:, 1] > -.10) & (q[:, 1] < .03) & (q[:, 2] > .0) & (uv[edge, 1] < .9)]; print(name, len(line), "points along the neckline")
    for part in ("_fold.png", "_info.png"):
        I = cv2.imread(f + part, cv2.IMREAD_UNCHANGED).astype("f4"); s = I.shape[0]; y, x = np.mgrid[:s, :s]; d = cKDTree(uv[line]).query(np.stack([(x + .5) / s, 1 - (y + .5) / s], -1).reshape(-1, 2), distance_upper_bound=(WIDE + SOFT) / h["metres"])[0].reshape(s, s) * h["metres"]
        w = np.clip((WIDE + SOFT - np.minimum(d, 9)) / SOFT, 0, 1); w = (w * w * (3 - 2 * w))[..., None]
        if part == "_fold.png":  # which way the cloth looks, evened out; what is left is a whisper of it
            flat = cv2.GaussianBlur(I, (0, 0), .030 / h["metres"] * s); m = I * (1 - .92 * w) + flat * .92 * w; k = [2, 1, 0]; v = m[..., k] / 127.5 - 1; v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6); m[..., k] = (v + 1) * 127.5
        else:  # only the shade in its folds, the last of the colours as they are read here
            m = I.copy(); m[..., 2:3] = I[..., 2:3] * (1 - .92 * w) + np.maximum(cv2.GaussianBlur(I[..., 2], (0, 0), .030 / h["metres"] * s)[..., None], 200) * .92 * w
        cv2.imwrite(f + part, np.clip(np.round(m), 0, 255).astype("u1"))
    h.pop("arrays"); pack.write(f + ".people", a, smooth_neck=True, **h)


if __name__ == "__main__":
    smooth()
