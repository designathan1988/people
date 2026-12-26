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


def hem(name, who, fit, wide=.012, soft=.016):
    """The same for the lower edge of a jacket: there the picture was dark and torn, as its cloth had been folded over when it was measured."""
    f = os.path.join(paths.PEOPLE, "outfits", name); h, a = pack.read(f + ".people")
    if h.get("smooth_hem"):
        return
    b = compose.Body(compose.cast()[who]["appearance"]); P = np.asarray(compose.garment_points(a, h, fit, b.p)); uv = a["uv"] / 65535; T = a["index"].astype(int); _, one = np.unique(np.round(P, 5), axis=0, return_inverse=True); one = one.reshape(-1); t = one[T]
    e = np.sort(np.stack([t, np.roll(t, -1, 1)], 2).reshape(-1, 2), 1); _, inv, n = np.unique(e, axis=0, return_inverse=True, return_counts=True); rim = np.zeros(one.max() + 1, bool); rim[np.unique(e[n[inv.reshape(-1)] == 1])] = True; at = rim[one] & np.isin(np.arange(len(P)), T) & (P[:, 1] < b.joints[43, 1] + .05) & (np.abs(P[:, 0]) < .27)
    # places along those edges, not their ends alone
    k = np.stack([T, np.roll(T, -1, 1)], 2).reshape(-1, 2); k = k[at[k].all(1)]; k = k[np.linalg.norm(uv[k[:, 0]] - uv[k[:, 1]], axis=1) * h["metres"] < .12]; q = np.concatenate([uv[k[:, 0]] * (1 - x) + uv[k[:, 1]] * x for x in np.linspace(0, 1, 9)]); print(name, len(k), "edges along the hem")
    for part, still in (("_fold.png", (255, 128, 128)), ("_info.png", None)):
        I = cv2.imread(f + part, cv2.IMREAD_UNCHANGED).astype("f4"); s = I.shape[0]; y, x = np.mgrid[:s, :s]; d = cKDTree(q).query(np.stack([(x + .5) / s, 1 - (y + .5) / s], -1).reshape(-1, 2), distance_upper_bound=(wide + soft) / h["metres"])[0].reshape(s, s) * h["metres"]; w = np.clip((wide + soft - np.minimum(d, 9)) / soft, 0, 1); w = (w * w * (3 - 2 * w))[..., None]
        if still:
            I[..., :3] = I[..., :3] * (1 - w) + np.array(still, "f4") * w
        else:  # shade and zone: plain cloth
            I[..., 2:3] = I[..., 2:3] * (1 - w) + np.maximum(I[..., 2:3], 222) * w; I[..., 0:1] = np.where(w > .2, np.minimum(I[..., 0:1], 0), I[..., 0:1])
        cv2.imwrite(f + part, np.clip(np.round(I), 0, 255).astype("u1"))
    h.pop("arrays"); pack.write(f + ".people", a, smooth_hem=True, **h)


if __name__ == "__main__":
    smooth(); hem("blazer", 11, "m"); hem("blazer_fitted", 3, "f"); hem("coat", 8, "m"); hem("denim_jacket", 8, "m")
