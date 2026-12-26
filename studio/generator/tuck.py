"""tuck.py : what lies under the collar of a suit jacket, behind the neck, is the jacket's own cloth: where the collar stands off the shoulders no white shirt looks through."""
import os

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

import compose
import pack
import paths


def tuck(name, who, fit):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a)
    if h.get("tucked"):
        return
    b = compose.Body(compose.cast()[who]["appearance"]); neck = b.joints[26]
    info = np.array(Image.open(f[:-7] + "_info.png"))[..., 2].astype(int); n = len(info); P = np.asarray(compose.garment_points(a, h, fit, b.p)); m = len(P)
    at = lambda uv: info[np.clip(((1 - uv[:, 1]) * n).astype(int), 0, n - 1), np.clip((uv[:, 0] * n).astype(int), 0, n - 1)]
    T = a["index"].astype(int); zone = at(a["uv"][T].mean(1) / 65535); cloth = np.setdiff1d(np.unique(T[zone <= 64]), np.unique(T[zone > 64])); near = cKDTree(P[cloth]); new, more = {}, []
    def twin(v):  # the same point of the garment, painted as the jacket's cloth beside it
        if v not in new:
            new[v] = m + len(more); more.append(v)
        return new[v]
    for k in [k for k in a if k.startswith("index")]:
        t = a[k].astype(int).copy(); z = at(a["uv"][t].mean(1) / 65535); c = P[t].mean(1) - neck; hidden = (z > 64) & (abs(c[:, 0]) < .19) & (c[:, 1] < .022) & (c[:, 1] > -.12) & (c[:, 2] < -.004)
        for i in np.flatnonzero(hidden):
            t[i] = [twin(v) for v in t[i]]
        a[k] = t.astype("u2"); print(name, k, int(hidden.sum()), "of the shirt's faces lie under the collar")
    more = np.array(more); middle = a["uv"][cloth[near.query(neck + [.08, -.22, -.15])[1]]].astype(float)  # the plain of its back
    q = (P[more] - P[more].mean(0))[:, :2] / h["metres"] * .15; uv = np.clip(np.round(middle + q * 65535), 0, 65535).astype("u2")
    for k in ("uv", "tie", "tie_share", "bones", "shares", *[k for k in a if k.startswith("fit_")]):
        a[k] = np.concatenate([a[k], uv if k == "uv" else a[k][more]])
    h.pop("arrays"); pack.write(f, a, tucked=True, **h)


def tie(name, who, fit):
    """Simplifying lost the tie from afar; it is a red stroke one sees at forty metres. A few faces of it go back, clear of the shirt."""
    import meshoptimizer as mo
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a)
    if h.get("tied"):
        return
    b = compose.Body(compose.cast()[who]["appearance"]); P = np.asarray(compose.garment_points(a, h, fit, b.p)); info = np.array(Image.open(f[:-7] + "_info.png"))[..., 2].astype(int); n = len(info); T = a["index_1"].astype(int); uv = a["uv"][T].mean(1) / 65535
    T = T[info[np.clip(((1 - uv[:, 1]) * n).astype(int), 0, n - 1), np.clip((uv[:, 0] * n).astype(int), 0, n - 1)] > 192]; used, t = np.unique(T, return_inverse=True); t = t.reshape(-1, 3); m = len(P); move = np.zeros((len(used), 3)); move[:, 2] = .012
    for k in ("uv", "tie", "tie_share", "bones", "shares"):
        a[k] = np.concatenate([a[k], a[k][used]])
    for k in [k for k in a if k.startswith("fit_")]:
        a[k] = np.concatenate([a[k], np.clip(a[k][used].astype(int) + np.round(move / h["step"]).astype(int), -32767, 32767).astype("i2")])
    for k, few in (("index_2", 24), ("index_3", 8)):
        out = np.empty(t.size, "u4"); c = mo.simplify(out, t.reshape(-1).astype("u4"), P[used].astype("f4").copy(order="C"), target_index_count=few * 3, target_error=1.0); a[k] = np.concatenate([a[k], (out[:c].reshape(-1, 3) + m).astype("u2")]); print(name, k, "faces of the tie", c // 3)
    h.pop("arrays"); pack.write(f, a, tied=True, **h)


if __name__ == "__main__":
    tuck("blazer", 11, "m")
    tie("blazer", 11, "m")
