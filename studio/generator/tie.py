"""tie.py : simplifying lost the suit's tie from afar; a few faces of it go back."""
import os

import numpy as np
from PIL import Image

import compose
import pack
import paths


def tie(name, who, fit):
    """Simplifying lost the tie from afar; it is a red stroke one sees at forty metres. A few faces of it go back, clear of the shirt."""
    import meshoptimizer as mo
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a)
    own = int(a["index"].max()) + 1  # what an earlier run put behind the garment's own points goes first
    for k in [k for k in a if k in ("uv", "tie", "tie_share", "bones", "shares") or k.startswith("fit_")]:
        a[k] = a[k][:own]
    for k in ("index_2", "index_3"):
        t = a[k].reshape(-1, 3); a[k] = t[(t < own).all(1)]
    b = compose.Body(compose.cast()[who]["appearance"]); P = np.asarray(compose.garment_points(a, h, fit, b)); info = np.array(Image.open(f[:-7] + "_info.png"))[..., 2].astype(int); n = len(info); T = a["index_1"].astype(int); uv = a["uv"][T].mean(1) / 65535
    T = T[info[np.clip(((1 - uv[:, 1]) * n).astype(int), 0, n - 1), np.clip((uv[:, 0] * n).astype(int), 0, n - 1)] > 192]; used, t = np.unique(T, return_inverse=True); t = t.reshape(-1, 3); m = len(P); move = np.zeros((len(used), 3)); move[:, 2] = .012
    for k in ("uv", "tie", "tie_share", "bones", "shares"):
        a[k] = np.concatenate([a[k], a[k][used]])
    for k in [k for k in a if k.startswith("fit_")]:
        a[k] = np.concatenate([a[k], np.clip(a[k][used].astype(int) + np.round(move / h["step"]).astype(int), -32767, 32767).astype("i2")])
    for k, few in (("index_2", 24), ("index_3", 8)):
        out = np.empty(t.size, "u4"); c = mo.simplify(out, t.reshape(-1).astype("u4"), P[used].astype("f4").copy(order="C"), target_index_count=few * 3, target_error=1.0); a[k] = np.concatenate([a[k], (out[:c].reshape(-1, 3) + m).astype("u2")]); print(name, k, "faces of the tie", c // 3)
    h.pop("arrays"); h.pop("tied", None); pack.write(f, a, tied=True, **h)


if __name__ == "__main__":
    tie("blazer", 11, "m")
