"""Hair that is drawn back lies smooth on the head: the small tremble of the strands before the knot is taken out. Once a file, after comb.py and before build_crowd.py."""
import os

import numpy as np
from scipy.ndimage import gaussian_filter1d

import comb
import pack
import paths

TIED = ("bun", "bun_fringe", "ponytail", "ponytail_fringe")

if __name__ == "__main__":
    for name in TIED:
        f = os.path.join(paths.PEOPLE, "hair", name + ".people"); h, a = pack.read(f)
        if h.get("sleek") or h.get("groomed"):
            continue
        a = {k: np.array(v) for k, v in a.items()}; B, P = comb.strands(h, a); m = P.shape[1]; k = np.arange(m); knot = m * .42 if name.startswith("bun") else m * .62
        w = np.clip((knot - k) / 3, 0, 1)[None, :, None]; root = np.clip(k / 2, 0, 1)[None, :, None]; Q = P
        for _ in range(2):
            Q = Q + (gaussian_filter1d(Q, 1.6, axis=1, mode="nearest") - Q) * w * root
        bend = lambda X: np.degrees(np.arccos(np.clip((lambda d: (d[:, 1:] * d[:, :-1]).sum(-1))(np.diff(X, axis=1) / np.maximum(np.linalg.norm(np.diff(X, axis=1), axis=-1, keepdims=True), 1e-6)), -1, 1)))[:, 1:int(knot) - 3].mean()
        a["shape"] = comb.packed(Q - B).astype("u1"); print(name, "bend a piece %.1f -> %.1f degrees" % (bend(P), bend(comb.strands(h, a)[1]))); h.pop("arrays", None); h["sleek"] = True; pack.write(f, a, **h)
