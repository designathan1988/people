"""clipped.py [look] [cut ...] : where hair is clipped short, no hair is much longer than those round it. The lowest hairs of the nape came from another cut and stood there as tufts, 15 to 28 mm long among hairs of 1 to 5. Only where the hairs round it are
shorter than CLIPPED; a hair is shortened at its tip, its root and its way stay. May run again."""
import glob
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

import pack
import paths

CLIPPED, MORE, UNIT = 12., 1.6, .02 / 127


def main(f, look):
    h, a = pack.read(f); a = dict(a); s = a["shape"].astype(np.float32); b = (s[..., :3] - 128) * np.exp2(s[..., 3:] * .05) * UNIT; g = a["guides"][0].astype(np.float32) * h["step"]; w = a["strand_share"] / 65535.; m = b.shape[1]; S = a["strand_seed"][:, 3] / 255.; hh = np.linspace(0, 1, m)[None] * S[:, None] * 19; i = np.clip(hh.astype(int), 0, 18); t = (hh - i)[..., None]; P = b.copy(); r = np.arange(len(b))[:, None]
    for e in range(4):
        G = g[a["strand_guide"][:, e]]; P += w[:, e, None, None] * (G[r, i] * (1 - t) + G[r, i + 1] * t)
    L = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1) * 10; near = np.median(L[cKDTree(P[:, 0]).query(P[:, 0], 48)[1]], axis=1); long_ = (near < CLIPPED) & (L > MORE * near + 1); part = np.where(long_, MORE * near / np.maximum(L, 1e-6) * (.75 + .25 * a["strand_seed"][:, 0] / 255.), 1)
    print(f"{os.path.basename(f)[:-7]:22} {long_.sum():5} of {len(L)} hairs too long among clipped ones" + (f": {np.median(L[long_]):.0f} -> {np.median((L * part)[long_]):.0f} mm" if long_.any() else ""), flush=True)
    if look or not long_.any():
        return
    q = np.flatnonzero(long_); at = np.linspace(0, 1, m)[None] * part[q, None] * (m - 1); j = np.clip(at.astype(int), 0, m - 2); z = (at - j)[..., None]; k = np.arange(len(q))[:, None]; new = b[q][k, j] * (1 - z) + b[q][k, j + 1] * z; e = np.ceil(np.clip(20 * np.log2(np.maximum(np.abs(new).max(2), 1e-6) / (UNIT * 127)), 0, 255)); v = np.clip(np.round(new / (np.exp2(e[..., None] * .05) * UNIT)) + 128, 1, 255)
    s[q] = np.concatenate([v, e[..., None]], 2); a["shape"] = s.astype(np.uint8); seed = a["strand_seed"].copy(); seed[q, 3] = np.clip(np.round(seed[q, 3] * part[q]), 1, 255); a["strand_seed"] = seed; h.pop("arrays"); pack.write(f, a, **h)


if __name__ == "__main__":
    look = "look" in sys.argv; names = [x for x in sys.argv[1:] if x != "look"]
    for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "hair", "*.people"))):
        h, a = pack.read(f)
        if (os.path.basename(f)[:-7] in names or not names and h.get("style", {}).get("kind") == "short") and "shape" in a:
            main(f, look)
