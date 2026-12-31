"""bare_brow.py [look] : in each person's own map of the skin (people/faces/<id>_skin.jpg) the brow of the photograph stays painted only where hairs of the brow grow (its third channel). Beside them, most of all beyond the outer end, it lay as a brown stain
on the skin. There the skin gets the tone of what is round it. photo_skin.py does this itself; here for the maps that are there. May run again."""
import glob
import os
import sys

import cv2
import numpy as np

import paths


def clean(rgb):
    """rgb: melanin, blood, brow, 0..255. Returns the same with the melanin made even where no brow grows, and how much went."""
    n = len(rgb); r, b = rgb[..., 0].astype("f4"), rgb[..., 2].astype("f4") / 255; k = n / 1024; blur = lambda x, s: cv2.GaussianBlur(x, (0, 0), s * k); step = lambda a, z, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (z - a), 0, 1)); disc = lambda s: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(s * k) * 2 + 1,) * 2)
    u, v = np.meshgrid((np.arange(n) + .5) / n, (np.arange(n) + .5) / n); grown = cv2.morphologyEx((b > .25).astype("u1"), cv2.MORPH_OPEN, disc(2)); side = np.abs(u - .4005); outer = step(.150, .172, side)
    near = np.maximum(blur(cv2.dilate(grown, disc(15)).astype("f4"), 4), blur(cv2.dilate(grown, disc(50)).astype("f4"), 5) * outer) * step(.262, .246, v); lid = step(.200, .212, v) * (1 - outer); near = near * (1 - lid)
    free = np.clip(1 - 1.4 * np.maximum(near, cv2.dilate(near, disc(6))), 0, 1) * (rgb[..., :2].std(2) >= 0); round_ = blur(r * free, 20) / np.maximum(blur(free.astype("f4"), 20), 1e-3); hairs = step(.10, .50, blur(b, 2.5)); over = np.maximum(r - round_, 0); less = over * near * (1 - hairs) * .92
    out = rgb.copy(); out[..., 0] = np.round(np.clip(r - less, 0, 255)); return out, less


if __name__ == "__main__":
    for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "faces", "*_skin.jpg"))):
        rgb = cv2.imread(f)[..., ::-1]; out, less = clean(rgb); print(os.path.basename(f), "stain up to %.0f of 255, %d points over 8" % (less.max(), (less > 8).sum()), flush=True)
        if "look" not in sys.argv:
            cv2.imwrite(f, out[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
