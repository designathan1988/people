"""unkinked.py [look] [cut ...] : no hair has a corner. Loose hairs of the measured cuts turned sharply from one of their points to the next (the capture is coarse) and showed as thin broken lines against the light. Just where a hair bends by more than
BEND of the way to its next point, what it has beside its guides is made even along it, until it does not; waves and curls bend less than that and stay. Not for cuts that curl by the centimetre. May run again."""
import glob
import os
import sys

import numpy as np

import pack
import paths

BEND, NOT = .9, ("bun", "bun_fringe", "curls", "curly", "curly_side", "curly_fringe", "curly_top", "afro", "braids", "braids_fringe", "beard", "roots"); UNIT = .02 / 127


def main(f, look):
    h, a = pack.read(f); a = dict(a); s = a["shape"].astype(np.float32); b = (s[..., :3] - 128) * np.exp2(s[..., 3:] * .05) * UNIT; g = a["guides"][0].astype(np.float32) * h["step"]; long_ = np.linalg.norm(np.diff(g, axis=1), axis=2).sum(1); far = (long_[a["strand_guide"]] * (a["strand_share"] / 65535.)).sum(1); scale = 100. if far.max() < 2 else 1.
    step = np.maximum(far * scale / (b.shape[1] - 1), .15)[:, None]; bend = lambda x: np.linalg.norm(x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2], axis=2) / step; new = b.copy(); first = bend(b)
    for _ in range(60):
        k = bend(new); w = np.clip((k - BEND) / BEND, 0, 1)
        if not (w > .02).any():
            break
        w = np.maximum(w, .5 * np.maximum(np.pad(w, ((0, 0), (1, 0)))[:, :-1], np.pad(w, ((0, 0), (0, 1)))[:, 1:])); new[:, 1:-1] += (.5 * w)[..., None] * (.5 * (new[:, 2:] + new[:, :-2]) - new[:, 1:-1]); end = np.clip((k[:, -1:] - BEND) / BEND, 0, 1); new[:, -1] += .3 * end * (2 * new[:, -2] - new[:, -3] - new[:, -1])
    k = bend(new); told = f"{os.path.basename(f)[:-7]:22} corners: {(first > BEND).mean() * 100:5.1f} % -> {(k > BEND * 1.1).mean() * 100:4.1f} %; moved: half by {np.median(np.linalg.norm(new - b, axis=2).max(1)) * 10:.1f} mm, 99 % by less than {np.percentile(np.linalg.norm(new - b, axis=2).max(1), 99) * 10:.0f} mm"; print(told, flush=True)
    if not look and (np.linalg.norm(new - b, axis=2) > .02).any():
        moved = np.linalg.norm(new - b, axis=2).max(1) > .005; q = new[moved]; e = np.ceil(np.clip(20 * np.log2(np.maximum(np.abs(q).max(2), 1e-6) / (UNIT * 127)), 0, 255)); v = np.clip(np.round(q / (np.exp2(e[..., None] * .05) * UNIT)) + 128, 1, 255); s[moved] = np.concatenate([v, e[..., None]], 2); a["shape"] = s.astype(np.uint8); h.pop("arrays"); pack.write(f, a, **h)


if __name__ == "__main__":
    look = "look" in sys.argv; names = [x for x in sys.argv[1:] if x != "look"]
    for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "hair", "*.people"))):
        n = os.path.basename(f)[:-7]
        if (n in names or not names and n not in NOT) and "shape" in pack.read(f)[1]:
            main(f, look)
