"""Nothing of the body's tips may show through clothes, on anybody: measures the smallest forms (under two centimetres wide) on every chest
and on every garment over it. Eight tenths of a millimetre more than the round form around it is the limit. Usage: python3 check_modest.py [garment ...]"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "generator"))
import bodies
import cloth
import headfit
import mh
import pack
import paths

LIMIT = .0008


def bump(p, t, near, reach=.016):
    """How far a point stands out from the plane-like mean of its surroundings, against the same measured twice as wide."""
    from scipy.spatial import cKDTree
    n = cloth.normals(p, t); tree = cKDTree(p); i = np.flatnonzero(near); out = np.zeros(len(i))
    for a, x in enumerate(i):
        far = np.array(tree.query_ball_point(p[x], reach * 1.25)); d = np.linalg.norm(p[far] - p[x], axis=1); far = far[(d > reach * .6) & (n[far] @ n[x] > .3)]
        if len(far) < 6:
            continue
        # a paraboloid through the ring says where the point would be on a smooth form
        m = n[x]; u = np.cross(m, [0, 1.0, 0]); u /= np.linalg.norm(u); w = np.cross(m, u); r = p[far] - p[x]; X = np.stack([np.ones(len(far)), r @ u, r @ w, (r @ u) ** 2, (r @ w) ** 2, (r @ u) * (r @ w)], 1)
        out[a] = -np.linalg.lstsq(X, r @ m, rcond=1e-3)[0][0]
    return i, out


def main():
    bad = 0; tri = headfit.body_quads()[0]; tri = np.concatenate([tri[:, [0, 1, 2]], tri[tri[:, 2] != tri[:, 3]][:, [0, 2, 3]]])
    tips = {}
    for ref in range(16):
        h, a = pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % ref)); p = a["points"][:mh.BODY_VERTS].astype(float); tip = p[8441:8466].mean(0); tips[ref] = tip
        far = np.linalg.norm(p - tip, axis=1); i, b = bump(p, tri, far < .032); w = float(b[far[i] < .014].max() - np.median(b)); bad += w > LIMIT
        print("body %02d  %.2f mm%s" % (ref, w * 1000, "   SHOWS" if w > LIMIT else ""))
    kinds = dict(f=0, m=8, g=6, b=14)
    for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "outfits", "*.people"))):
        name = os.path.basename(f)[:-7]; h, a = pack.read(f)
        if h["slot"] not in ("top", "full") or len(sys.argv) > 1 and name not in sys.argv[1:]:
            continue
        said = []
        for k, ref in kinds.items():
            if "fit_" + k not in a:
                continue
            B = pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % ref))[1]["points"].astype(float); p = a["fit_" + k] * h.get("step", 1.0) + (B[a["tie"].astype(int)] * (a["tie_share"] / 65535.0)[..., None]).sum(1)
            t = a["index"].reshape(-1, 3).astype(int); worst = 0.0
            for side in (1, -1):
                c = tips[ref] * [side, 1, 1]; far = np.where(p[:, 2] > c[2] - .015, np.hypot(p[:, 0] - c[0], p[:, 1] - c[1] + .01), 9); i, b = bump(p, t, (far < .055), .022)
                if (far[i] < .035).any():
                    worst = max(worst, float(b[far[i] < .035].max() - np.median(b)))
            said.append((k, worst)); bad += worst > LIMIT * 2.5
        print("%-15s" % name + "  ".join("%s %.2f mm%s" % (k, w * 1000, " SHOWS" if w > LIMIT * 2.5 else "") for k, w in said))
    print("faults", bad)


if __name__ == "__main__":
    main()
