"""teeth.py : carries what ict.py does to teeth and gums over to the ready bodies, whose other points stay as they are. Once per change of ict.trimmed; a body made anew has it already."""
import glob
import os

import numpy as np

import ict
import pack
import paths

if __name__ == "__main__":
    old = ict.closed(dict(np.load(ict.CACHED))); d = ict.load(); at = np.unique(d["fv"][np.isin(d["material"], ["M_Teeth", "M_GumsTongue"])]); go = (d["p"] - old["p"]).astype(float)[at]
    for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "library", "shapes", "shape_*.people"))):
        h, a = pack.read(f); a = dict(a); first = pack.read(os.path.join(paths.PEOPLE, "library", "core.people"))[0]["body_points"]
        if h.get("gums") == 1:
            continue
        x = np.c_[old["p"][at], np.ones(len(at))].astype(float); P = a["points"][first + at].astype(float); A, *_ = np.linalg.lstsq(x, P, rcond=None); off = np.abs(x @ A - P).max(); v = a["points"].copy(); v[first + at] = P + go @ A[:3]; a["points"] = v; h.pop("arrays"); h["gums"] = 1
        pack.write(f, a, **h); print(os.path.basename(f), "fits to %.3f mm, moved by up to %.2f mm" % (off * 1000, np.linalg.norm(go @ A[:3], axis=1).max() * 1000))
