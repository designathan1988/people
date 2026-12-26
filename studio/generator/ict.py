"""The scanned face of ICT-FaceKit (MIT, USC Institute for Creative Technologies) as arrays, read once and kept."""
import functools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import paths

CACHED = os.path.join(paths.CACHE, "ict.npz")


def _points(name):
    return np.array([l.split()[1:4] for l in open(os.path.join(paths.ICT, name + ".obj")) if l.startswith("v ")], "f4")


# first point of every tooth, from the table of teeth in the README of ICT-FaceKit: upper row from left to right, then the lower one
TEETH = [17039, 17230, 17416, 17607, 17730, 17895, 17991, 18067, 18143, 18219, 18295, 18391, 18556, 18679, 18870, 19056, 19247, 19426, 19602, 19814, 19952, 20079, 20169, 20263, 20349, 20435, 20529, 20619, 20746, 20884, 21096, 21272, 21451]


def closed(d, touch=.012):
    """Neighbouring teeth touch: the scan's stand a few tenths of a millimetre apart, and a smile showed black gaps. Each grows along its row until it meets the next."""
    from scipy.spatial import cKDTree
    p = d["p"] = d["p"].copy(); q = p.astype(float); span = list(zip(TEETH[:-1], TEETH[1:]))
    for row in (span[:16], span[16:]):
        mid = np.array([q[a:b].mean(0) for a, b in row]); want = np.zeros((16, 2)); way = np.zeros((16, 3))
        for k in range(16):
            v = mid[min(k + 1, 15)] - mid[max(k - 1, 0)]; way[k] = v / np.linalg.norm(v)
        for k in range(15):
            gap = cKDTree(q[slice(*row[k])]).query(q[slice(*row[k + 1])])[0].min(); want[k, 1] = want[k + 1, 0] = (gap + touch) / 2
        for k, (a, b) in enumerate(row):
            s = (q[a:b] - mid[k]) @ way[k]; lo, hi = -s.min(), s.max(); p[a:b] += (np.where(s > 0, s / hi * want[k, 1], s / lo * want[k, 0])[:, None] * way[k]).astype(p.dtype)
    return d


@functools.lru_cache(None)
def load():
    """p neutral points, identity 100 modes, expression named moves, vt/fv/ft/material. Its own unit is about a centimetre."""
    if os.path.exists(CACHED):
        return closed(dict(np.load(CACHED)))
    files = sorted(f[:-4] for f in os.listdir(paths.ICT) if f.endswith(".obj"))
    names = [f for f in files if not f.startswith("identity") and f != "generic_neutral_mesh"]
    modes = ["identity%03d" % i for i in range(100)]
    with ProcessPoolExecutor(4) as pool:
        r = list(pool.map(_points, ["generic_neutral_mesh"] + modes + names, chunksize=8))
    vt, fv, ft, mat, m = [], [], [], [], ""
    for l in open(os.path.join(paths.ICT, "generic_neutral_mesh.obj")):
        if l.startswith("vt "):
            vt.append([float(x) for x in l.split()[1:3]])
        elif l.startswith("usemtl"):
            m = l.split()[1]
        elif l.startswith("f "):
            q = [t.split("/") for t in l.split()[1:]]
            q += [q[-1]] * (4 - len(q))
            fv.append([int(t[0]) - 1 for t in q]); ft.append([int(t[1]) - 1 for t in q]); mat.append(m)
    d = dict(p=r[0], identity=np.stack(r[1:101]) - r[0], expression=np.stack(r[101:]) - r[0], names=np.array(names),
             vt=np.array(vt, "f4"), fv=np.array(fv, "i4"), ft=np.array(ft, "i4"), material=np.array(mat))
    np.savez(CACHED, **d)
    return closed(d)
