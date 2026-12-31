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


KEEP, NECK, FRONT, RAISE = .25, .97, True, .25  # RAISE: how much higher the gum ends, centimetres


def trimmed(d, keep=KEEP, neck=NECK, front=FRONT, high=RAISE):
    """The tips of gum between the teeth reached a third of the way down them, and under a smiling lip showed as a row of thorns. They keep `keep` of that length, and every tooth is as wide at its neck as `neck` of its widest place, so that no gap opens where they were."""
    p = d["p"] = d["p"].copy(); q = p.astype(float); span = list(zip(TEETH[:-1], TEETH[1:])); gum = np.unique(d["fv"][d["material"] == "M_GumsTongue"])
    from scipy.spatial import cKDTree
    for row, up in ((span[:16], 1), (span[16:], -1)):  # up: away from the biting edge
        mid = np.array([q[a:b].mean(0) for a, b in row]); a, b = row[0][0], row[-1][1]; near = gum[cKDTree(q[a:b]).query(q[gum])[0] < .16]; near = near[q[near, 2] > 5]
        k = np.linalg.norm(q[near][:, None, [0, 2]] - mid[None][..., [0, 2]], axis=2).argmin(1); edge = np.zeros(16)
        for i in range(16):
            v = mid[min(i + 1, 15)] - mid[max(i - 1, 0)]; v[1] = 0; v /= np.linalg.norm(v); m = near[(k == i) & (np.abs((q[near] - mid[i]) @ v) < .14)]; edge[i] = np.nan if not len(m) else (q[m, 1] * up).min()  # where the gum ends in the middle of the tooth
        edge = np.interp(np.arange(16), np.flatnonzero(np.isfinite(edge)), edge[np.isfinite(edge)])
        order = np.linalg.norm(q[near][:, None, [0, 2]] - mid[None][..., [0, 2]], axis=2); w = 1 / (order + .05) ** 3; line = (w * edge).sum(1) / w.sum(1) + high * (up > 0); y = q[near, 1] * up; low = np.maximum(line - y, 0); p[near, 1] = ((y + low * (1 - keep)) * up).astype(p.dtype)
        for i, (a, b) in enumerate(row):
            v = mid[min(i + 1, 15)] - mid[max(i - 1, 0)]; v[1] = 0; v /= np.linalg.norm(v); s = (q[a:b] - mid[i]) @ v; h = q[a:b, 1] * up; seen = q[a:b, 2] > np.median(q[a:b, 2]) if front and 4 <= i <= 11 else np.ones(b - a, bool); wide = np.abs(s[seen]).max(); want = np.ones(b - a)  # what a tooth is as wide as is seen from the front
            for j in range(b - a):
                level = (np.abs(h - h[j]) < .07) & seen; want[j] = max(1, min(1.9 if front else 1.5, neck * wide / max(np.abs(s[level]).max(), 1e-6))) if level.any() else 1
            fade = np.clip((edge[i] + high * (up > 0) + .25 - h) / .12, 0, 1)  # what lies in the gum stays as slim as it is
            p[a:b] += ((s * (want - 1) * fade)[:, None] * v).astype(p.dtype)
    return d


@functools.lru_cache(None)
def load():
    """p neutral points, identity 100 modes, expression named moves, vt/fv/ft/material. Its own unit is about a centimetre."""
    if os.path.exists(CACHED):
        return trimmed(closed(dict(np.load(CACHED))))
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
    return trimmed(closed(d))
