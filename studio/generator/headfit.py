"""Seats the scanned face on the MakeHuman body: one alignment, found once, that follows every body, sex, age and origin."""
import functools
import os

import numpy as np
from scipy.interpolate import RBFInterpolator

import ict
import mh
import paths
from meshes import Surface, adjacency, edge_loop, normals, smooth, triangles

SKIN = ("M_Face", "M_BackHead")
NEUTRAL = dict(gender=0.5, age=0.45, african=1, asian=1, caucasian=1)
PIE = [1225, 1888, 1052, 367, 1719, 1722, 2199, 1447, 966, 3661, 4390, 3927, 3924, 2608, 3272, 4088, 3443, 268, 493, 1914, 2044, 1401, 3615, 4240, 4114, 2734, 2509,
       978, 4527, 4942, 4857, 1140, 2075, 1147, 4269, 3360, 1507, 1542, 1537, 1528, 1518, 1511, 3742, 3751, 3756, 3721, 3725, 3732, 5708, 5695, 2081, 0, 4275, 6200,
       6213, 6346, 6461, 5518, 5957, 5841, 5702, 5711, 5533, 6216, 6207, 6470, 5517, 5966]
FACES = 11144  # the scan's outer skin comes first
NECK_START = 803  # the front point of the neck loop where the two meshes meet


@functools.lru_cache(None)
def neutral():
    return mh.shape(**NEUTRAL)


@functools.lru_cache(None)
def body_quads():
    b = mh.base()
    k = b["groups"] == "body"
    return b["fv"][k], b["ft"][k]


@functools.lru_cache(None)
def neck_loop():
    """The loop of the body mesh around the neck, and the faces above it (the old head)."""
    q, _ = body_quads()
    v = neutral()
    near = [int(r[(list(r).index(NECK_START) + s) % 4]) for r in q if NECK_START in r for s in (1, 3)]
    second = min(near, key=lambda i: abs(v[i, 1] - v[NECK_START, 1]) + (v[i, 0] < 0))
    loop, closed = edge_loop(q, NECK_START, second)
    assert closed, len(loop)
    walls = {frozenset(p) for p in zip(loop, loop[1:] + loop[:1])}
    # flood from the crown without crossing the loop
    by_edge = {}
    for f, r in enumerate(q):
        for a, b in zip(r, np.roll(r, -1)):
            by_edge.setdefault(frozenset((int(a), int(b))), []).append(f)
    top = int(v[:mh.BODY_VERTS, 1].argmax())
    stack = [f for f, r in enumerate(q) if top in r]
    above = np.zeros(len(q), bool)
    while stack:
        f = stack.pop()
        if above[f]:
            continue
        above[f] = True
        r = q[f]
        for a, b in zip(r, np.roll(r, -1)):
            e = frozenset((int(a), int(b)))
            if e not in walls:
                stack += [g for g in by_edge[e] if not above[g]]
    assert above.sum() < len(q) * 0.6
    return np.array(loop), above


@functools.lru_cache(None)
def fit():
    """similarity (scale, shift) from the scan to the neutral body, and where each scanned skin point lies on the body surface."""
    kept = os.path.join(paths.CACHE, "headfit.npz")
    if os.path.exists(kept):
        return dict(np.load(kept))
    d, v = ict.load(), neutral()
    p = d["p"].astype(float)
    b = mh.base()
    eyes = [v[np.unique(b["fv"][b["groups"] == f"joint-{s}-eye"])].mean(0) for s in "lr"]
    src = np.array([p[21451:23021].mean(0), p[23021:24591].mean(0), p[PIE[33]], p[0], p[5517], p[966]])
    head = v[:mh.BODY_VERTS]
    dst = np.array([*eyes, head[302], head[466], head[494], head[5211]])
    a, c = src - src.mean(0), dst - dst.mean(0)
    s = (a * c).sum() / (a * a).sum()
    shift = dst.mean(0) - s * src.mean(0)
    qs = d["fv"][:FACES]  # face, head and neck: neither mouth nor eye sockets
    skin = np.unique(qs)
    q0 = p * s + shift
    q, _ = body_quads()
    tri, _ = triangles(q)
    surf = Surface(v, tri[(v[tri][:, :, 1] > 0.42).all(1)])
    stri, _ = triangles(qs)
    # landmarks first, then closest places, smoother to finer
    lm_s = np.concatenate([src * s + shift, [q0[skin][q0[skin][:, 1].argmax()], q0[skin][q0[skin][:, 0].argmax() if False else np.where(q0[skin][:, 1] > 0.68, q0[skin][:, 0], 0).argmax()], q0[skin][np.where(q0[skin][:, 1] > 0.68, q0[skin][:, 0], 0).argmin()]]])
    up = head[:, 1] > 0.68
    lm_d = np.concatenate([dst, [head[head[:, 1].argmax()], head[np.where(up, head[:, 0], 0).argmax()], head[np.where(up, head[:, 0], 0).argmin()]]])
    x = q0 + RBFInterpolator(lm_s, lm_d - lm_s, kernel="linear", smoothing=1e-3)(q0)
    w = adjacency(qs, len(p))
    for r, soft in enumerate((60, 40, 25, 15, 8)):
        n = normals(x, stri)
        t, k = surf.closest(x[skin], n[skin], bend=1.0)
        move = np.zeros_like(x); move[skin] = surf.at(t, k) - x[skin]
        far = np.linalg.norm(move, axis=1) > 0.02
        move[far] = 0
        x = x + smooth(move, w, soft)
    n = normals(x, stri)
    t, k = surf.closest(x[skin], n[skin], bend=1.0)
    out = dict(scale=s, shift=shift, skin=skin, tri=surf.tri[t], parts=k, off=x)
    np.savez(kept, **out)
    return out


@functools.lru_cache(None)
def _picks():
    """A few hundred skin points that carry the moves of the body's head over to the scan."""
    f = fit()
    p = ict.load()["p"][f["skin"]].astype(float)
    ok = np.flatnonzero(p[:, 1] > -17)
    chosen = [ok[0]]
    far = np.linalg.norm(p[ok] - p[ok[0]], axis=1)
    for _ in range(420):
        i = ok[far.argmax()]
        chosen.append(i)
        far = np.minimum(far, np.linalg.norm(p[ok] - p[i], axis=1))
    return np.array(chosen)


def carry(v_body):
    """Move of every scanned point that goes with a body shape: the difference between that body's head and the neutral one, smoothed."""
    f = fit()
    c = _picks()
    a = np.einsum("ic,icd->id", f["parts"][c], neutral()[f["tri"][c]])
    b = np.einsum("ic,icd->id", f["parts"][c], v_body[f["tri"][c]])
    p = ict.load()["p"].astype(float) * f["scale"] + f["shift"]
    mid = b.mean(0) - a.mean(0)
    return RBFInterpolator(p[f["skin"]][c], b - a - mid, kernel="thin_plate_spline", smoothing=2e-6, neighbors=None)(p) + mid
