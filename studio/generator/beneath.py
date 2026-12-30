"""beneath.py [garment ...] : which face of the skin really lies beneath each point of a garment, for each cut (libigl). A garment is tied to the skin once, on one body, and that tie serves all four cuts: it says where the cloth is, but by
now a sleeve may be tied to a chest six centimetres away. What keeps cloth outside of the skin when it moves needs the skin it lies on: `beneath_f` ... number a face of skin_triangles, `beneath_at_f` the place on it (shares of the first two
corners). Never the skin of another limb: one leg of trousers does not lie on the other. Of the wearers' answers the one that is nearest for all of them. May run again; has to after a body or a garment's form has changed."""
import os
import sys

import igl
import numpy as np

import compose
import pack
import paths

WEARERS = dict(f=(0, 2, 5), m=(8, 10, 13), g=(6, 7), b=(14, 15)); LIMBS = [(51, 18, 9, 12, 14, 16, 20, 22, 24, 34, 36, 38, 28, 30, 32, 45, 47, 49), (52, 19, 10, 13, 15, 17, 21, 23, 25, 35, 37, 39, 29, 31, 33, 46, 48, 50), (43, 3, 7), (44, 4, 8)]; BODIES = {}


def body(w):
    if w not in BODIES:
        BODIES[w] = compose.Body(compose.cast()[w]["appearance"])
    return BODIES[w]


def felt(b, hang):
    """What cloth is kept outside of: the smooth form tops are tied to, but the skin itself where that form lies within it. The same as felt in outfit.js and in people_composer.gd."""
    q = np.asarray(b.p, float).copy(); n = b.b
    if hang is not None:
        w = np.asarray(b.worn(hang), float)[:n]; out = ((w - q[:n]) * b.normals(b.p)[:n]).sum(1) >= 0; q[:n][out] = w[out]
    return q


def belongs(bones, shares):
    """How much of each point goes with each arm, each leg and the trunk."""
    s = shares / np.maximum(shares.sum(1, keepdims=True), 1e-9); o = np.stack([np.where(np.isin(bones, l), s, 0).sum(1) for l in LIMBS], 1); return np.concatenate([o, 1 - o.sum(1, keepdims=True)], 1)


def main(name):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a); core = body(0).c; n = body(0).b; T = core["skin_triangles"].astype(np.int64).reshape(-1, 3); rows = np.flatnonzero((T < n).all(1)); of = belongs(core["bones"][:n], core["shares"][:n].astype(float))[T[rows]].mean(1); mine = belongs(a["bones"], a["shares"].astype(float)); told = []
    neg = {}; used = np.unique(a["index"].astype(int)); group = mine.argmax(1)
    for fit, who in WEARERS.items():
        if "fit_" + fit not in a:
            continue
        P = []; V = []
        for w in who:
            b = body(w); P.append(np.asarray(compose.garment_points(a, h, fit, b), float)); V.append(felt(b, h.get("hang"))[:n])
        best = np.full(len(mine), 9.); tri = np.zeros(len(mine), "<u2"); at = np.zeros((len(mine), 2), "u1"); was = np.mean([np.linalg.norm(p - (v[np.minimum(a["tie"], n - 1).astype(int)] * (a["tie_share"] / 65535)[..., None]).sum(1), axis=1) for p, v in zip(P, V)], 0)
        for k in range(5):
            i = used[group[used] == k]
            if not len(i):
                continue
            r = rows[np.delete(of[:, :4], k, 1).sum(1) < .5] if k < 4 else rows; F = T[r]
            for v, p in zip(V, P):
                _, I, C = igl.point_mesh_squared_distance(p[i], v, F); t = F[I]; B = np.clip(igl.barycentric_coordinates(C, *[np.ascontiguousarray(v[t[:, e]]) for e in range(3)]), 0, 1); B /= B.sum(1, keepdims=True); far = np.mean([np.linalg.norm(p2[i] - (v2[t] * B[..., None]).sum(1), axis=1) for v2, p2 in zip(V, P)], 0); m = far < best[i]; best[i[m]] = far[m]; tri[i[m]] = r[I[m]]; at[i[m]] = np.minimum(np.round(B[m, :2] * 255), 255)
        over = at.sum(1, dtype=int) > 255; at[over, 1] = 255 - at[over, 0]; a["beneath_" + fit] = tri; a["beneath_at_" + fit] = at; told.append(f"{fit}: {np.mean(was[used]) * 1000:.0f} -> {np.mean(best[used]) * 1000:.0f} mm, over 2 cm nearer {np.mean(was[used] - best[used] > .02) * 100:.0f} %")
    h.pop("arrays"); pack.write(f, a, **h); print(name, *told, sep=" | ", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or [n[:-7] for n in sorted(os.listdir(os.path.join(paths.PEOPLE, "outfits"))) if n.endswith(".people")]:
        if pack.read(os.path.join(paths.PEOPLE, "outfits", name + ".people"))[0]["slot"] in ("top", "bottom", "full"):
            main(name)
