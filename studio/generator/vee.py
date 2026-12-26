"""vee.py [garment ...] : round the point of the blouse's neck the picture of folds holds stains of a crease that the cloth itself no longer has. There it is drawn smooth, along the neckline only."""
import os

import cv2
import numpy as np
from scipy.spatial import cKDTree

import compose
import pack
import paths

WIDE, SOFT = .055, .030  # metres from the neckline: wholly smooth to there, as it was beyond


def smooth(name="blouse", who=2, fit="f"):
    f = os.path.join(paths.PEOPLE, "outfits", name); h, a = pack.read(f + ".people")
    if h.get("smooth_neck"):
        return
    b = compose.Body(compose.cast()[who]["appearance"]); P = np.asarray(compose.garment_points(a, h, fit, b)); uv = a["uv"] / 65535; neck = b.joints[26]; T = a["index"].astype(int); _, one = np.unique(np.round(P, 5), axis=0, return_inverse=True); one = one.reshape(-1)
    e = np.sort(np.stack([T, np.roll(T, -1, 1)], 2).reshape(-1, 2), 1); _, inv, n = np.unique(e, axis=0, return_inverse=True, return_counts=True); edge = np.unique(e[n[inv.reshape(-1)] == 1]); q = P[edge] - neck
    line = edge[(np.abs(q[:, 0]) < .085) & (q[:, 1] > -.10) & (q[:, 1] < .03) & (q[:, 2] > .0) & (uv[edge, 1] < .9)]; print(name, len(line), "points along the neckline")
    for part in ("_fold.png", "_info.png"):
        I = cv2.imread(f + part, cv2.IMREAD_UNCHANGED).astype("f4"); s = I.shape[0]; y, x = np.mgrid[:s, :s]; d = cKDTree(uv[line]).query(np.stack([(x + .5) / s, 1 - (y + .5) / s], -1).reshape(-1, 2), distance_upper_bound=(WIDE + SOFT) / h["metres"])[0].reshape(s, s) * h["metres"]
        w = np.clip((WIDE + SOFT - np.minimum(d, 9)) / SOFT, 0, 1); w = (w * w * (3 - 2 * w))[..., None]
        if part == "_fold.png":  # which way the cloth looks, evened out; what is left is a whisper of it
            flat = cv2.GaussianBlur(I, (0, 0), .030 / h["metres"] * s); m = I * (1 - .92 * w) + flat * .92 * w; k = [2, 1, 0]; v = m[..., k] / 127.5 - 1; v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6); m[..., k] = (v + 1) * 127.5
        else:  # only the shade in its folds, the last of the colours as they are read here
            m = I.copy(); m[..., 2:3] = I[..., 2:3] * (1 - .92 * w) + np.maximum(cv2.GaussianBlur(I[..., 2], (0, 0), .030 / h["metres"] * s)[..., None], 200) * .92 * w
        cv2.imwrite(f + part, np.clip(np.round(m), 0, 255).astype("u1"))
    h.pop("arrays"); pack.write(f + ".people", a, smooth_neck=True, **h)


def hem(name, who, fit, wide=.052, soft=.022):
    """Above every hem, cuff and end of a leg the picture of folds holds saw teeth: it was measured against cloth that still had its turned-in strip, whose points looked down, and that strip went later (unlined.py).
    There only what runs along the edge stays - its seams -, each at its distance; the folds are in the cloth itself. The shade is evened out in the same way."""
    f = os.path.join(paths.PEOPLE, "outfits", name); h, a = pack.read(f + ".people")
    if h.get("clean_hems"):
        return
    b = compose.Body(compose.cast()[who]["appearance"]); P = np.asarray(compose.garment_points(a, h, fit, b)); J = b.joints; uv = a["uv"] / 65535; T = a["index"].astype(int); n = len(P); _, one = np.unique(np.round(P, 5), axis=0, return_inverse=True); one = one.reshape(-1)
    def rims(t):  # edges that only one face has
        e = np.sort(np.stack([t, np.roll(t, -1, 1)], 2).reshape(-1, 2), 1); _, inv, k = np.unique(e, axis=0, return_inverse=True, return_counts=True); return k[inv.reshape(-1)] == 1
    e = np.stack([T, np.roll(T, -1, 1)], 2).reshape(-1, 2); W = a["shares"] / a["shares"].sum(1, keepdims=True); arm = np.where(np.isin(a["bones"], [9, 10, 18, 19, 51, 52]), W, 0).sum(1); s_ = np.sign(P[:, 0]); U, Q = np.where(s_[:, None] > 0, J[51], J[52]), np.where(s_[:, None] > 0, J[9], J[10]); along = ((P - U) * (Q - U)).sum(1) / ((Q - U) ** 2).sum(1); used = np.unique(T); on_arm = arm > .6
    far = max([along[used][on_arm[used] & (s_[used] == s)].max() if (on_arm[used] & (s_[used] == s)).any() else 9 for s in (1, -1)]); low = P[used][:, 1].min(); open_ = rims(one[T]); free = np.zeros(n, bool); free[e[open_]] = True; free = free[used[np.unique(one[used], return_index=True)[1]]] if False else np.isin(one, one[np.flatnonzero(free)])
    neck = (P[:, 1] > J[26, 1] - .16) & (np.abs(P[:, 0]) < .16); sleeve_end = on_arm & (along > far - .10); hanging = ~on_arm & ~neck & (P[:, 1] < (J[43, 1] + .10 if h["slot"] != "bottom" else J[43, 1] - .10)); near = cKDTree(P[free & (sleeve_end | hanging)]) if (free & (sleeve_end | hanging)).any() else None
    if near is None:
        return
    cut = rims(T); k = e[cut]; ends = (sleeve_end | hanging)[k].all(1) & (near.query(P[k].mean(1))[0] < .013) & (np.linalg.norm(uv[k[:, 0]] - uv[k[:, 1]], axis=1) * h["metres"] < .12); way = P[k[:, 1]] - P[k[:, 0]]; way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    ends &= np.where(on_arm[k[:, 0]], np.abs((way * (Q - U)[k[:, 0]]).sum(1)) / np.linalg.norm((Q - U)[k[:, 0]], axis=1) < .6, np.abs(way[:, 1]) < (.75 if h["slot"] == "top" else .6)); turn = uv[k[:, 1]] - uv[k[:, 0]]; turn /= np.maximum(np.linalg.norm(turn, axis=1, keepdims=True), 1e-9)
    for _ in range(6 if ends.any() else 0):  # small gaps in it: an edge goes on where the next one runs the same way
        by = np.full((n, 2), 9.0); by[k[ends].ravel()] = np.repeat(turn[ends], 2, 0); ends |= np.maximum((by[k[:, 0]] * turn).sum(1) * (by[k[:, 0], 0] < 5), (by[k[:, 1]] * turn).sum(1) * (by[k[:, 1], 0] < 5)) > .97
    k = k[ends]
    if not len(k):
        return
    t_ = np.linspace(0, 1, 9)[:, None]; q = (uv[k[:, 0]][:, None] * (1 - t_[None]) + uv[k[:, 1]][:, None] * t_[None]).reshape(-1, 2); fold, info = (cv2.imread(f + p, cv2.IMREAD_UNCHANGED).astype("f4") for p in ("_fold.png", "_info.png")); size = fold.shape[0]; m = h["metres"]; yy, xx = np.mgrid[:size, :size]; px = np.stack([(xx + .5) / size, 1 - (yy + .5) / size], -1).reshape(-1, 2)
    # only on the edge's own flat piece: what lies beside it in the picture is another part of the garment
    c, label = connected(q, k, uv, T); own = np.zeros((size, size), "i4")
    for tri, z in zip(np.round(np.stack([uv[T][..., 0], 1 - uv[T][..., 1]], 2) * size * 16 - 8).astype("i4"), c[T[:, 0]]):
        cv2.fillConvexPoly(own, tri, int(z) + 1, shift=4)
    grow = own.astype("f4")
    for _ in range(4):
        grow = np.where(grow > 0, grow, cv2.dilate(grow, np.ones((3, 3))))
    own = grow.reshape(-1).astype(int) - 1; d = np.full(size * size, np.inf); i = np.zeros(size * size, int)
    for z in np.unique(label):
        g, there = np.flatnonzero(label == z), np.flatnonzero(own == z); d[there], j = cKDTree(q[g]).query(px[there], distance_upper_bound=(wide + soft) / m); i[there] = g[np.minimum(j, len(g) - 1)]
    ok = np.isfinite(d); at = np.flatnonzero(ok); d = d[ok] * m; out = px[at] - q[i[ok]]; out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9); w = np.clip((wide + soft - d) / soft, 0, 1); w = w * w * (3 - 2 * w); F = fold.reshape(-1, 3); I = info.reshape(-1, 4); v = F[at][:, [2, 1]] / 127.5 - 1; up = (v * out).sum(1); side = v[:, 0] * out[:, 1] - v[:, 1] * out[:, 0]
    # what is common to one stretch of edge at one distance: its seam
    lab = label[i[ok]] * 1000 + np.minimum(999, (d / m * size).astype(int)); order = np.argsort(lab, kind="stable"); ls = lab[order]; cuts = np.flatnonzero(np.r_[True, ls[1:] != ls[:-1]]); mid = np.empty(len(lab)); shade = np.empty(len(lab)); r = I[at, 2]
    for s, z in zip(cuts, np.r_[cuts[1:], len(ls)]):
        g = order[s:z]; mid[g] = np.median(up[g]); shade[g] = np.median(r[g])
    grid = np.full(size * size, 0.0); hold = np.zeros(size * size); hold[at] = 1; grid[at] = mid; big = cv2.GaussianBlur(grid.reshape(size, size), (0, 0), .007 / m * size) / np.maximum(cv2.GaussianBlur(hold.reshape(size, size), (0, 0), .007 / m * size), 1e-6); thin = mid - big.reshape(-1)[at]  # a seam is thin; a slope of the whole band is what the lost strip left
    keep = thin * out.T; v = v * (1 - w[:, None]) + keep.T * w[:, None]; z = np.sqrt(np.maximum(1 - (v ** 2).sum(1), .05)); F[at] = np.stack([z, v[:, 1], v[:, 0]], 1) * 127.5 + 127.5; I[at, 2] = r * (1 - w) + np.maximum(shade, 190) * w
    cv2.imwrite(f + "_fold.png", np.clip(np.round(fold), 0, 255).astype("u1")); cv2.imwrite(f + "_info.png", np.clip(np.round(info), 0, 255).astype("u1")); h.pop("arrays"); pack.write(f + ".people", a, clean_hems=True, **h); print(name, len(k), "edges of hems", flush=True)


def quiet(name, much=.82):
    """The picture of a gathered skirt held one row of upright ribs, all straight on the flat piece: on the flared side they stood askew and followed no fold. What is wide in it goes, seams and cloth stay."""
    f = os.path.join(paths.PEOPLE, "outfits", name); h, a = pack.read(f + ".people")
    if h.get("quiet"):
        return
    I, D = (cv2.imread(f + p, cv2.IMREAD_UNCHANGED).astype("f4") for p in ("_fold.png", "_info.png")); px = h["metres"] / I.shape[0]; v = I[..., 1:3] / 127.5 - 1; far = np.clip((D[..., 1] / 255 * .025 - .006) / .008, 0, 1)[..., None]; v -= cv2.GaussianBlur(v, (0, 0), .0035 / px) * much * far; I[..., 1:3] = v * 127.5 + 127.5; I[..., 0] = np.sqrt(np.maximum(1 - (v ** 2).sum(2), .05)) * 127.5 + 127.5
    D[..., 2:3] += (np.maximum(cv2.GaussianBlur(D[..., 2], (0, 0), .012 / px)[..., None], D[..., 2:3]) - D[..., 2:3]) * .6 * far; cv2.imwrite(f + "_fold.png", np.clip(np.round(I), 0, 255).astype("u1")); cv2.imwrite(f + "_info.png", np.clip(np.round(D), 0, 255).astype("u1")); h.pop("arrays"); pack.write(f + ".people", a, quiet=True, **h)


def connected(q, k, uv, T):
    """Which flat piece each point of the garment and each place along the edges belongs to."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    c = connected_components(coo_matrix((np.ones(3 * len(T)), (T.ravel(), np.roll(T, -1, 1).ravel())), (len(uv),) * 2), directed=False)[1]; return c, np.repeat(c[k[:, 0]], 9)


WHO = dict(f=(2, "f"), m=(8, "m"))
MEN = ("tee", "tee_wide", "hoodie", "shirt", "shirt_short", "polo", "jersey", "blazer", "jeans", "trousers", "joggers", "shorts", "shorts_sport")


if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or sorted(n[:-7] for n in os.listdir(os.path.join(paths.PEOPLE, "outfits")) if n.endswith(".people"))
    for name in names:
        h, a = pack.read(os.path.join(paths.PEOPLE, "outfits", name + ".people"))
        if name == "blouse":
            smooth()
        if name in ("skirt_midi", "skirt_flared"):
            quiet(name)
        if h["slot"] in ("top", "bottom", "full"):
            hem(name, *WHO["m" if name in MEN else "f"])
