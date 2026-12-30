"""Small things written into the pictures of finished clothes: where every button lies, buttonholes, and where jeans are washed out.

Run it after everything that draws the clothes' pictures again: python3 trims.py [name ...]. It may be run twice: what is written already is found and left.
- Button: _fold is (128, 128, 0) all over it, (255, 128, 0) where it is metal; _info's G and A are the place on it, from -1.5 to 1.5 radii. The shaders draw rim, holes and thread from that, sharp at any distance.
- All pictures are packed as tight as the format allows, without changing a point: a third smaller.
- Leggings and track jackets are of smooth fine knit (WEAVE), not of open mesh.
- Jeans: _info's A, 0 to .20, is how far the blue is washed out: thighs, knees, seat, creases at the hip and behind the knee. Above .25 it is metal, as ever."""
import glob
import os
import sys

import cv2
import numpy as np
from numba import njit
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import compose
import pack
import paths
from tailor import step

OUT = os.path.join(paths.PEOPLE, "outfits")
WASHED = ("jeans", "jeans_slim")
WEAVE = dict(leggings=("tricot", .80), track_jacket=("tricot", .76))  # weave, roughness
ACROSS = ("blazer", "blazer_fitted", "coat")  # their buttonholes lie level, those of shirts stand


@njit(cache=True)
def fill(uv, t, v, n):
    """Values of the points spread over the faces on the picture; -9 where there is no cloth."""
    out = np.full((n, n, v.shape[1]), -9.0)
    for f in range(len(t)):
        a, b, c = t[f]; x0, y0, x1, y1, x2, y2 = uv[a, 0], uv[a, 1], uv[b, 0], uv[b, 1], uv[c, 0], uv[c, 1]; d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(d) < 1e-12:
            continue
        for y in range(max(0, int(min(y0, y1, y2))), min(n - 1, int(max(y0, y1, y2)) + 1) + 1):
            for x in range(max(0, int(min(x0, x1, x2))), min(n - 1, int(max(x0, x1, x2)) + 1) + 1):
                px, py = x + .5, y + .5; k1 = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / d; k2 = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / d
                if k1 >= -.02 and k2 >= -.02 and k1 + k2 <= 1.02:
                    for e in range(v.shape[1]):
                        out[y, x, e] = (1 - k1 - k2) * v[a, e] + k1 * v[b, e] + k2 * v[c, e]
    return out


def found(uv, t, metres):
    """Every button: its points, middle and radius on the picture (metres). A small round piece with a ring of ten points."""
    n = len(uv); g = coo_matrix((np.ones(3 * len(t)), (t.reshape(-1), t[:, [1, 2, 0]].reshape(-1))), (n, n)); k, l = connected_components(g, False); many = np.bincount(l[t[:, 0]], minlength=k); out = []
    for i in np.flatnonzero((many >= 14) & (many <= 60)):
        v = np.flatnonzero(l == i); p = uv[v] * metres; lo, hi = p.min(0), p.max(0); c, r = (lo + hi) / 2, (hi - lo).max() / 2; d = np.linalg.norm(p - c, axis=1)
        if .004 < r < .0125 and (hi - lo).min() / (hi - lo).max() > .84 and (d > r * .94).sum() >= 4 and d.min() < r * .25:
            out.append((v, c, r))
    return out


def washed(P, J):
    """How far the blue is gone at each place of the body, 0 to 1: after worn jeans."""
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]; hip, knee, foot = J[43], J[3], J[7]; k = hip[1] / .84; t = ((y - knee[1]) / (hip[1] - knee[1])).clip(0, 1); s = ((knee[1] - y) / (knee[1] - foot[1])).clip(0, 1)
    ax, az = knee[0] + (hip[0] - knee[0]) * t + (foot[0] - knee[0]) * s, knee[2] + (hip[2] - knee[2]) * t + (foot[2] - knee[2]) * s; a = np.arctan2(x - ax, z - az); back = np.abs(np.abs(a) - np.pi); crotch = hip[1] - .075 * k
    rng = np.random.default_rng(8); soft = ndimage.gaussian_filter(rng.normal(0, 1, y.shape), 14, mode="wrap"); soft /= soft.std()
    f = .80 * np.exp(-((a - .12) / .62) ** 2) * step(knee[1] + .02 * k, knee[1] + .16 * k, y) * step(hip[1] + .02 * k, hip[1] - .13 * k, y)
    f = np.maximum(f, .85 * np.exp(-((y - knee[1] - .005) / (.070 * k)) ** 2 - (a / .75) ** 2)); f = np.maximum(f, .34 * np.exp(-(a / .8) ** 2) * step(knee[1], knee[1] - .08 * k, y))
    f = np.maximum(f, .78 * np.exp(-((y - hip[1] + .015 * k) / (.095 * k)) ** 2 - ((x - .082 * k) / (.060 * k)) ** 2) * (z < hip[2])); f = np.maximum(f, .36 * np.exp(-(back / .7) ** 2) * step(hip[1], hip[1] - .10 * k, y))
    front = step(hip[2] + .01, hip[2] + .05, z)  # creases that run from the fork out to the hip
    for i in range(6):
        u = (x - .018 * k) / (.115 * k); line = crotch + (.012 + .0165 * i) * k + (.030 + .007 * i) * k * u - .012 * k * u * u + .0016 * soft; d = (y - line) / k; on = front * step(.02, .20, u) * step(1.10 - .06 * i, .62, u) * (1 - .09 * i); f = f + on * (.62 * np.exp(-(d / .0030) ** 2) - .26 * np.exp(-((d + .0072) / .0034) ** 2))
    near = np.exp(-((y - knee[1] - .005) / (.080 * k)) ** 2 - (back / 1.0) ** 2); warp = .009 * soft; some = .35 + .65 * step(-.6, .9, np.roll(soft, 137, 1))  # the comb behind the knee: crooked, and never whole
    for way in (-1, 1):
        q = (y + way * .55 * (x - ax) + warp) / (.026 * k); f = f + near * some * (.40 * np.abs(np.cos(q * np.pi)) ** 7 - .08)
    return (f * (1 + .10 * soft)).clip(0, 1)


def trims(name):
    f = os.path.join(OUT, name + ".people"); h, d = pack.read(f)
    if h["slot"] == "shoes":
        return
    if name in WEAVE and h["look"]["weave"] != WEAVE[name][0]:
        h["look"].update(weave=WEAVE[name][0], rough=WEAVE[name][1]); new = os.path.join(OUT, ".new_" + name); pack.write(new, d, **{k: v for k, v in h.items() if k != "arrays"}); os.replace(new, f); print(name, "is of", WEAVE[name][0])
    fit = next(k for k in "fmgb" if "fit_" + k in d); b = compose.Body(dict(body=dict(f=0, m=8, g=6, b=14)[fit])); P = np.asarray(compose.garment_points(d, h, fit, b.p)); T = d["index"].astype(int); uv = d["uv"] / 65535.0; uv[:, 1] = 1 - uv[:, 1]
    fold, info = [cv2.imread(f[:-7] + e, -1) for e in ("_fold.png", "_info.png")]; n = len(info); m = h["metres"]; told = []
    if name in WASHED and not ((info[..., 3] > 8) & (info[..., 3] < 60)).mean() > .01:
        at = fill(uv * n, T, P, n); on = at[..., 1] > -5; i = ndimage.distance_transform_edt(~on, return_distances=False, return_indices=True); w = washed(at[i[0], i[1]], np.asarray(b.joints)); w = cv2.GaussianBlur(w, (0, 0), .8); a = info[..., 3]; info[..., 3] = np.where(a > 60, a, np.round(w * .20 * 255)).astype("u1"); told.append("washed %.2f" % w[on].mean())
    knobs = found(uv, T, m)
    if knobs:
        yy, xx = np.mgrid[0:n, 0:n]; mine = np.concatenate([v for v, _, _ in knobs]); rest = ~np.isin(T[:, 0], mine); other = fill(uv * n, T[rest], np.zeros((len(P), 1)), n)[..., 0] > -5; tree = cKDTree(P[T[rest]].mean(1)); done = 0; others = []
        for k in [k for k in "mgb" if k != fit and "fit_" + k in d]:
            p = np.asarray(compose.garment_points(d, h, k, compose.Body(dict(body=dict(f=0, m=8, g=6, b=14)[k])).p)); others.append((p, cKDTree(p[T[rest]].mean(1))))
        for v, c, r in knobs:
            q = np.stack([(xx + .5) / n * m - c[0], -((yy + .5) / n * m - c[1])], -1) / r; on = (np.abs(q).max(-1) < 1.45) & ~other; ci = (int(c[1] / m * n), int(c[0] / m * n))
            if fold[ci][0] == 0:
                continue
            metal = info[ci][3] > 128; info[..., 1][on] = np.round((q[on][:, 0] / 3 + .5) * 255); info[..., 3][on] = np.round((q[on][:, 1] / 3 + .5) * 255); fold[on] = (0, 128, 255 if metal else 128); done += 1
            # its hole, in the cloth beneath
            mid = P[v].mean(0); near = T[rest][tree.query(mid, k=12)[1]]; t = min(near, key=lambda t: np.linalg.norm(P[t].mean(0) - mid)); e, E = np.stack([uv[t[1]] - uv[t[0]], uv[t[2]] - uv[t[0]]]) * m, np.stack([P[t[1]] - P[t[0]], P[t[2]] - P[t[0]]]); M = np.linalg.pinv(E) @ e
            size = np.linalg.norm(np.cross(P[near[:, 1]] - P[near[:, 0]], P[near[:, 2]] - P[near[:, 0]]), axis=1); front = near[(np.linalg.norm(uv[near].mean(1) - uv[t].mean(0), axis=1) * m < .05) & (size > .3 * size.max())]; front = front if len(front) else t[None]  # which way up is there: from the broad faces round it, not from a sliver at its edge
            D = np.concatenate([np.stack([uv[q[1]] - uv[q[0]], uv[q[2]] - uv[q[0]]]) * m for q in front]); G = np.concatenate([np.stack([P[q[1]] - P[q[0]], P[q[2]] - P[q[0]]]) for q in front]); up = np.linalg.lstsq(G, D, rcond=1e-3)[0].T @ np.array([0, 1.0, 0]); up /= max(np.linalg.norm(up), 1e-9); side = np.array([-up[1], up[0]]); o = uv[t[0]] * m + (mid - P[t[0]]) @ M
            for p, tr in others:  # on other bodies the button lies a little elsewhere on the cloth: the middle of them all
                c_ = p[v].mean(0); q_ = T[rest][tr.query(c_)[1]]; at = uv[q_].mean(0) * m + (c_ - p[q_].mean(0)) @ M; o = np.stack([o, at]) if o.ndim == 1 else np.concatenate([o, at[None]])
            if o.ndim > 1:
                near_ = np.linalg.norm(o - o[0], axis=1) < .03; o = o[near_].mean(0)
            g = np.stack([(xx + .5) / n * m - o[0], (yy + .5) / n * m - o[1]], -1); a, w = g @ up, g @ side
            if name in ACROSS:
                a, w = w - .004, a
            half = r + .0022; s = np.exp(-(w / .0010) ** 2) * step(half + .0006, half - .0006, np.abs(a)); rim = np.exp(-((np.abs(w) - .0016) / .0009) ** 2) * step(half + .0012, half, np.abs(a)); k = ~on & (np.abs(g).max(-1) < .03) & (fold[..., 0] > 60); info[..., 2] = np.where(k, np.clip(info[..., 2] - 110 * s + 14 * rim, 0, 255), info[..., 2]).astype("u1"); H = (rim * .0005 - s * .0006) * n / m; gx, gy = np.gradient(H, axis=1), np.gradient(H, axis=0); fold[..., 2] = np.where(k, np.clip(fold[..., 2] - gx * 90, 0, 255), fold[..., 2]).astype("u1"); fold[..., 1] = np.where(k, np.clip(fold[..., 1] + gy * 90, 0, 255), fold[..., 1]).astype("u1")
        told.append("%d buttons, %d written" % (len(knobs), done))
    # round every piece the picture takes on the zone beside it: coarse faces of the lighter versions cut across the hollows of an outline, and showed another cloth's colour there
    on = fill(uv * n, T, np.zeros((len(P), 1)), n)[..., 0] > -5; i = ndimage.distance_transform_edt(~ndimage.binary_erosion(on), return_distances=False, return_indices=True); z = np.where(on, info[..., 0], info[..., 0][i[0], i[1]])
    if (np.abs(z.astype(int) - info[..., 0]) > 8).mean() > .002:
        info[..., 0] = z; told.append("zones carried on round the pieces")
    for e, a in (("_fold.png", fold), ("_info.png", info)):
        new = os.path.join(OUT, ".new_" + name + e); cv2.imwrite(new, a, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        if told or os.path.getsize(new) < .97 * os.path.getsize(f[:-7] + e):
            os.replace(new, f[:-7] + e)
        else:
            os.remove(new)
    print(name, ", ".join(told) or "nothing new", [os.path.getsize(f[:-7] + e) for e in ("_fold.png", "_info.png")], flush=True)


if __name__ == "__main__":
    for n_ in sys.argv[1:] or sorted(os.path.basename(f)[:-7] for f in glob.glob(os.path.join(OUT, "*.people"))):
        trims(n_)
