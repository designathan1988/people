"""Eyebrows and eyelashes hair by hair, as thin ribbons whose every point hangs on four points of the scan and follows its expressions."""
import functools

import numpy as np

import ict
from meshes import normals, triangles

SEED = 7


def _step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _skin():
    d = ict.load()
    p = d["p"].astype(float)
    tri, _ = triangles(d["fv"][:9230])
    return d, p, tri, normals(p, tri)


def brows():
    """(hairs, points, 3) places in the scan's centimetres, with the triangle and parts of each root."""
    d, p, tri, n = _skin()
    r = np.random.default_rng(SEED)
    c = p[tri].mean(1)
    ok = (c[:, 2] > 6) & (np.abs(c[:, 0]) > .5) & (np.abs(c[:, 0]) < 6.2) & (c[:, 1] > 3.9) & (c[:, 1] < 6.9)
    t = tri[ok]
    area = np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1)
    n_try = 60000
    k = r.choice(len(t), n_try, p=area / area.sum())
    u, v = np.sqrt(r.random(n_try)), r.random(n_try)
    b = np.stack([1 - u, u * (1 - v), u * v], 1)
    q = np.einsum("ic,icd->id", b, p[t[k]])
    x, side = np.abs(q[:, 0]), np.sign(q[:, 0])
    s = (x - 1.10) / 4.15
    mid = 4.92 + .70 * np.sin(np.clip(np.maximum(s, 0) / .70, 0, 1) * 1.45) - 1.45 * np.maximum(s - .64, 0) ** 1.35
    wide = .62 * _step(-.16, .10, s) * (1 - .30 * s) * (1 - .55 * _step(.80, 1.12, s)) + .05  # wider than any brow: each face keeps the hairs its picture shows
    y = (q[:, 1] - mid) / wide
    dense = np.exp(-np.abs(y) ** 4.0 * 1.0) * (s < 1.14) * (s > -.12) * (.35 + .65 * _step(-.12, .12, s)) * (1 - .60 * _step(.78, 1.12, s))  # both ends thin out
    keep = r.random(n_try) < dense * .40
    q, b, k, s, y, side = q[keep], b[keep], k[keep], s[keep], y[keep], side[keep]
    m = len(q)
    a = 1.50 - 1.25 * _step(0, .42, s) - .42 * _step(.45, 1, s) - y * (.42 - .15 * s) + r.normal(size=m) * .13
    nn = np.einsum("ic,icd->id", b, n[t[k]]); nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    up = np.array([0, 1.0, 0]) - nn * nn[:, 1:2]; up /= np.linalg.norm(up, axis=1, keepdims=True)
    out = np.cross(up, nn)  # to the person's left
    go = out * (side * np.cos(a))[:, None] + up * np.sin(a)[:, None] + nn * (.24 + .10 * r.random(m))[:, None]
    go /= np.linalg.norm(go, axis=1, keepdims=True)
    bend = out * (side * .10)[:, None] + up * (-.06 - .10 * y)[:, None] - nn * .25
    size = (.50 + .30 * _step(.05, .4, s) - .36 * _step(.70, 1.08, s)) * (.60 + .5 * r.random(m))
    h = np.linspace(0, 1, 3)[None, :, None]
    path = q[:, None] - nn[:, None] * .012 + (go[:, None] * h + bend[:, None] * h * h) * size[:, None, None]
    width = np.full(m, .0100) * (.70 + .6 * r.random(m))
    return dict(path=path, idx=t[k], parts=b, width=width, seed=np.minimum((r.integers(0, 7, m) + np.clip(.10 + .22 * np.abs(y) + .10 * r.random(m), 0, .5)) / 7.3 + .002, .999))  # the shader takes a hair's shade from the parts of 7.3 seeds: dark ones in the core of the brow, lighter at its edges, all a step darker than the hair of the head


def lash_plates():
    """The scan's lash strips as grids: (upper?, side, 6 rows from root to tip, 19 columns from the nose outward)."""
    d = ict.load()
    p, uv = d["p"].astype(float), d["vt"]
    k = d["material"] == "M_EyeLashes"
    out = []
    for side in (-1, 1):
        pairs = {(int(v), int(t)) for f, tf in zip(d["fv"][k], d["ft"][k]) for v, t in zip(f, tf) if np.sign(p[v, 0]) == side}
        pt = np.array(sorted(pairs))
        layer = np.floor((uv[pt[:, 1], 1] - .005) / .167).astype(int)
        for c in np.unique(layer):
            q = pt[layer == c]
            v = uv[q[:, 1], 1]
            rows = np.unique(np.round(v, 3))
            g = np.array([[r[0] for r in sorted(q[np.abs(v - l) < .002].tolist(), key=lambda r: uv[r[1], 0])] for l in rows])
            eye = np.array([side * 3.1, 3.6, 8.0])
            if np.linalg.norm(p[g[0]] - eye, axis=1).mean() > np.linalg.norm(p[g[-1]] - eye, axis=1).mean():
                g = g[::-1]
            if abs(p[g[0, 0], 0]) > abs(p[g[0, -1], 0]):
                g = g[:, ::-1]
            out.append((bool(p[g].mean((0, 1))[1] > 3.35), side, g))
    return sorted(out, key=lambda x: not x[0])


def lashes():
    r = np.random.default_rng(SEED + 1)
    idx, share, width, seed = [], [], [], []
    for layer, (upper, side, g) in enumerate(lash_plates()):
        n = 62 if upper else 40
        for i in range(n):
            x = .6 + 16.6 * (i + r.random() * .9) / n
            lean = (np.round(x / 1.05 + layer * .37) * 1.05 - layer * .39 - x) * .62 + (r.random() - .5) * .35  # small bundles that close at the tip
            size = (.60 + .36 * r.random()) if upper else (.42 + .36 * r.random())
            h = np.linspace(0, 1, 5 if upper else 4)
            rows, cols = h * 5 * size, np.clip(x + lean * h * h, 0, 17.999)
            a, c = np.minimum(rows.astype(int), 4), cols.astype(int)
            fa, fc = rows - a, cols - c
            idx.append(np.stack([g[a, c], g[a, c + 1], g[a + 1, c], g[a + 1, c + 1]], 1))
            share.append(np.stack([(1 - fa) * (1 - fc), (1 - fa) * fc, fa * (1 - fc), fa * fc], 1))
            width.append(.0135 if upper else .0085); seed.append(r.random())
    return idx, share, width, seed


@functools.lru_cache(None)
def ribbons():
    """All hairs as one list: per point four scan points, shares, an offset (cm of the scan); per hair corner pairs and triangles."""
    P, W, O, H, S, D, T, pieces = [], [], [], [], [], [], [], {}
    n = 0

    def hair(idx, share, off, width, seed, rows):
        nonlocal n
        k = len(idx)
        h = np.linspace(0, 1, k)
        P.append(idx); W.append(share); O.append(off); H.append(h); S.append(np.full(k, seed)); D.append(width * (1 - .88 * h ** 2))
        for i in range(k - 1):
            a = n + i
            rows.append([a * 2, a * 2 + 1, a * 2 + 2]); rows.append([a * 2 + 1, a * 2 + 3, a * 2 + 2])
        n += k
    b = brows()
    p = ict.load()["p"].astype(float)
    rows = []
    for i in range(len(b["path"])):
        root = b["parts"][i] @ p[b["idx"][i]]
        k = b["path"].shape[1]
        hair(np.tile(np.r_[b["idx"][i], b["idx"][i][0]], (k, 1)), np.tile(np.r_[b["parts"][i], 0], (k, 1)), b["path"][i] - root, b["width"][i], b["seed"][i], rows)
    pieces["brow"] = np.array(rows)
    rows = []
    for idx, share, w, s in zip(*lashes()):
        lash = (p[idx] * share[..., None]).sum(1); long = np.linalg.norm(np.diff(lash, axis=0), axis=1).sum(); t = np.linspace(0, 1, len(idx)); curl = np.stack([0 * t, .08 * t + .47 * t * t, -.14 * t * t], 1) * long if len(idx) == 5 else np.zeros((len(idx), 3))  # upper lashes turn up towards their tips
        hair(idx, share, curl, w, s, rows)
    pieces["lash"] = np.array(rows)
    cat = np.concatenate
    return dict(idx=cat(P), share=cat(W), offset=cat(O), along=cat(H), seed=cat(S), width=cat(D), pieces=pieces)


if __name__ == "__main__":
    f = ribbons()
    print({k: v.shape for k, v in f.items() if k != "pieces"}, {k: len(v) for k, v in f["pieces"].items()})
