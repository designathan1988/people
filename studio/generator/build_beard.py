"""Beards: guides that grow from the face and the strands between them.

Where hair stands, how long it gets and which way it lies are smooth fields over the face, so no style has a cut-out edge.
Places are in the neutral head's own frame (centimetres, face to +Z). `density` is mirrored in studio/src/skin_paint.glsl.js.
Usage: python3 build_beard.py"""
import json
import os

import cv2
import numpy as np
from scipy.spatial import cKDTree

import build_hair as bh
import pack
import paths
from build_hair import CELL, LOW, step, unit

G, K, STRANDS = 320, 20, 42000
# lengths in centimetres; wide: how far out from the middle the chin's hair reaches; loose: how far hair stands off
SLANT = .20
LIFT = .72  # the shader of the hair lifts every strand 2.6 mm along its normal: right for a head, a black rim round a jaw. The normals of a beard are this short, so it is lifted by less than two
STYLES = {
    "moustache": dict(name="Bigode", lip=.95, chin=0, side=0, wide=0, loose=.5),
    "goatee": dict(name="Cavanhaque", lip=.72, chin=1.3, side=0, wide=2.3, loose=.6),
    "short": dict(name="Barba curta", lip=.50, chin=.68, side=.46, wide=9, loose=.40),
    "full": dict(name="Barba cheia", lip=.95, chin=2.6, side=1.35, wide=9, loose=.65),
    "long": dict(name="Barba longa", lip=1.25, chin=8.0, side=2.4, wide=9, loose=1.0),
}


# the edge of the jaw from the lobe of the ear to the chin
EDGE = np.array([[7.1, -.6, .6], [6.75, -3.0, 1.9], [6.0, -5.0, 4.0], [4.3, -6.9, 7.2], [2.3, -8.0, 9.4], [0, -8.35, 10.0]])


def from_edge(p):
    """How far from the edge of the jaw."""
    q = np.abs(p) * [1, 0, 0] + p * [0, 1, 1]; far = np.full(len(p), 9.0)
    for a, b in zip(EDGE, EDGE[1:]):
        t = np.clip(((q - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)[:, None]; far = np.minimum(far, np.linalg.norm(q - a - t * (b - a), axis=1))
    return far


def rim(p):
    """1 on the edge of the jaw and before the ear, where one looks along the skin and hairs pile up; 0 on cheek and chin."""
    return np.maximum(step(1.7, .5, from_edge(p)), step(4.2, 2.6, p[:, 2])) * step(1.5, 3.5, np.abs(p[:, 0]))


def noise(p):
    x, y, z = p.T
    return .35 * np.sin(x * 2.3 + 1.1 * np.sin(y * 1.9)) + .30 * np.sin(z * 3.1 + y * 2.2 + 1.7) + .20 * np.sin(x * 6.1 - y * 5.3 + z * 4.7)


def parts(p):
    """How thick hair stands on the upper lip and on cheeks, jaw and throat."""
    ax, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    e = noise(p)
    line = -2.7 + 5.7 * np.exp(-np.maximum(z - 2.3, 0) / 2.5)  # from the sideburn down in a bow to the corner of the mouth
    cheek = step(line + .9, line - 1.0, y + .30 * e)
    cheek = cheek * (.55 + .45 * step(line, line - 2.4, y + .3 * e))
    ear = 1.35 + .95 * step(-3.6, -1.2, y)
    cheek = cheek * step(ear - .3, ear + 1.0, z + .25 * e)
    burn = step(1.0, 1.8, z) * step(4.1, 2.8, z + .3 * e) * step(4.0, 2.4, y + .3 * e) * step(-2.6, -.8, y)  # it hangs together with the hair before the ear
    cheek = np.maximum(cheek, .60 * burn)
    throat = -9.2 + 3.1 * step(5.4, 1.4, z)
    cheek = cheek * step(throat - 1.3, throat + 1.6, y + .25 * e)
    bare = np.exp(-((ax - 1.75) / .62) ** 2 - ((y + 4.75) / .50) ** 2) * step(8, 10, z)  # beside the tuft below the lip
    cheek = cheek * (1 - .80 * bare)
    out = 1.45 + 1.75 * np.clip((-1.2 - y) / 2.2, 0, 1) ** .8  # from under the wing of the nose down to outside the corner of the mouth
    lip = step(-1.05, -1.45, y + .10 * e) * step(out + .30, out - .45, ax + .15 * e) * step(-3.9, -3.2, y) * step(8.6, 9.6, z) * (1 - .18 * step(.40, .1, ax))
    return lip, cheek


def flow(p, n):
    ax, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    s = np.sign(p[:, 0]) * step(0, .35, ax)
    lip = step(-3.6, -2.9, y) * step(3.6, 2.9, ax) * step(8.6, 9.6, z)
    chin = step(3.2, 1.8, ax) * step(-3.6, -4.4, y)
    side = np.clip(1 - lip - chin, 0, 1)
    d = np.stack([s * lip * (.16 + .30 * ax), -(.80 * lip + 1.0 * chin + 1.0 * side), .25 * chin - .34 * side * step(-6, -2, y) + .18 * side * step(-6, -8, y)], 1)
    return unit(d - n * (d * n).sum(1, keepdims=True)), lip, chin, side


def grow(D, x, n, size, loose, long):
    """Guides leave the skin at a slant, bend along it and, when long, hang and gather below the chin."""
    P = np.zeros((G, K, 3)); high = np.zeros((G, K)); P[:, 0] = x; g = np.zeros(3); sub = 3
    f, *_ = flow(x, n); d = unit(f + n * (.12 + .40 * loose)); p = x.copy(); ds = np.maximum(size, .001) / (K - 1) / sub; s = np.zeros(G)
    away = np.zeros(G); skin = n.copy(); flat = step(1.3, .75, size)[:, None]; d = unit(d * (1 - flat) + unit(f + n * SLANT) * flat)  # a short hair runs at one slant all along: the strands beside a guide turn as it turns, and where it bent they went under the skin
    for k in range(1, K):
        for _ in range(sub):
            s += ds
            for i in range(G):
                away[i] = bh.away(D, LOW, CELL, p[i], g)
                if g.any():
                    skin[i] = g
            want = .03 + loose * .42 * (1 - np.exp(-s / 1.1))
            f = flow(p, skin)[0]; near = step(2.2, 1.0, away)[:, None]
            f = f * near + np.array([0, -1.0, .06]) * (1 - near)
            d = d + (f + skin * np.clip((want - away) * 1.6, -.6, .7)[:, None] * near - d) * np.minimum(ds * 2.4, .7)[:, None]
            if long:
                low = np.maximum(-7.5 - p[:, 1], 0)
                d[:, 0] -= ds * p[:, 0] * .055 * np.minimum(low, 3); d[:, 1] -= ds * .5
            d = unit(unit(d) * (1 - flat) + unit(f + skin * SLANT) * flat); p = p + d * ds[:, None]
            for i in range(G):
                w = bh.away(D, LOW, CELL, p[i], g); m = min(.02 + .5 * (want[i] - .03), .03 + 9 * (1 - flat[i, 0]), s[i] * SLANT + 9 * (1 - flat[i, 0]))
                if w < m:
                    p[i] += g * (m - w) * .8
                away[i] = max(w, 0)
        P[:, k] = p; high[:, k] = np.minimum(np.minimum(away, 1.6), .55 * s)
    return P, high


def main():
    h, a = pack.read(os.path.join(paths.PEOPLE, "library", "core.people"))
    head = bh.Head(); index, point = a["index"].reshape(-1), a["point"]
    q = next(x for x in h["pieces"] if x["name"] == "skin_face"); c = index[q["start"]:q["start"] + q["count"]].reshape(-1, 3)
    red = cv2.imread(os.path.join(paths.PEOPLE, "skins", "face_marks.png"), -1)[..., 2].astype(float) / 255  # the lips
    red = cv2.GaussianBlur(cv2.dilate(red, np.ones((9, 9))), (5, 5), 0)
    uv, tri, p = a["uv"], point[c], head.p; H, W = red.shape
    on_lip = lambda m: red[np.clip(((1 - m[:, 1]) * H).astype(int), 0, H - 1), np.clip((m[:, 0] * W).astype(int), 0, W - 1)]
    outside = (uv[c].mean(1)[:, 0] < .8) & (uv[c].mean(1)[:, 1] > .2)
    area = np.linalg.norm(np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]), axis=1) / 2 * outside
    lip, cheek = parts(p[tri].mean(1)); place = area * ((lip + cheek) > .001)
    r = np.random.default_rng(11)

    def density(x, m):
        lip, cheek = parts(x)
        return np.maximum(lip, cheek) * np.clip(1 - 1.6 * on_lip(m), 0, 1)

    def draw(n, even=False):
        out = []
        while sum(len(o[0]) for o in out) < n:
            t = r.choice(len(place), n, p=place / place.sum()); u = np.sort(r.random((n, 2)), 1); b = np.stack([u[:, 0], u[:, 1] - u[:, 0], 1 - u[:, 1]], 1)
            m = (uv[c[t]] * b[..., None]).sum(1); x = (p[tri[t]] * b[..., None]).sum(1); k = density(x, m); ok = (k > .02) if even else (r.random(n) < k)
            out.append((t[ok], b[ok], x[ok], k[ok]))
        return [np.concatenate(o)[:n] for o in zip(*out)]
    t, b, x, _ = draw(9000, True); far = np.full(len(x), 1e9); pick = [0]; near = 1 + 1.6 * step(1.8, .6, from_edge(x)) + 2 * np.exp(-((np.abs(x[:, 0]) - 2.9) / 1.0) ** 2 - ((x[:, 1] + 3.8) / 1.1) ** 2)  # every jaw has an edge of its own, and every mouth its corners: guides stand closer there
    for _ in range(G - 1):
        far = np.minimum(far, ((x - x[pick[-1]]) ** 2).sum(1)); pick.append(int((far * near).argmax()))
    t, b, x = t[pick], b[pick], x[pick]; n = unit((head.n[tri[t]] * b[..., None]).sum(1)); seed = r.random(G)
    st, sb, sp, sk = draw(STRANDS); sn = unit((head.n[tri[st]] * sb[..., None]).sum(1)); luck = r.random(STRANDS)

    def longs(s, q, nn):
        _, lip, chin, side = flow(q, nn); line = -2.7 + 5.7 * np.exp(-np.maximum(q[:, 2] - 2.3, 0) / 2.5)
        down = .36 + .54 * step(line + .3, line - 4.6, q[:, 1])  # short by the cheek's line, full length at the jaw
        throat = 1 - .50 * step(-7.3, -9.8, q[:, 1]) * step(10, 7, q[:, 2])
        down = down * (1 - .42 * rim(q))
        return lip * s["lip"] * (.75 + .16 * np.abs(q[:, 0])) + (chin * max(s["chin"], .01) + side * max(s["side"], s["chin"] * .5 if s["wide"] < 9 else 0) * down) * throat

    sets, highs, fades = [], [], []
    D = head.d.astype("f8")
    for name, s in STYLES.items():
        size = longs(s, x, n) * (.92 + .16 * seed)
        P, high = grow(D, x, n, size, s["loose"], s["chin"] > 4); sets.append(P); highs.append(high)
        # which strands this style has: fewer towards its edge, each its own share of the length there
        lip, cheek = parts(sp); q = np.maximum(lip, cheek); ax = np.abs(sp[:, 0]); e = noise(sp)
        if s["wide"] < 9:
            y_ = sp[:, 1]; edge = s["wide"] - .20 * np.maximum(-5.0 - y_, 0)  # narrower towards the point of the chin, without a cut edge
            ring = step(edge + .75, edge - .75, ax + .30 * e) * step(-3.2, -3.9, y_) if s["wide"] else 0
            corner = step(.80, .30, np.abs(ax - 2.85 - .22 * (y_ + 3.5)) + .15 * e) * step(-2.5, -3.1, y_) * step(-6.4, -5.0, y_) if s["wide"] else 0  # and one band from the moustache down to it
            q = np.maximum(lip, cheek * np.maximum(ring, corner))
        q = q * (1 - .75 * step(-7.6, -9.2, sp[:, 1]) * step(9.5, 6.5, sp[:, 2]))  # a throat is shaved, not planted with lone hairs
        q = q * (1 - .34 * rim(sp))
        q = q * step(.05, .14, q)  # and no lone hairs at all
        have = luck < q / np.maximum(np.maximum(lip, cheek), 1e-3)
        fades.append(np.where(have, np.clip(.12 + 1.0 * q, .05, 1), 0))
        print(name, "strands", int(have.sum()), "length", size.min().round(2), size.max().round(2))
    d, g = cKDTree(x).query(sp, k=5); w = np.maximum(1 - d[:, :4] / d[:, 4:], 1e-3) ** 2 / (d[:, :4] + .06); g = g[:, :4]; w /= w.sum(1, keepdims=True)
    lock = STRANDS // 7; li = r.integers(0, STRANDS, lock); _, near = cKDTree(sp[li]).query(sp); big = STRANDS // 60; bi = r.integers(0, STRANDS, big); _, wide = cKDTree(sp[bi]).query(sp)
    i2 = lambda v, s: np.clip(np.round(v * s), -32767, 32767).astype("i2"); u1 = lambda v: np.round(np.clip(v, 0, 1) * 255).astype("u1"); mid = (x[g] * w[..., None]).sum(1)
    size = pack.write(os.path.join(bh.OUT, "beard.people"), dict(guides=i2(np.stack(sets), 500), high=np.round(np.clip(np.stack(highs), 0, 5) * 50).astype("u1"), guide_point=tri[t].astype("u4"), guide_share=b.astype("f4"),
        strand_guide=g.astype("u2"), strand_share=np.round(w * 65535).astype("u2"), strand_offset=i2(sp - mid, 2000), strand_lock=i2(sp[li][near] - sp, 2000), strand_big=i2(sp[bi][wide] - sp, 2000),
        strand_seed=u1(np.stack([r.random(STRANDS), r.random(lock)[near], r.random(STRANDS), np.ones(STRANDS)], 1)), big_seed=u1(np.stack([r.random(big)[wide], r.random(big)[wide], r.random(STRANDS), r.random(STRANDS)], 1)),
        strand_fade=u1(np.stack(fades)), strand_normal=np.round(sn * LIFT * 127).astype("i1")),
        kind="beard", points=K, count=G, strands=STRANDS, sets=list(STYLES), step=.002, offset_step=.0005, high_step=.02)
    json.dump({k: v["name"] for k, v in STYLES.items()}, open(os.path.join(bh.OUT, "beard.json"), "w"), ensure_ascii=False, indent=1); print("beard", size, "area", (area * np.maximum(*parts(p[tri].mean(1)))).sum().round(1))


if __name__ == "__main__":
    main()
