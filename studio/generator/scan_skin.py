"""Lays photographed skin (pores, lines of the lips, blotches, sheen) over the painted face.

Only the skin is taken: the features of the head stay ours. The scan is bent until it lies on the neutral head, every texel of our drawing
looks up its place on it, and colour is told again as melanin and blood, so one photograph serves every tone. Run after paint_skin.py.
Usage: python3 scan_skin.py"""
import os
import sys

import cv2
import numpy as np
from numba import njit, prange
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

import pack
import paths
from build_hair import step, unit

SCAN = os.path.join(paths.CACHE, "free", "scanstore", "x"); FACE = os.path.join(SCAN, "Textures", "JPG", "Face"); OUT = os.path.join(paths.PEOPLE, "skins")
KEEP = os.path.join(paths.CACHE, "painted")  # the painted pictures as they were
SIZE = 4096
# the same places seen from the front, ours and the scan's (x, y); the left half is the mirror
MARKS = [(-4.45, 3.42, -4.23, 29.78), (-4.7, 3.4, -4.45, 29.75), (-2.12, 3.35, -2.16, 29.75), (-1.80, 3.18, -1.80, 29.50), (-3.2, 4.05, -3.3, 30.40), (-4.0, 3.86, -3.9, 30.24), (-2.55, 3.88, -2.55, 30.18),
         (-3.3, 2.93, -3.3, 29.33), (-4.0, 3.04, -3.95, 29.44), (-2.5, 3.04, -2.5, 29.38), (-3.2, 4.30, -3.3, 30.72), (0, 3.65, 0, 30.12), (0, .1, 0, 27.0), (-1.87, -.20, -1.69, 26.33), (-1.35, -1.05, -1.3, 25.85), (0, -1.0, 0, 25.75),
         (0, -2.25, 0, 24.85), (-2.35, -3.52, -2.5, 23.4), (0, -3.28, 0, 23.72), (0, -3.95, 0, 23.1), (0, -5.30, 0, 21.75), (0, -6.7, 0, 20.4), (0, -7.9, 0, 19.4), (0, 8.0, 0, 34.0), (-4.5, 5.6, -4.3, 32.0), (-5.5, 0, -5.2, 27.0)]

# what belongs to the one person of the scan: a scar on the chin, a scratch beside the nose. Middle and half size on our drawing of SIZE, and where the clean skin laid over it comes from
SCARS = [(1834, 2252, 62, 40, -150, 34), (1937, 1090, 42, 58, -96, 44)]


@njit(cache=True)
def draw(P, T, W, H, Z, I, B):
    for t in range(len(T)):
        a, b, c = P[T[t, 0]], P[T[t, 1]], P[T[t, 2]]
        x0, x1 = max(int(min(a[0], b[0], c[0])), 0), min(int(max(a[0], b[0], c[0])) + 1, W - 1); y0, y1 = max(int(min(a[1], b[1], c[1])), 0), min(int(max(a[1], b[1], c[1])) + 1, H - 1)
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                u = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / d; v = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / d; w = 1 - u - v
                if u < -1e-3 or v < -1e-3 or w < -1e-3:
                    continue
                z = u * a[2] + v * b[2] + w * c[2]
                if z > Z[y, x]:
                    Z[y, x] = z; I[y, x] = t; B[y, x, 0] = u; B[y, x, 1] = v; B[y, x, 2] = w


@njit(parallel=True, cache=True)
def nearest(Q, P, T, near, uv):
    """The place on the triangles' drawing nearest to each point, among the triangles around the vertices given."""
    out = np.zeros((len(Q), 2)); far = np.zeros(len(Q))
    for i in prange(len(Q)):
        best = 1e18
        for t in near[i]:
            if t < 0:
                continue
            a, b, c = P[T[t, 0]], P[T[t, 1]], P[T[t, 2]]; u, v, w = b - a, c - a, Q[i] - a
            uu, uv_, vv, wu, wv = (u * u).sum(), (u * v).sum(), (v * v).sum(), (w * u).sum(), (w * v).sum(); d = uu * vv - uv_ * uv_ + 1e-15
            s, r = (vv * wu - uv_ * wv) / d, (uu * wv - uv_ * wu) / d; s = min(max(s, 0.0), 1.0); r = min(max(r, 0.0), 1 - s); e = ((a + u * s + v * r - Q[i]) ** 2).sum()
            if e < best:
                best = e; out[i] = uv[T[t, 0]] * (1 - s - r) + uv[T[t, 1]] * s + uv[T[t, 2]] * r
        far[i] = best ** .5
    return out, far


def ours():
    h, a = pack.read(os.path.join(paths.PEOPLE, "library", "core.people")); q = next(x for x in h["pieces"] if x["name"] == "skin_face")
    T = a["index"].reshape(-1)[q["start"]:q["start"] + q["count"]].reshape(-1, 3).astype(int); own = a["own"].astype(float)
    return own[np.minimum(a["point"], len(own) - 1)], a["uv"].astype(float), T


def scan():
    v, vt, F = [], [], []
    for l in open(os.path.join(SCAN, "OBJ", "Head.obj")):
        s = l.split()
        if s and s[0] == "v":
            v.append([float(x) * 100 for x in s[1:4]])
        elif s and s[0] == "vt":
            vt.append([float(x) for x in s[1:3]])
        elif s and s[0] == "f":
            q = [tuple(int(i) for i in x.split("/")[:2]) for x in s[1:]]; F += [[q[0], q[k], q[k + 1]] for k in range(1, len(q) - 1)]
    F = np.array(F) - 1; key, inv = np.unique(F.reshape(-1, 2), axis=0, return_inverse=True); return np.array(v)[key[:, 0]], np.array(vt)[key[:, 1]], inv.reshape(-1, 3)


def front(P, T, y1, k=60):
    Q = np.stack([(P[:, 0] + 12) * k, (y1 - P[:, 1]) * k, P[:, 2]], 1); Z = np.full((26 * k, 24 * k), -1e9); draw(Q, T, 24 * k, 26 * k, Z, np.zeros(Z.shape, int), np.zeros(Z.shape + (3,))); return lambda x, y: Z[int((y1 - y) * k), int((x + 12) * k)]


def bend(P, T, S, U):
    za, zb = front(P, T, 15), front(S, U, 42); A, B = [], []
    for x, y, p, q in MARKS:
        for s in ((1, -1) if x else (1,)):
            a, b = za(x * s, y), zb(p * s, q)
            if a > -100 and b > -100:
                A.append((x * s, y, a)); B.append((p * s, q, b))
    A, B = np.array(A), np.array(B); print("marks", len(A)); S = RBFInterpolator(B, A, kernel="thin_plate_spline", smoothing=.002)(S)
    use = np.unique(T); n = np.zeros_like(P); f = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    for i in range(3):
        np.add.at(n, T[:, i], f)
    n = unit(n); m = np.concatenate([P[use], P[T].mean(1)]); mn = np.concatenate([n[use], unit(f)]); tree = cKDTree(m)
    for wide in (3, 2.4, 1.8, 1.4, 1.1, .9, .8, .7):
        n2 = np.zeros_like(S); g = np.cross(S[U[:, 1]] - S[U[:, 0]], S[U[:, 2]] - S[U[:, 0]])
        for i in range(3):
            np.add.at(n2, U[:, i], g)
        n2 = unit(n2); d, i = tree.query(S, k=6); same = (mn[i] * n2[:, None]).sum(-1); pick = (d + 3 * (same < .5)).argmin(1); r = np.arange(len(S)); i = i[r, pick]
        off = ((m[i] - S) * mn[i]).sum(1, keepdims=True) * mn[i]; good = (d[r, pick] < 1.6) & (same[r, pick] > .5); some = np.flatnonzero(good)
        q, j = cKDTree(S[some]).query(S, k=40); w = np.exp(-(q / wide) ** 2); S = S + (off[some][j] * w[..., None]).sum(1) / (w.sum(1, keepdims=True) + .02)
    print("lies within", np.percentile(tree.query(S[S[:, 1] > -8])[0], [50, 90]).round(3), "cm"); return S


def main():
    os.makedirs(KEEP, exist_ok=True)
    P, uv, T = ours(); S, st, U = scan(); S = bend(P, T, S, U)
    # each texel of the drawing: its place on our head, then on the scan's drawing; a coarse map is enough, it is smooth
    z = SIZE // 4; Q = np.stack([uv[:, 0] * z, (1 - uv[:, 1]) * z, np.zeros(len(uv))], 1); Z = np.full((z, z), -1e9); I = np.full((z, z), -1); B = np.zeros((z, z, 3)); draw(Q, T, z, z, Z, I, B); at = I >= 0
    p = (P[T[I[at]]] * B[at][..., None]).sum(1); around = [[] for _ in S]
    for t, q in enumerate(U):
        for e in q:
            around[e].append(t)
    ring = np.full((len(S), 8), -1); [ring[i].__setitem__(slice(0, min(len(a), 8)), a[:8]) for i, a in enumerate(around)]
    _, i = cKDTree(S).query(p, k=6); to, far = nearest(p, S, U, ring[i].reshape(len(p), -1), st)
    X = np.zeros((z, z, 2), "f4"); X[at] = np.stack([to[:, 0], 1 - to[:, 1]], 1) * 8192; place = np.zeros((z, z, 3), "f4"); place[at] = p
    for a in (X, place):  # past the drawing's edge the nearest place inside goes on
        from scipy.ndimage import distance_transform_edt
        j = distance_transform_edt(~at, return_distances=False, return_indices=True); a[:] = a[tuple(j)]
    # where the photograph tears or stretches over an ear's edge, and behind the ears, the painted skin stays
    g = np.hypot(*(np.hypot(np.gradient(X[..., e], axis=0), np.gradient(X[..., e], axis=1)) for e in (0, 1))); usual = cv2.GaussianBlur(np.minimum(g, 60).astype("f4"), (0, 0), 14); torn = ((g > 2.0 * usual) | (g > 45) | (g < 1.5) | ~at).astype("u1")
    torn[(np.abs(place[..., 0]) < 5.6) & (place[..., 2] > 2)] = 0; torn = cv2.morphologyEx(torn, cv2.MORPH_OPEN, np.ones((2, 2), "u1")); sound = 1 - np.clip(cv2.GaussianBlur(cv2.dilate(torn, np.ones((9, 9), "u1")).astype("f4"), (0, 0), 9) * 1.6, 0, 1); sound *= step(3.2, 6.4, place[..., 2] + np.maximum(place[..., 1] - 5, 0) * 1.5); sound = cv2.resize(sound.astype("f4"), (SIZE, SIZE))
    X = cv2.bilateralFilter(X[..., 0], 5, 40, 2), cv2.bilateralFilter(X[..., 1], 5, 40, 2); big = [cv2.resize(a, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC) for a in X]; place = cv2.resize(place, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    look = lambda im: cv2.remap(im, big[0], big[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    al = cv2.imread(os.path.join(FACE, "Face_Albedo.jpg")); al = clean(al); al = look(al).astype("f4") / 255
    ro = look(cv2.imread(os.path.join(FACE, "Face_Roughness.jpg"), 0)).astype("f4") / 255; no = cv2.imread(os.path.join(FACE, "Face_Normal.jpg")).astype("f4") / 127.5 - 1; nx, ny = no[..., 2], no[..., 1]
    al, ro = healed(al), healed(ro)
    # which way green points: slopes of a real surface have no curl
    c = slice(3000, 5000); curl = lambda s: np.abs(np.gradient(nx[c, c], axis=0) - s * np.gradient(ny[c, c], axis=1)).mean(); down = 1 if curl(1) < curl(-1) else -1; ny = ny * down; print("green points", "down" if down > 0 else "up", curl(1), curl(-1))
    nx, ny = nx - cv2.GaussianBlur(nx, (0, 0), 40), ny - cv2.GaussianBlur(ny, (0, 0), 40)  # the relief of the skin, not of the head
    a, b = look(nx), look(ny); gx = [cv2.GaussianBlur(np.gradient(q, axis=1).astype("f4"), (0, 0), 6) for q in big]; l = np.hypot(*gx) + 1e-6; co, si = gx[0] / l, gx[1] / l; mirror = np.sign(gx[0] * cv2.GaussianBlur(np.gradient(big[1], axis=0).astype("f4"), (0, 0), 6) - gx[1] * cv2.GaussianBlur(np.gradient(big[0], axis=0).astype("f4"), (0, 0), 6))
    nx, ny = a * co + b * si, (-a * si + b * co) * mirror
    # colour as melanin and blood: the lines of pigment() turned round
    lin = np.where(al <= .04045, al / 12.92, ((al + .055) / 1.055) ** 2.4)[..., ::-1]; y = -np.log(np.clip(lin, .004, 1) / np.array([.875, .785, .700], "f4")); M = np.array([[.56, .82, 1.06], [.045, .42, .34]], "f4"); inv = np.linalg.pinv(M).astype("f4"); s = y @ inv; mel, blood = s[..., 0], s[..., 1]
    x_, y_, z_ = np.abs(place[..., 0]), place[..., 1], place[..., 2]; u_ = np.arange(SIZE)[None] / SIZE; face = (u_ < .8).astype("f4") * (np.arange(SIZE)[:, None] / SIZE < .8)
    marks = cv2.resize(cv2.imread(os.path.join(OUT, "face_marks.png"), -1), (SIZE, SIZE))[..., 2].astype("f4") / 255
    # the shade of the photograph, of one person's shaved temples and of the skin round this mouth are not everybody's: only what is finer than a centimetre stays. The lips' red is no skin's
    plain = face * (marks < .03) * (1 - step(1.9, 1.5, np.hypot(x_ - 3.1, (y_ - 3.6) * 1.3)))
    mel, blood = (q - (cv2.resize(even(q, plain), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC) - np.median(q[plain > .5])) * (.88 - .30 * step(3.2, 1.6, np.hypot(x_ - 3.1, (y_ - 3.6) * 1.2))) * (1 - marks) - .4 * marks * (cv2.resize(even(q, np.ones_like(q), 28), (SIZE, SIZE)) - np.median(q)) for q in (mel, blood))
    calm = face.astype(bool) & (y_ > -2) & (y_ < 2) & (x_ > 3) & (x_ < 5.5) & (z_ > 6); mm, mb = np.median(mel[calm]), np.median(blood[calm]); print("melanin", mm, "blood", mb)
    lip = cv2.GaussianBlur(marks, (0, 0), 4)
    have = face * sound * step(-9.2, -6.8, y_); ear = step(6.7, 7.4, x_) * step(-3, -2, y_) * step(5.8, 5, y_); have = have * (1 - .92 * ear); hidden = 1 - step(1.2, 1.55, np.hypot((u_ / .8 - .5) / .070, ((1 - np.arange(SIZE)[:, None] / SIZE - .2) / .8 - .4345) / .020)); have = (have * (1 - hidden)).astype("f4"); crown = step(8.0, 10.5, y_) + step(-1, -4, z_); have = have * (1 - .5 * np.clip(crown, 0, 1))
    rough_mid = np.median(ro[calm])
    for name in ("young", "old"):
        q = {}
        for k in ("pigment", "relief"):
            f, g = os.path.join(KEEP, f"face_{name}_{k}.png"), os.path.join(OUT, f"face_{name}_{k}.jpg")
            q[k] = cv2.imread(f).astype("f4") / 255
        pig, rel = q["pigment"][..., ::-1], q["relief"][..., ::-1]; old = name == "old"
        e = (mel - mm) / max(mm, .2) * .85; dark = np.maximum(e, 0); m = np.clip(1 + np.where((y_ < -1.0) | (z_ < 8), np.minimum(e, 0) + dark / (1 + dark / .45), e), .3, 2.4); bl = np.clip(.95 + (blood - mb) * .75, .1, 1.55 + 1.2 * lip); r = np.clip(.565 + (ro - rough_mid) * 1.0, .3, .9)
        A = np.stack([m * .5, bl / 3, r], -1); w = (have * (.72 if old else .92))[..., None]; A = pig * (1 - w) + A * w
        fine = have * (.75 if old else 1.0); X1, Y1 = rel[..., 0] * 2 - 1, rel[..., 1] * 2 - 1; keep = 1 - fine * (.25 if old else .85); gain = 1.15 + .35 * lip
        X2 = X1 * keep + nx * fine * gain; Y2 = Y1 * keep - ny * fine * gain  # rows run down, the drawing's v runs up
        local = al.mean(-1); cav = np.clip(1 + (cv2.GaussianBlur(local, (0, 0), 1.2) - cv2.GaussianBlur(local, (0, 0), 10)) * 1.2, .55, 1.06); C = rel[..., 2] * (1 - .6 * fine) + np.clip(cav, 0, 1) * .6 * fine; C = np.minimum(C, np.where(rel[..., 2] < .5, rel[..., 2], 1))
        R = np.stack([np.clip(X2 * .5 + .5, 0, 1), np.clip(Y2 * .5 + .5, 0, 1), np.clip(C, 0, 1)], -1)
        cv2.imwrite(os.path.join(OUT, f"face_{name}_pigment.jpg"), np.round(np.clip(A, 0, 1) * 255).astype("u1")[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
        cv2.imwrite(os.path.join(OUT, f"face_{name}_relief.jpg"), np.round(R * 255).astype("u1")[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
        print(name, "done")
    if "-v" in sys.argv:
        cv2.imwrite(sys.argv[-1], cv2.resize(np.clip(al * have[..., None] + .15, 0, 1) * 255, (1400, 1400), interpolation=cv2.INTER_AREA))


def even(q, w, wide=11, size=512):
    """The broad course of q over the places w speaks for, on a small picture."""
    small = lambda a: cv2.resize(a.astype("f4"), (size, size), interpolation=cv2.INTER_AREA); return cv2.GaussianBlur(small(q * w), (0, 0), wide) / np.maximum(cv2.GaussianBlur(small(w), (0, 0), wide), 1e-3)


def healed(q):
    """Lays clean skin from beside over each scar, at the tone the place has round it."""
    q = q.astype("f4")
    for x, y, a, b, dx, dy in SCARS:
        r = 3 * max(a, b); me, from_ = (slice(y - r, y + r), slice(x - r, x + r)), (slice(y + dy - r, y + dy + r), slice(x + dx - r, x + dx + r)); v, u = np.mgrid[-r:r, -r:r]; far = np.hypot(u / a, v / b); w = np.clip((1.35 - far) / .5, 0, 1); w = w * w * (3 - 2 * w); near = (far > 1.35).astype("f4"); soft = lambda p, m: cv2.GaussianBlur(p * (m[..., None] if p.ndim == 3 else m), (0, 0), 34) / np.maximum(cv2.GaussianBlur(m, (0, 0), 34), 1e-3)[(...,) + (None,) * (p.ndim - 2)]
        here, there = q[me].copy(), q[from_].copy(); q[me] = here + (there - soft(there, np.ones_like(near)) + soft(here, near) - here) * (w[..., None] if q.ndim == 3 else w)
    return q


def clean(al):
    """Takes the brows and the moles out: these belong to one person."""
    small = cv2.resize(al, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA); mask = np.zeros(small.shape[:2], "u1"); g = small.astype("f4").mean(-1)
    brow = np.array([(3060, 2790), (3110, 2640), (3380, 2540), (3640, 2530), (3860, 2640), (3960, 2760), (3940, 2860), (3780, 2850), (3560, 2720), (3320, 2720)]) / 4
    for pts in (brow, np.stack([2048 - brow[:, 0], brow[:, 1]], 1)):
        cv2.fillPoly(mask, [pts.round().astype(int)], 255)
    spot = (cv2.GaussianBlur(g, (0, 0), 9) - cv2.GaussianBlur(g, (0, 0), 1.6)) > 9; spot[int(2850 / 4):int(3300 / 4), int(3050 / 4):int(5150 / 4)] = 0; spot[int(3550 / 4):int(4500 / 4), int(3600 / 4):int(4600 / 4)] = 0; spot[:, :int(1700 / 4)] = 0; spot[:, int(6500 / 4):] = 0
    mask |= cv2.dilate(spot.astype("u1") * 255, np.ones((7, 7))); fill = cv2.inpaint(small, mask, 6, cv2.INPAINT_TELEA); soft = cv2.GaussianBlur(cv2.dilate(mask, np.ones((3, 3))), (0, 0), 2).astype("f4") / 255
    h, w = al.shape[:2]; fill = cv2.resize(fill, (w, h), interpolation=cv2.INTER_CUBIC).astype("f4"); grain = al.astype("f4") - cv2.GaussianBlur(al, (0, 0), 14).astype("f4"); grain = np.roll(grain, 420, axis=0); soft = cv2.resize(soft, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    return np.clip(al * (1 - soft) + (fill + grain) * soft, 0, 255).astype("u1")


if __name__ == "__main__":
    main()
