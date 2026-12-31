"""Lays each made-up person's three pictures on our drawing of the face: what this skin has more or less of melanin and blood than the shared one, and where the brows grow.

Writes people/faces/<id>_skin.jpg: r melanin and g blood as parts of the person's own tone (0.5 = none, 0..1 = -2..2), b how thick the brow is.
Run after fit_people.py, real_faces.py, build_core.py, build_variety.py and scan_skin.py."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import scipy.io
from numba import njit

import bare_brow
import pack
import paths
from real_faces import HOME, meet, model, vertex_normals

SIZE = 1024; SIDES = ("left", "front", "right"); A3 = np.array([.56, .82, 1.06]); B3 = np.array([.045, .42, .34]); RANGE = 2.0; LID = (1.40, 1.52)


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


@njit(cache=True)
def paint(q, tri, val, w, h, Z, out):
    """Triangles with their values; the nearest to the eye stays."""
    for t in range(len(tri)):
        a, b, c = q[tri[t, 0]], q[tri[t, 1]], q[tri[t, 2]]; x0 = max(int(min(a[0], b[0], c[0])), 0); x1 = min(int(max(a[0], b[0], c[0])) + 1, w - 1); y0 = max(int(min(a[1], b[1], c[1])), 0); y1 = min(int(max(a[1], b[1], c[1])) + 1, h - 1); d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                u = ((b[1] - c[1]) * (x + .5 - c[0]) + (c[0] - b[0]) * (y + .5 - c[1])) / d; v = ((c[1] - a[1]) * (x + .5 - c[0]) + (a[0] - c[0]) * (y + .5 - c[1])) / d; r = 1 - u - v
                if u < -1e-5 or v < -1e-5 or r < -1e-5:
                    continue
                z = u * a[2] + v * b[2] + r * c[2]
                if z > Z[y, x]:
                    Z[y, x] = z
                    for e in range(out.shape[2]):
                        out[y, x, e] = u * val[tri[t, 0], e] + v * val[tri[t, 1], e] + r * val[tri[t, 2], e]


def turn(a):
    c, s = np.cos(a), np.sin(a); X = np.array([[1, 0, 0], [0, c[0], -s[0]], [0, s[0], c[0]]]); Y = np.array([[c[1], 0, s[1]], [0, 1, 0], [-s[1], 0, c[1]]]); Z = np.array([[c[2], -s[2], 0], [s[2], c[2], 0], [0, 0, 1]]); return Z @ Y @ X


def blur(x, s):
    return cv2.GaussianBlur(x.astype("f4"), (0, 0), s)


def even(x, w, s):
    """A blur that only listens where w is."""
    w = w.astype("f4"); return blur(x * (w[..., None] if x.ndim == 3 else w), s) / np.maximum(blur(w, s)[..., None] if x.ndim == 3 else blur(w, s), 1e-4)


def ours():
    h, a = pack.read(os.path.join(paths.PEOPLE, "library", "core.people")); q = next(x for x in h["pieces"] if x["name"] == "skin_face"); T = a["index"].reshape(-1)[q["start"]:q["start"] + q["count"]].reshape(-1, 3).astype(int)
    p = a["point"].astype(int) - h["body_points"]; own = a["own"].astype(float)[np.minimum(a["point"], len(a["own"]) - 1)]; return p, a["uv"].astype(float), T, own


def shared(look):
    """Melanin and blood the shared skin has for this look, as the shaders reckon them."""
    k = look["skin"]; old = k["age"]; get = lambda n: cv2.resize(cv2.imread(os.path.join(paths.PEOPLE, "skins", n), -1), (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype("f4") / 255
    P = get("face_young_pigment.jpg")[..., ::-1] * (1 - old) + get("face_old_pigment.jpg")[..., ::-1] * old; lip = get("face_marks.png")[..., 2]; fair = step(1.6, .3, k["melanin"])
    mel = k["melanin"] * P[..., 0] * 2 + (P[..., 0] - .53) * .45 * fair; blood = k["blood"] * (P[..., 1] + (P[..., 1] - .285) * 1.1 * fair) * 3
    return mel * (1 - lip) + (k["melanin"] * (.62 + P[..., 0] * .62) + .17) * lip, blood * (1 - .9 * lip) + (k["blood"] * (.55 + P[..., 1] * 2.7) + .45) * .9 * lip, lip


def one(job):
    name, photo, look = job; fit = np.load(os.path.join(HOME, "fit", "%06d.npz" % photo)); m = model(); f = meet(); p, uv, T, own = ours(); face = scipy.io.loadmat(os.path.join(HOME, "topo.mat"), variable_names=["tri", "exBase"]); FT = face["tri"].astype(int) - 1
    at = np.full(int(p.max()) + 1, -1); at[f["use"]] = np.arange(len(f["use"])); k = np.where((p >= 0) & (p < len(at)), at[np.clip(p, 0, len(at) - 1)], -1); ok = k >= 0; tri = T[ok[T].all(1)]; tw, sw = m["tri"][f["tri"][k]], f["share"][k][..., None]
    q = np.stack([uv[:, 0] * SIZE, (1 - uv[:, 1]) * SIZE, np.zeros(len(uv))], 1); cols, ws = [], []
    base = np.zeros((SIZE, SIZE, 4)); paint(q, tri, np.concatenate([own, f["sure"][k][:, None]], 1), SIZE, SIZE, np.full((SIZE, SIZE), -1.0), base); here = np.zeros((SIZE, SIZE, 1)); paint(q, tri, np.ones((len(q), 1)), SIZE, SIZE, np.full((SIZE, SIZE), -1.0), here); here = here[..., 0] > .5
    for s in SIDES:
        S = fit["shape"] + (face["exBase"] @ fit["ex_" + s]).reshape(-1, 3); P = S @ turn(fit["ang_" + s]).T + fit["tr_" + s]; z = 10 - P[:, 2]; F = float(fit["f"]); px = np.stack([512 + 512 * F * P[:, 0] / z, 512 - 512 * F * P[:, 1] / z, P[:, 2]], 1); n, _ = vertex_normals(P, m["tri"]); eye = np.array([0, 0, 10.]) - P; face_on = (n * eye).sum(1) / np.linalg.norm(eye, axis=1)
        depth = np.full((1024, 1024), -1e9); paint(px, FT, px[:, 2:], 1024, 1024, depth, np.zeros((1024, 1024, 1)))
        V = np.concatenate([(px[tw] * sw).sum(1), (face_on[tw] * sw[..., 0]).sum(1)[:, None]], 1); O = np.zeros((SIZE, SIZE, 4)); paint(q, tri, V, SIZE, SIZE, np.full((SIZE, SIZE), -1.0), O); O = O.astype("f4")
        img = cv2.imread(os.path.join(HOME, "img", "%06d_%s.png" % (photo, s)))[..., ::-1].astype("f4") / 255; img = np.where(img <= .04045, img / 12.92, ((img + .055) / 1.055) ** 2.4).astype("f4"); c = cv2.remap(img, O[..., 0] - .5, O[..., 1] - .5, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE); front = cv2.remap(depth.astype("f4"), O[..., 0] - .5, O[..., 1] - .5, cv2.INTER_NEAREST)
        seen = here & ((O[..., 2] > front - .03) | (front < -1e8)); seen = cv2.erode(seen.astype("u1"), np.ones((5, 5), "u1")); w = np.clip(O[..., 3] - .18, 0, 1) ** 2 * (3 if s == "front" else 1) * blur(seen, 3) ** 2; cols.append(np.clip(c, .0015, 1)); ws.append(w)
    # the side pictures take the front one's colour where both see
    for i in (0, 2):
        both = (np.minimum(ws[i], ws[1]) > .05) & here; cols[i] = cols[i] * np.exp(np.median(np.log(cols[1][both]) - np.log(cols[i][both]), axis=0))
    ws = [w ** 1.5 for w in ws]; total = sum(ws) + 1e-6; c = np.exp(sum(np.log(a) * w[..., None] for a, w in zip(cols, ws)) / total[..., None]); x, y, z = (base[..., e] for e in range(3))
    mel_s, blood_s, lip = shared(look); T0, B0 = look["skin"]["melanin"], look["skin"]["blood"]
    # where the picture speaks: not at the hair, the ears, the eyes' own opening nor inside the nose and mouth
    say = here * step(.05, .35, total) * step(11.4, 9.9, y + .12 * np.maximum(np.abs(x) - 2, 0) ** 1.5) * step(7.3, 6.4, np.abs(x)) * step(1.5, 4.0, z) * step(-9.6, -7.6, y) * step(.2, .7, base[..., 3]); _, parts, sizes, _ = cv2.connectedComponentsWithStats((say > .2).astype("u1")); say = say * step(.1, .95, blur(cv2.erode((parts == 1 + sizes[1:, 4].argmax()).astype("u1"), np.ones((25, 25), "u1")), 11))  # and it ends softly: an edge drew lines on the chin
    marks = m["key"]; from_mark = {}
    lm = f["H"][marks]; hole = np.zeros((SIZE, SIZE), "u1"); front_uv = np.flatnonzero(ok & (own[:, 2] > 6)); tree = __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(own[front_uv]); lay = lambda ids: (uv[front_uv[tree.query(f["laid_back"][ids])[1]]] * [1, -1] + [0, 1]) * SIZE
    for a, b in ((36, 42), (42, 48)):
        cv2.fillPoly(hole, [np.round(lay(np.arange(a, b))).astype("i4")], 1)
    say = say * (1 - np.clip(blur(cv2.dilate(hole, np.ones((9, 9), "u1")), 2.0) * 1.3, 0, 1))
    # in logarithms: melanin, blood, and what is only light
    calm = (say > .9) & (lip < .05) & (y > -6) & (z > 5.5); r = -np.log(np.clip(c, .002, 1)); r0 = np.median(r[calm], axis=0); r = r - r0
    M = np.stack([A3, B3, np.ones(3)], 1); inv = np.linalg.solve(M.T @ M + np.diag([.004, .004, .10]), M.T); d = r @ inv.T; dm, db, dl = d[..., 0], d[..., 1], d[..., 2]
    # light that lies broad over the face is the photographer's, not the skin's
    dark = dm * A3.mean() + db * B3.mean() + dl; broad = even(dark, say * (lip < .3), 60); broad = .5 * (broad + even(dark, say * (lip < .3), 110)); dm = dm - broad * .85 / A3.mean() + np.clip(dl, -.12, .8) * .45 / A3.mean()
    # the brows: what is darker there than the skin around them
    brow = np.zeros((SIZE, SIZE), "u1")
    for a, b in ((17, 22), (22, 27)):
        cv2.polylines(brow, [np.round(lay(np.arange(a, b))).astype("i4")], False, 1, 44)
    ring = np.clip(blur(cv2.dilate(brow, np.ones((9, 9), "u1")), 7) * 1.25, 0, 1); outside = say * (1 - np.clip(blur(cv2.dilate(brow, np.ones((25, 25), "u1")), 4) * 1.5, 0, 1)); skin_m, skin_b, skin_d = even(dm, outside, 22), even(db, outside, 22), even(dark, outside, 22)
    over = blur(dark - skin_d, 1.4); strong = np.percentile(over[(brow > 0) & (say > .5)], 90); hair = step(.22, .80, over / max(strong, .07)) * ring * say; excess = dm - skin_m
    keep = .95; dm = dm * (1 - ring) + (skin_m + np.clip(blur(excess, 1.2), -.2, 2) * keep) * ring; db = db * (1 - ring) + (skin_b + (db - skin_b) * .4) * ring
    # the fine grain of a real skin: pores, small marks, down
    fine = dark - even(dark, say, 5); dm = dm + np.clip(fine, -.10, .16) / A3.mean() * 1.15 * say * (1 - ring)
    dm, db = np.clip(dm, -1.2, 2.2), np.clip(db, -1.6, 2.4)
    # as parts of the person's own tone, on top of what the shared skin already says broadly
    mean = lambda a: float(np.median(a[calm])); dm = np.where(dm < mean(dm), mean(dm) + (dm - mean(dm)) * .55, dm)  # what is lighter than the rest is mostly the lamp
    D = (mean(mel_s) + dm - blur(mel_s, 9)) / T0; E = (mean(blood_s) + db * (1 + .45 * max(T0 - .4, 0)) - blur(blood_s, 9)) / B0
    orbit = 1 - .80 * np.exp(-((np.abs(x) - 3.0) / 2.6) ** 2 - ((y - 3.4) / 2.0) ** 2); D, E = D * orbit, E * orbit  # the sockets' shade in the picture is light, not skin: kept, everybody looks tired and ill
    # Round the mouth, along the jaw and at the temples a picture shows shaved hair and shade: there the skin has the tone of the cheeks, and only a part of the picture's grain. The beard's shadow is drawn by the shaders.
    say_ = blur(say, 2); M, L = mel_s / T0 + D * say_, blood_s / B0 + E * say_; X = np.abs(x); open_ = here * (lip < .05) * (1 - np.clip(blur(cv2.dilate(hole, np.ones((9, 9), "u1")), 4) * 1.5, 0, 1)); cheek = open_ * (np.hypot((X - 4.2) / 1.6, (y - .3) / 1.8) < 1) * (z > 5) > .5; cm, cb = np.median(M[cheek]), np.median(L[cheek])
    low = step(-.5, -1.5, y) * step(-9.4, -8.0, y) * step(1.0, 3.0, z) * step(.55, 1.35, np.hypot((X - .75) / 1.1, (y + .5) / .8)); temple = step(4.6, 6.2, X + np.maximum(y - 5, 0) * .5) * step(3.6, 5.2, y) * step(10.6, 8.6, y) * step(-1, 1.5, z); field = blur(np.maximum(low, temple) * (1 - np.clip(lip * 1.4, 0, 1)), 3); man = look.get("beard", {}).get("shadow", 0) > 0
    # melanin counts by the person's own tone: what is a soft shade on fair skin reads as dirt on dark skin, so there the broad course is all but flat and lies at the tone of the neck
    deep = float(step(.8, 1.8, np.array(T0))); cm = cm + (1.0 - cm) * .7 * deep; every = (1 - field) * say_ * open_ * (orbit + (1 - orbit) * .5 * deep); broad_ = lambda q: even(q, open_, 14); lm, lb = broad_(M), broad_(L); grain = np.maximum(field * (.55 if man else .25), (.3 + .25 * deep) * say_ * open_ * orbit)
    D = D * say_ - (field * (.85 + .12 * deep) + every * (.65 + .32 * deep)) * (lm - cm) - grain * (M - lm); E = E * say_ - field * (lb - cb * .93) * .75 - every * .5 * deep * (lb - cb * .93) - np.minimum(grain, field) * .6 * (L - lb); say_ = np.maximum(say_, field)
    # the edges of the lids: dark where the lashes root, above more than below, red in the corner of the nose
    e = np.stack([np.abs(x) - 3.095, y - 3.62, z - 8.1], -1); far = np.linalg.norm(e, axis=2); edge = here * step(LID[1], LID[0], far) * (z > 8.3); up = step(-.10, .25, e[..., 1]); line = edge * (.55 + .55 * up)
    D, E = D * (1 - edge) + line * 1.15 / max(T0, .75), E * (1 - edge) + edge * .5
    # blood near the surface, as fair skin shows it: tip and wings of the nose, cheeks, lids, chin, knuckle of the chin; and never even
    X = np.abs(x); at = lambda cx, cy, cz, rx, ry, rz: np.exp(-(((X - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2)); fair = float(step(1.9, .55, np.array(T0))); rng = np.random.default_rng(photo)
    cloud = sum(a * (lambda n: (n - n.mean()) / n.std())(blur(rng.standard_normal((SIZE, SIZE)), s)) for a, s in ((.55, 26), (.35, 11), (.22, 5)))
    flush = .62 * at(0, .45, 12.9, 1.25, 1.0, 1.7) + .58 * at(1.75, -.35, 10.9, .75, .85, 1.3) + .52 * at(4.6, .9, 8.4, 2.1, 1.7, 2.6) + .40 * at(3.1, 4.75, 9.4, 1.9, .55, 1.4) + .30 * at(3.2, 2.35, 9.3, 1.6, .50, 1.4) + .26 * at(0, -7.0, 10.6, 1.7, 1.1, 1.8)
    E = E + here * (.30 + .70 * fair) * (1 - edge) * (1 - .8 * lip) * (flush * (1 + .22 * cloud) + .11 * cloud); D = D + here * fair * (1 - edge) * .035 * cloud; E = E - lip * (.55 if look["skin"]["age"] == 0 else 0)  # a child's lips are pale beside a woman's
    # an ear has one colour from rim to bowl, a little redder than the cheek; the shared skin has a red rim, a pale bowl and a red stain on the skull above
    v_, u_ = 1 - (np.arange(SIZE)[:, None] + .5) / SIZE, (np.arange(SIZE)[None] + .5) / SIZE; ear = step(.095, .075, .4 - np.abs(u_ - .4)) * step(.545, .565, v_) * step(.775, .755, v_) * here; near = here * step(5.6, 6.8, X) * step(-4.6, -3.4, y) * step(8.6, 7.0, y) * step(4.5, 2.5, z); L = blood_s / B0 + E; lb = even(L, here * (lip < .05), 5); E = E - (lb - cb * (1.0 + .16 * fair)) * .9 * blur(ear, 1.5) - np.maximum(lb - cb, 0) * .9 * near * (1 - blur(ear, 1.5))
    out = np.dstack([.5 + D / (2 * RANGE), .5 + E / (2 * RANGE), hair]); cv2.imwrite(os.path.join(paths.PEOPLE, "faces", name + "_skin.jpg"), bare_brow.clean(np.round(np.clip(out, 0, 1) * 255).astype("u1"))[0][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]); del from_mark, lm
    return "%s photo %d tone %.2f brow %.2f says %.2f" % (name, photo, T0, strong, say.mean())


if __name__ == "__main__":
    book = json.load(open(os.path.join(paths.HERE, "people.json")))["faces"]; cast = json.load(open(os.path.join(paths.PEOPLE, "library", "cast.json")))["cast"]; tone = {c["appearance"]["face"]["base"]: c["appearance"] for c in cast}; want = sys.argv[1:]
    jobs = [(f["id"], f["photo"], tone.get(f["id"]) or dict(skin=dict(melanin=f["melanin"], blood=.85, age=f.get("age", .1)))) for f in book if not want or f["id"] in want]; meet()
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(one, jobs):
            print(line)
