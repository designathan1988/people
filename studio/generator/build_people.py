"""Writes the ready bodies: close, near, medium and far .glb, the crowd's picture, and people.json.
Usage: python3 build_people.py [body ...]   (then people.json for all)"""
import hashlib
import io
import json
import os
import struct
import sys

import cv2
import numpy as np

import build_hair_far
import compose
import paths
import raster
from compose import linear, read, unit

LEVELS = ["close", "near", "medium", "far"]
ATLAS = {"skin_face": (0, 0, 448, 448), "skin_body": (448, 0, 320, 448), "hair_cards": (768, 0, 256, 448), "top": (0, 448, 512, 512), "full": (0, 448, 512, 512), "bottom": (512, 448, 384, 384), "shoes": (512, 832, 384, 192), "eye": (896, 448, 128, 128), "accessory": (896, 576, 128, 128)}
MATERIAL = {"top": "cloth_top", "bottom": "cloth_bottom", "full": "cloth_full", "shoes": "shoes", "accessory": "accessory"}
FACE = ["blink", "joy", "sadness", "anger", "surprise", "brow_raise", "open", "round", "puckered", "spread", "shut", "look_left", "look_right"]
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
mix = lambda a, b, t: a + (b - a) * (t[..., None] if np.ndim(t) and np.ndim(a) and np.ndim(a) > np.ndim(t) else t)
srgb = lambda c: np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)


def picture(name, size):
    """RGBA 0..1, resized; row 0 is the top (v = 1)."""
    a = cv2.imread(os.path.join(paths.PEOPLE, name), cv2.IMREAD_UNCHANGED); a = a[..., [2, 1, 0, 3]] if a.shape[2] == 4 else a[..., ::-1]
    return cv2.resize(a, (size, size) if np.isscalar(size) else size, interpolation=cv2.INTER_AREA).astype("f4") / 255


def brow(a):
    """The hairs of the brows, linear: the same numbers as in renderer.js and person_appearance.gd."""
    own = linear(a["brows"].get("color") or a["hair"]["color"]); own = own * (.60 if own[0] > .01 else .75); return mix(own, np.array([.370, .305, .275]), min(1, a["hair"]["grey"] * .8))


# ---- skin: the lines of PIGMENT in scene.glsl.js
def skin(a, face, size):
    n = "skins/" + ("face" if face else "body"); k, m = a["skin"], a["makeup"]; old = k["age"]
    A = picture(n + "_young_pigment.jpg", size) * (1 - old) + picture(n + "_old_pigment.jpg", size) * old; R = picture(n + "_young_relief.jpg", size) * (1 - old) + picture(n + "_old_relief.jpg", size) * old; B = picture(n + "_marks.png", size)
    H, W = A.shape[:2]; u, v = np.meshgrid((np.arange(W) + .5) / W, 1 - (np.arange(H) + .5) / H)
    mel, blood, lip = k["melanin"] * A[..., 0] * 2, k["blood"] * A[..., 1] * 3, B[..., 0] if face else B[..., 0] * 0
    fair = step(1.6, .3, k["melanin"]); mel = mel + (A[..., 0] - .53) * .45 * fair; blood = blood + k["blood"] * (A[..., 1] - .285) * 3.3 * fair
    if k["freckles"] > .001:
        mel = mel + step(1 - k["freckles"], 1.25 - k["freckles"], B[..., 1] * 1.15) * (.38 + .25 * k["melanin"])
    blood = mix(blood, k["blood"] * (.55 + A[..., 1] * 2.7) + .45, lip * .9); mel = mix(mel, k["melanin"] * (.62 + A[..., 0] * .62) + .17, lip)
    if face:
        own = picture("faces/%s_skin.jpg" % a["face"]["base"], size); mel = mel + k["melanin"] * (own[..., 0] - .50196) * 4; blood = blood + k["blood"] * (own[..., 1] - .50196) * 4
    if not face:
        mel = mix(mel, .10 + k["melanin"] * .22, B[..., 0])
    b = np.maximum(blood, 0) / (1 + .45 * np.maximum(mel - .4, 0)); c = np.array([.875, .774, .672]) * np.exp(-np.maximum(mel, 0)[..., None] * [.56, .82, 1.06] - b[..., None] * [.045, .42, .34])
    if face:
        s0, s1 = np.abs(u / .8 - .5), (v - .2) / .8; blob = lambda x, y, w, h: np.exp(-(((s0 - x) / w) ** 2 + ((s1 - y) / h) ** 2))
        c = mix(c, c * [1.02, .66, .66], blob(.215, .585, .085, .055) * m["blush"]); c = mix(c, linear(m["eye_color"]), step(0, .35, blob(.148, .742, .062, .024)) * m["eyes"] * .65)
        c = mix(c, linear(m["lip_color"]) * (.55 + .5 * R[..., 2:3]), lip * m["lips"] * .88); hair = linear(a["hair"]["color"])
        c = mix(c, mix(c * [.80, .82, .86], hair * .8, .35 + .5 * step(.5, .9, B[..., 2])), np.clip(B[..., 2] * a["beard"]["shadow"], 0, 1) * .75)
        if size < 512 and a["beard"]["style"] != "none":  # far away the beard is part of the picture
            where = cv2.resize(read("library/hair_far")[1]["beard_" + a["beard"]["style"]].astype("f4") / 255, (W, H)); g_ = min(1, a["hair"]["grey"] * 1.3); own = linear(a["beard"].get("color") or a["hair"]["color"]) * .9 * (1 - g_) + np.array([.33, .322, .308]) * g_
            c = mix(c, own, where)
        cap = 0 if a["hair"]["style"] == "none" else 1; grey = a["hair"]["grey"]; hc = hair * (1 - grey) + np.array([.33, .322, .308]) * grey
        c = mix(c, mix(c * .45, hc * .75 + c * .06, .80 if size >= 512 else .9), np.clip(B[..., 3] * 2.7, 0, 1) * cap if size < 512 else step(.06, .60, B[..., 3]) * cap)
        if size < 512:  # far away the brows are part of the picture
            c = mix(c, brow(a), cv2.resize(read("library/hair_far")[1]["brow_" + a["face"]["base"]].astype("f4") / 255, (W, H)) * (.45 + .45 * a["brows"]["density"])); c = mix(c, np.array([.018, .011, .009]), cv2.resize(read("library/hair_far")[1]["lids"].astype("f4") / 255, (W, H)) * (.62 + .30 * m["mascara"]))
    dent = step(-.05, .5, R[..., 2]); c = np.clip(c, .002, 1) * (dent if size >= 512 else np.maximum(dent, .74))[..., None]  # from afar a nostril is no black stroke
    r = np.clip(A[..., 2] - k["oil"] * .13 + .05 * (1 - k["oil"]), .2, .9); r = mix(r, r * (1 - .55 * m["gloss"]), lip) if face else mix(r, .24, B[..., 0]); r = mix(r, .80, B[..., 3] * (a["hair"]["style"] != "none")) if face else r
    n = R[..., :2] * 2 - 1; n = n * k["pores"]; nm = np.dstack([n, np.sqrt(np.maximum(1 - (n ** 2).sum(-1), .05))])
    return c, unit(nm) * .5 + .5, np.dstack([R[..., 2], r, r * 0])


def fract(x):
    return x - np.floor(x)


def edge(d, e): return np.clip(.5 - d / e, 0, 1)


def flower(x, y, r, e):
    l = np.hypot(x, y); k = np.abs(np.cos(np.arctan2(y, x) * 2.5)); f = edge(l - r * (.5 + .5 * k ** .55), e)
    return mix(f, .12 + .88 * edge(l - r * .10, e), edge(l - r * .24, e))


def leaf(x, y, r, e):
    t = x / r; y = np.abs(y); w = r * .34 * np.maximum(1 - t * t, 0) ** .75 * (1 - .25 * t)
    return edge(y - w + np.maximum(np.abs(t) - .97, 0) * r, e) * (1 - .7 * edge(y - r * .018, e))


def print_(mx, my, k, e):
    """The printed patterns of PRINT, over metres; e: metres in one point of the picture."""
    if k == "stripes":
        return step(-.12, .12, np.sin(my * 6.2832 / .030))
    if k == "pinstripe":
        return step(.93, .99, np.cos(mx * 6.2832 / .016)) * .55
    if k == "plaid":
        s = [step(-.1, .1, np.sin(q * 6.2832 / .055)) for q in (mx, my)]; t = [step(.96, .99, np.cos(q * 6.2832 / .055 + .9)) for q in (mx, my)]
        return np.clip(sum(s) * .36 + sum(t) * .3, 0, 1)
    if k == "dots":
        gx, gy = mx / .022, my / .022; gx = gx + .5 * (np.floor(gy) % 2); return step(.0042, .0036, np.hypot((fract(gx) - .5) * .022, (fract(gy) - .5) * .022))
    cell = lambda x, y: fract(np.sin(x * 127.1 + y * 311.7) * 43758.5453); z = .040 if k == "flowers" else .039; gy = my / z; gx = mx / z + .5 * (np.floor(gy) % 2); ix, iy = np.floor(gx), np.floor(gy); a, b = cell(ix, iy), cell(ix + 31, iy + 31)
    turn = lambda x, y, t: (np.cos(t) * x - np.sin(t) * y, np.sin(t) * x + np.cos(t) * y)
    x, y = turn((gx - ix - .5) * z - (b - .5) * z * .1, (gy - iy - .5) * z - (cell(ix + 57, iy + 57) - .5) * z * .1, a * 6.2832); o = flower(x, y, z * (.27 + .09 * b), e) if k == "flowers" else leaf(x, y, z * (.40 + .05 * b), e)
    hx, hy = mx / z + .5 * (np.floor(my / z + .5) % 2) + .25, my / z + .5; x, y = turn((fract(hx) - .5) * z, (fract(hy) - .5) * z, cell(np.floor(hx) + 11, np.floor(hy) + 11) * 6.2832)
    return np.maximum(o, flower(x, y, z * .11, e) * .85 if k == "flowers" else leaf(x, y, z * .15, e) * .8)


def cloth(w, size):
    g, l = w["g"], w["look"]; I = picture("outfits/%s_info.png" % w["name"], size); N = picture("outfits/%s_fold.png" % w["name"], size); H, W = I.shape[:2]
    pick = lambda k: linear(g.get(k) or (g["colour"] if k != "colour" and g.get("colour") and (not l.get(k) or l.get(k) == l["colour"]) else l.get(k)) or l["colour"])
    t1, t2, t3 = pick("colour"), pick("tint2"), pick("tint3"); u, v = np.meshgrid((np.arange(W) + .5) / W, 1 - (np.arange(H) + .5) / H); z = I[..., 2] * 2; pattern = g.get("pattern", l.get("pattern", "none")); shoe = bool(l.get("shoe"))
    c = np.tile(t1, (H, W, 1)); mid = step(.25, .75, z) * (1 - step(1.25, 1.75, z))
    if pattern != "none":
        q = max(.2, g.get("print_size") or 1); c = mix(c, linear(g["print_colour"]) if g.get("print_colour") else t2, print_(u * w["metres"] / q, v * w["metres"] / q, pattern, w["metres"] / q / W) * (1 - step(.2, .6, z)))
    c = mix(mix(c, t2, mid), t3, step(1.25, 1.75, z)); worn = g.get("worn", l.get("worn", 0)) or 0; d = I[..., 1] * .025
    if worn:
        A = I[..., 3] if I.shape[2] > 3 else I[..., 0] * 0; fade = np.where(A < .26, A * 5, 0) * (not shoe); k = worn * (step(-.02, .24, I[..., 0] - .8) * .24 + .35 * step(.0045, .001, np.abs(d - .0035)) + .03 + .86 * fade); c = mix(c, c * 1.6 + [.075, .080, .085], np.clip(k, 0, .94))
    pale = step(.22, .60, c @ np.array([.2126, .7152, .0722])); c = c * mix(mix(.76, 1, pale), mix(1.06, 1, pale), step(.45, .95, I[..., 0]))[..., None]; metal = I[..., 3] if I.shape[2] > 3 else I[..., 0] * 0; c = mix(c, mix(np.array([.62, .60, .56]), t2, .35), step(.25, .6, metal))
    r = np.clip(mix(np.full((H, W), g.get("rough") or l.get("rough", .8)), .62, mid * shoe), .12, 1); r = mix(r, .34, step(.25, .6, metal)); return np.clip(c, 0, 1), N[..., :3], np.dstack([.55 + .45 * step(.35, .85, I[..., 0]), r, step(.25, .6, metal)]), t1


def eye(a, size, far=False):
    """Iris and white, as EYE_F draws them without its light."""
    e = a["eyes"]; I = picture("skins/eye_map.png", 512); u, v = np.meshgrid((np.arange(size) + .5) / size, 1 - (np.arange(size) + .5) / size); ex, ey = (u - .5) * 3.2, (v - .5) * 3.2; r = np.hypot(ex, ey); x = r / .6; y = np.clip((x - e["pupil"]) / (1 - e["pupil"]), 0, 1)
    ry = np.where(x < 1, .33 + .67 * y, x) * .6 / 3.2 / np.maximum(r, 1e-4); at = lambda U, V: I[np.clip(((1 - V) * 512).astype(int), 0, 511), np.clip((U * 512).astype(int), 0, 511)]; m = at(ex * ry + .5, ey * ry + .5); d, l = linear(e["dark"]), linear(e["light"])
    ir = mix(np.tile(d, (size, size, 1)), l, m[..., 0]); ir = mix(ir, l * [1.15, .95, .75], step(.5, 1, m[..., 1]) * .5) * (.55 + .45 * step(0, .5, m[..., 1]))[..., None] * (1 - .82 * step(.74, 1, x))[..., None] * (step(e["pupil"] - .025, e["pupil"] + .05, x) * .985 + .015)[..., None]; plain = (ir @ [.3, .6, .1])[..., None]; ir = (plain + (ir - plain) * .84) * (1.5 if far else .66)  # from afar what the cornea gathers in is painted
    w = np.array([.80, .755, .72]) * mix(np.ones((size, size, 3)), np.array([.93, .80, .72]), step(.70, 1.35, r)); w = mix(w, np.array([.55, .13, .10]), I[..., 2] if size == 512 else at(u, v)[..., 2] * e["veins"] * .62) * (1 - .38 * step(.62, 1.45, np.abs(ex)))[..., None] * .92; return np.clip(mix(ir, w, step(.97, 1.15, x)), 0, 1) * (step(.95, .18, ey) * (.4 if far else .72) + (.6 if far else .28))[..., None]


def tear(n=64):
    """The eye's edge (people_tear.gdshader): left the thread of water, right the shade the lids lay on the ball, most of it from the upper one."""
    x, v = np.meshgrid((np.arange(n) + .5) / n, 1 - (np.arange(n) + .5) / n); q = np.abs(x - .5) * 2; k = np.clip(.80 * step(.34, 1, v) ** 1.25 + .34 * step(.45, 1, q) + .16 * step(.22, 0, v), 0, .86)
    out = np.zeros((n, 2 * n, 4)); out[:, :n] = [.86, .80, .80, .14]; out[:, n:, :3] = [.035, .010, .008]; out[:, n:, 3] = k; return cv2.imencode(".png", np.round(out * 255).astype("u1")[..., [2, 1, 0, 3]])[1].tobytes()


def hair_picture(a, w, h):
    """The hair laid out round the head, from its own strands (build_hair_far.py): colour and cover."""
    k = a["hair"]; fh, F = read("library/hair_far"); f = hair_file(k); p = cv2.resize(F[f].astype("f4") / 255, (w, h), interpolation=cv2.INTER_AREA); root = linear(k["color"]) * .8 + .001; tip = linear(k["tip_color"]) if k["tip_color"] else linear(k["color"]) * 1.35 + .003
    down = (np.arange(h) + .5) / h * fh["cuts"][f]["deep"]; g = step(12, max(16, .85 * fh["cuts"][f]["deep"]), down)[:, None, None]; c = root * (1 - g) + tip * g; grey = k["grey"] * (.40 + .60 * step(.2, .8, k["grey"])); c = c * (1 - grey) + np.array([.33, .322, .308]) * .92 * grey
    return np.clip(c * p[..., :1] * 2, 0, 1), p[..., 1]


def warp(b, d, q, tie="tie", share="tie_share"):
    """How this person's head and shoulders differ from the neutral ones, as one smooth bend of space (hair.js, warp)."""
    def terms(p):
        x, y, z = p[:, 0] * .1, p[:, 1] * .1 - .5, p[:, 2] * .1; return np.stack([x * 0 + 1, x, y, z, x * x, y * y, z * z, x * y, y * z, z * x], 1)
    anchor = d["anchor"]; own = b.c["own"].astype(float)[anchor]; f = terms(own); w = np.where(own[:, 1] > -4, 1, .35)[:, None]
    k = np.linalg.solve((f * w).T @ f + np.eye(10) * 1e-3, (f * w).T @ (b.base[anchor] - own * b.scale)); left = b.base[anchor] - own * b.scale - f @ k
    return q * b.scale + terms(q) @ k + (left[d[tie].astype(int)] * (d[share] / 255)[..., None]).sum(1)


def turned(k):
    """Whether this cut is worn as in a mirror: some were measured parted on the other side."""
    c = json.load(open(os.path.join(paths.PEOPLE, "hair", "hair.json"))).get(k["style"], {}); return k["part"] in ("left", "right") and (k["part"] == "right") != c.get("turned", False)


def hair_file(k):
    """The file that holds this cut parted this way, or with a fringe."""
    c = json.load(open(os.path.join(paths.PEOPLE, "hair", "hair.json"))).get(k["style"], {}); return c["fringe"] if k["fringe"] >= .5 and "fringe" in c else c["side"] if k["part"] in ("left", "right") and "side" in c else c["middle"] if k["part"] == "middle" and "middle" in c else k["style"]


# ---- hair: guides as hair.js rests them, then flat locks along some of them
def guides(b):
    k = b.a["hair"]; h, d = read("hair/" + hair_file(k)); rh, r = read("hair/roots"); names = h["sets"]; g = d["guides"].astype(float) * h["step"]; q = g[names.index(k["part"]) if k["part"] in names else 0].copy()
    if "full" in names:
        q += (g[names.index("full")] - g[0]) * np.clip((k["volume"] - 1) / .8, -1, 1.6)
    tied = d if "guide_point" in d else r; root = (b.base[tied["guide_point"]] * tied["guide_share"][..., None]).sum(1); R = warp(b, d, q.reshape(-1, 3)).reshape(640, 20, 3); R += (root - R[:, 0])[:, None] * np.exp(-np.arange(20) * .5)[:, None]
    seg = np.linalg.norm(np.diff(q, axis=1), axis=2) * b.scale * max(1, k["length"]); out = R.copy()
    for j in range(1, 20):
        out[:, j] = out[:, j - 1] + unit(R[:, j] - R[:, j - 1]) * seg[:, j - 1, None]
    n = b.n[tied["guide_point"][:, 0]]
    if "shape" in d and turned(k):  # a measured cut turns its other side
        out, n = out * [-1, 1, 1], n * [-1, 1, 1]
    return out, n, seg.sum(1), min(1, k["length"])


def cards(b, level):
    """The hair as one skin (hair_hull.py), bent onto this head; its picture lies round the head and is closed behind."""
    k = b.a["hair"]
    if k["style"] == "none":
        return None
    f = hair_file(k); d = read("hair/" + f)[1]; P = d["hull_%d" % level].astype(float); t = d["hull_index_%d" % level].astype(int); along = d["hull_uv_%d" % level][:, 1].astype(float); u, down, _ = build_hair_far.chart(P); v = down / read("library/hair_far")[0]["cuts"][f]["deep"]
    if k["length"] < .97:  # a shorter cut has a shorter fringe (people_composer.gd, _trimmed); what is cut off is not there
        up = np.maximum(11 - P[:, 1], 0) * step(4, 7, P[:, 2]) * step(2, 4, P[:, 1]) * (1 - k["length"]); P = P + up[:, None] * [0, 1, -.22]; t = t[along[t].min(1) < k["length"] * .97]
    P = warp(b, d, P, "hull_tie_%d" % level, "hull_share_%d" % level); N = compose.gather(P, t, len(P))
    over = np.flatnonzero(np.ptp(u[t], axis=1) > .5); more = {}; t = t.copy()  # faces across the back of the head get points of their own
    for i in over:
        for e in range(3):
            if u[t[i, e]] < .5:
                t[i, e] = more.setdefault(t[i, e], len(P) + len(more))
    q = np.concatenate([np.arange(len(P)), np.fromiter(more, int, len(more))]); u = np.concatenate([u, u[q[len(P):]] + 1]); P, N, v = P[q], N[q], v[q]; uv = np.stack([np.clip(u, 0, 1), 1 - np.clip(v, 0, 1)], 1)
    if turned(k):
        P, N, t = P * [-1, 1, 1], N * [-1, 1, 1], t[:, [0, 2, 1]]
    P = P + N * (.016 * step(b.joints[26, 1] + .01, b.joints[26, 1] - .07, P[:, 1]))[:, None]  # it lies on the clothes, not in them
    low = step(b.joints[26, 1] + .02, b.joints[26, 1] - .10, P[:, 1]) * .65; bones = np.zeros((len(P), 4), "u1"); bones[:, 0] = 11; bones[:, 1] = 42; W = np.stack([1 - low, low, low * 0, low * 0], 1); bones[W == 0] = 0
    return dict(P=P, N=N, uv=uv, bones=bones, shares=W, tri=t)


# ---- the pieces of a level
def pieces(b, level):
    c = b.c; at = c["point"].astype(int); lv = read("library/levels")[1]; worn, hidden = b.worn; out = []; src = np.where(at < b.count, at, c["hair_point"][np.maximum(at - b.count, 0), 0])
    P, N = b.p[at], b.n[at]; uv = c["uv"].astype(float); B, W = c["bones"][src], c["shares"][src] / 65535; tangent = None
    for q in b.ch["pieces"]:
        t = lv["%s_%d" % (q["name"], level)].astype(int)
        if q["name"] == "brow" and len(t):  # only the hairs this face's brows have
            fh, F = read("faces/faces"); m = F["brows"][fh["face_names"].index(b.a["face"]["base"])]; h = at[t[:, 0]] - b.count; t = t[(m[h] > 10) & (c["hair_seed"][h] * 255 <= b.a["brows"]["density"] * np.maximum(m[h], 1))]
        if q["name"] == "skin_body":
            t = compose.shown_body(hidden, t, level)
            if level >= 1:
                PB = P - N * (compose.covered(hidden) * compose.UNDER[level])[:, None]
        if len(t):
            if q["name"] == "skin_face" and level >= 2:  # few faces under a hard light draw hard lines: seen from afar a face is rounder
                k_ = .5 * step(-.115, -.045, P[:, 1] - b.joints[11, 1])[:, None]; N_ = unit(N * (1 - k_) + unit(P - (b.joints[11] + np.array([0, .005, -.055]))) * k_)  # not down to the neck, where it would show the seam
            else:
                N_ = N
            o = dict(material=q["name"], P=PB if q["name"] == "skin_body" and level >= 1 else P, N=N_, uv=uv, bones=B, shares=W, tri=t, at=at)
            if q["name"] != "skin_body":  # where on the neutral head a point lies: the shaders ask for it
                w = c["own"][np.where(at < b.count, at, 0)]; o["own"] = np.stack([w[:, 2 if q["name"] in ("mouth", "teeth") else 0], w[:, 1]], 1) / 20 + .5
            if q["name"] in ("lash", "brow"):  # a hair is a line with a width: the picture-side of it lies on the skin
                h = np.maximum(at - b.count, 0); up = uv[:, 1] < .99; j = np.where(up, h + 1, h - 1).clip(0, len(c["hair_width"]) - 1); tangent = unit((b.p[b.count + j] - P) * np.where(up, 1, -1)[:, None]); s = unit(np.cross(tangent, [0, 1.0, 0]) if q["name"] == "lash" else np.cross(N, tangent)); w = c["hair_width"][h] * .01 * (1.0 if level == 0 else 2.6)
                o.update(P=P + s * ((uv[:, 0] - .5) * w)[:, None], T=np.concatenate([tangent, np.ones((len(at), 1))], 1))
            out.append(o)
    for w in worn:
        t = w["levels"][level]
        if len(t):
            q = w["P"] if level < 2 else w["far"]; n = w["N"] if level < 2 else compose.gather(q, t, len(q), w["same"])  # coarse cloth has lost its linings: light follows what is left
            out.append(dict(material=MATERIAL[w["slot"]], slot=w["slot"], P=q, N=n, uv=w["uv"], bones=w["bones"], shares=w["shares"], tri=t, worn=w))
    if level >= 2:
        k = cards(b, level)
        if k:
            out.append(dict(k, material="hair_cards"))
    for o in out:  # only the points its faces use
        use, inv = np.unique(o["tri"].reshape(-1), return_inverse=True); o["tri"] = inv.reshape(-1, 3)
        for k in ("P", "N", "uv", "bones", "shares", "T", "at", "own"):
            if k in o:
                o[k] = o[k][use]
        o["shares"] = np.where(o["shares"].sum(1, keepdims=True) > 0, o["shares"], [1, 0, 0, 0]); o["shares"] = o["shares"] / o["shares"].sum(1, keepdims=True); o["bones"] = np.where(o["shares"] > 0, o["bones"], 0)
    return out


def atlas(b):
    """One picture for a whole person at a distance."""
    img = np.zeros((1024, 1024, 4)); a = b.a
    def lay(key, c, alpha=None):
        x, y, w, h = ATLAS[key]; img[y:y + h, x:x + w, :3] = srgb(np.clip(c, 0, 1)); img[y:y + h, x:x + w, 3] = 1 if alpha is None else alpha
    s = lambda k: ATLAS[k][2:]
    lay("skin_face", skin(a, True, 448)[0]); lay("skin_body", cv2.resize(skin(a, False, 448)[0].astype("f4"), s("skin_body"), interpolation=cv2.INTER_AREA)); lay("eye", eye(a, 128, True) * .8)
    if a["hair"]["style"] != "none":
        c, al = hair_picture(a, *s("hair_cards")); lay("hair_cards", c, al)
    for w in b.worn[0]:
        c, _, orm, _ = cloth(w, s(w["slot"])); lay(w["slot"], c * (.75 + .25 * orm[..., :1]))
    return img


def to_atlas(o):
    x, y, w, h = ATLAS[o.get("slot", o["material"])]; u = np.clip(o["uv"], 0, 1); m = 1.5
    return np.stack([(x + m + u[:, 0] * (w - 2 * m)) / 1024, 1 - (y + m + (1 - u[:, 1]) * (h - 2 * m)) / 1024], 1)


# ---- movement, to draw the eight views standing
def matrices(b, clip, seconds):
    h, m = read("library/motion_" + ("woman" if b.sh["sex"] == "f" else "man")); c = next(x for x in h["clips"] if x["name"] == clip); t = m["time"][c["start"]:c["start"] + c["frames"]]; i = c["start"] + int(np.argmin(np.abs(t - seconds % c["seconds"]))); q = unit(m["rotation"][i] / 32767); J = b.joints; par = b.ch["parents"]; hip = (m["pelvis"][i] - h["pelvis_rest"]) * J[27, 1] / h["pelvis_rest"][1]
    x, y, z, w = q.T; R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3); G = {}
    def go(k):
        if k in G:
            return G[k]
        p = par[k]; t = J[k] - (J[p] if p >= 0 else 0) + (hip if k == 27 else 0)
        G[k] = (R[k], t) if p < 0 else (go(p)[0] @ R[k], go(p)[0] @ t + go(p)[1]); return G[k]
    M = np.zeros((53, 3, 4))
    for k in range(53):
        r, t = go(k); M[k, :, :3] = r; M[k, :, 3] = t - r @ J[k]
    return M


def views(b, parts, img):
    """The whole person from eight sides, the front first, turning by 45 degrees; 32 x 64 points stand for 1 x 2 metres."""
    M = matrices(b, "idle", 1.0); P, N, U, T = [], [], [], []; k = 0
    for o in parts:
        S = (M[o["bones"].astype(int)] * o["shares"][..., None, None]).sum(1); P.append((S[:, :, :3] @ o["P"][..., None])[..., 0] + S[:, :, 3]); N.append((S[:, :, :3] @ o["N"][..., None])[..., 0]); U.append(to_atlas(o)); T.append(o["tri"] + k); k += len(P[-1])
    P, N, U, T = map(np.concatenate, (P, N, U, T)); tex = img.copy(); z = 8; pic = np.zeros((64, 256, 4)); tall = 2.0 * max(1, (P[:, 1].max() + .02) / 2.0)
    for i in range(8):
        a = i * np.pi / 4; R = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]); q = P @ R.T; s = 64 * z / tall; scr = np.stack([16 * z + q[:, 0] * s, 64 * z - 1 - (q[:, 1] + .005) * s, -q[:, 2]], 1)
        L = lambda c: raster._fill(scr, T, U[T], N @ R.T, tex, np.tile([c, c, c, 1.0], (len(T), 1)), 32 * z, 64 * z, unit(np.array([-.35, .6, .72])))
        x = L(1.0); hit = np.abs(x - .32).max(-1) > 1e-6; f = lambda v: v.reshape(64, z, 32, z, -1).mean((1, 3)); al = f(hit * 1.0)[..., 0]; pic[:, i * 32:i * 32 + 32, :3] = f(x * hit[..., None]) / np.maximum(al, 1e-3)[..., None]; pic[:, i * 32:i * 32 + 32, 3] = np.clip(al * 1.15, 0, 1)
    img[960:1024, :256] = np.clip(pic, 0, 1); return img


# ---- glTF
class Glb:
    def __init__(self):
        self.j = dict(asset=dict(version="2.0", generator="citizens build_people.py"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], textures=[], images=[], samplers=[dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)], accessors=[], bufferViews=[], buffers=[dict(byteLength=0)], skins=[]); self.b = bytearray(); self.pics = {}

    def view(self, raw, target=None):
        self.b += b"\0" * (-len(self.b) % 4); self.j["bufferViews"].append(dict(buffer=0, byteOffset=len(self.b), byteLength=len(raw), **(dict(target=target) if target else {}))); self.b += raw; return len(self.j["bufferViews"]) - 1

    def put(self, a, kind, target=None, normalized=False, bounds=False):
        a = np.ascontiguousarray(a); comp = {"f4": 5126, "u2": 5123, "u4": 5125, "u1": 5121}[a.dtype.str[1:]]; x = dict(bufferView=self.view(a.tobytes(), target), componentType=comp, count=len(a), type=kind)
        if normalized:
            x["normalized"] = True
        if bounds:
            x.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        self.j["accessors"].append(x); return len(self.j["accessors"]) - 1

    def sparse(self, a, least):
        i = np.flatnonzero(np.abs(a).max(1) > least); i = i if len(i) else np.array([0]); v = a[i].astype("f4"); x = dict(componentType=5126, count=len(a), type="VEC3", min=np.minimum(v.min(0), 0).tolist(), max=np.maximum(v.max(0), 0).tolist(), sparse=dict(count=len(i), indices=dict(bufferView=self.view(i.astype("u2").tobytes()), componentType=5123), values=dict(bufferView=self.view(v.tobytes()))))
        self.j["accessors"].append(x); return len(self.j["accessors"]) - 1

    def image(self, key, a, colour, png=False):
        if key not in self.pics:
            v = np.round(np.clip(srgb(a) if colour else a, 0, 1) * 255).astype("u1"); v = v[..., [2, 1, 0, 3]] if v.shape[-1] == 4 else v[..., ::-1]; _, raw = cv2.imencode(".png" if png else ".jpg", v, [] if png else [cv2.IMWRITE_JPEG_QUALITY, 90]); self.raw(key, raw.tobytes(), "image/png" if png else "image/jpeg")
        return dict(index=self.pics[key])

    def raw(self, key, raw, mime):
        self.j["images"].append(dict(name=key, bufferView=self.view(raw), mimeType=mime)); self.j["textures"].append(dict(sampler=0, source=len(self.j["images"]) - 1)); self.pics[key] = len(self.j["textures"]) - 1; return dict(index=self.pics[key])

    def material(self, name, **k):
        for i, m in enumerate(self.j["materials"]):
            if m["name"] == name:
                return i
        pbr = {x: k.pop(x) for x in ("baseColorTexture", "baseColorFactor", "metallicRoughnessTexture", "metallicFactor", "roughnessFactor") if x in k}; pbr.setdefault("metallicFactor", 0 if "metallicRoughnessTexture" not in pbr else 1); self.j["materials"].append(dict(name=name, pbrMetallicRoughness=pbr, **k)); return len(self.j["materials"]) - 1

    def skeleton(self, b):
        names, par = b.ch["bone_names"], b.ch["parents"]; J = b.joints; N = self.j["nodes"]; at = {}
        for i, n in enumerate(names):
            at[i] = len(N); N.append(dict(name=n, translation=(J[i] - (J[par[i]] if par[i] >= 0 else 0)).tolist()))
        for i, p in enumerate(par):
            if p >= 0:
                N[at[p]].setdefault("children", []).append(at[i])
        inv = np.tile(np.eye(4, dtype="f4"), (53, 1, 1)); inv[:, 3, :3] = -J; self.j["skins"].append(dict(joints=[at[i] for i in range(53)], skeleton=at[par.index(-1)], inverseBindMatrices=self.put(inv.reshape(53, 16), "MAT4"))); self.j["scenes"][0]["nodes"].append(at[par.index(-1)])

    def save(self, path):
        self.b += b"\0" * (-len(self.b) % 4); self.j["buffers"][0]["byteLength"] = len(self.b); j = {k: v for k, v in self.j.items() if v or k in ("scene",)}; h = json.dumps(j, separators=(",", ":")).encode(); h += b" " * (-len(h) % 4)
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(h) + len(self.b)) + struct.pack("<II", len(h), 0x4E4F534A) + h + struct.pack("<II", len(self.b), 0x004E4942) + bytes(self.b))


def save_level(b, level, parts, crowd):
    g = Glb(); g.skeleton(b); a = b.a; size = 1024 if level == 0 else 512
    def material(o):
        m = o["material"]
        if level >= 2:
            tex = dict(index=g.pics["crowd"]) if "crowd" in g.pics else g.raw("crowd", crowd, "image/png")
            return g.material(m, baseColorTexture=tex, roughnessFactor=.62 if m.startswith("skin") else .8, **(dict(alphaMode="MASK", alphaCutoff=.35, doubleSided=True) if m == "hair_cards" else dict(doubleSided="cloth" in m)))
        if m in ("skin_face", "skin_body"):
            c, n, r = b.skins.setdefault((m, size), skin(a, m == "skin_face", size)); return g.material(m, baseColorTexture=g.image(m, c, True), normalTexture=g.image(m + "_normal", n, False), metallicRoughnessTexture=g.image(m + "_orm", r, False), occlusionTexture=g.image(m + "_orm", r, False))
        if "worn" in o:
            c, n, r, t = cloth(o["worn"], size); f = np.maximum(c.reshape(-1, 3).max(0), 1e-3); return g.material(m, baseColorTexture=g.image(m, c / f, True), baseColorFactor=[*np.round(f, 5).tolist(), 1], normalTexture=g.image(m + "_normal", n, False), metallicRoughnessTexture=g.image(m + "_orm", r, False), occlusionTexture=g.image(m + "_orm", r, False), doubleSided=True)
        if m == "eye":
            return g.material(m, baseColorTexture=g.image(m, eye(a, 256), True), roughnessFactor=.4)
        flat = {"cornea": dict(baseColorFactor=[1, 1, 1, .04], roughnessFactor=.04, alphaMode="BLEND"), "tear": dict(baseColorTexture=dict(index=g.pics["tear"]) if "tear" in g.pics else g.raw("tear", tear(), "image/png"), roughnessFactor=.12, alphaMode="BLEND"), "mouth": dict(baseColorFactor=[.45, .14, .13, 1], roughnessFactor=.3), "teeth": dict(baseColorFactor=[.68, .60, .49, 1], roughnessFactor=.2), "lash": dict(baseColorFactor=[.012, .008, .006, 1], roughnessFactor=.6, doubleSided=True), "brow": dict(baseColorFactor=[*brow(a).tolist(), 1], roughnessFactor=.6, doubleSided=True)}
        return g.material(m, **flat[m])
    faces = []; rest = []
    for o in parts:
        uv = to_atlas(o) if level >= 2 else o["uv"]; at = dict(POSITION=g.put(o["P"].astype("f4"), "VEC3", 34962, bounds=True), NORMAL=g.put(unit(o["N"]).astype("f4"), "VEC3", 34962), TEXCOORD_0=g.put(np.stack([uv[:, 0], 1 - uv[:, 1]], 1).astype("f4"), "VEC2", 34962), JOINTS_0=g.put(o["bones"].astype("u1"), "VEC4", 34962), WEIGHTS_0=g.put(o["shares"].astype("f4"), "VEC4", 34962))
        if level < 2 and "own" in o:
            at["TEXCOORD_1"] = g.put(o["own"].astype("f4"), "VEC2", 34962)
        if "T" in o:
            at["TANGENT"] = g.put(o["T"].astype("f4"), "VEC4", 34962)
        x = dict(attributes=at, indices=g.put(o["tri"].reshape(-1).astype("u2"), "SCALAR", 34963), material=material(o)); moves = level < 2 and "at" in o and o["material"] != "skin_body"
        if moves:
            x["targets"] = []
            for i, (dp, dn) in enumerate(b.moves[: 13 if level else None]):
                t = dict(POSITION=g.sparse(dp[o["at"]], 2e-5))
                if dn is not None:
                    t["NORMAL"] = g.sparse(dn[o["at"]], .004)
                elif i >= 13:
                    t["NORMAL"] = g.sparse(np.zeros((len(o["at"]), 3)), 1)
                x["targets"].append(t)
        (faces if moves else rest).append(x)
    names = b.ch["expressions"][: 13 if level else None]; N = g.j["nodes"]
    for n, l in (("face", faces), ("body", rest)):
        if l:
            g.j["meshes"].append(dict(name=n, primitives=l, **(dict(weights=[0] * len(names), extras=dict(targetNames=names)) if n == "face" else {}))); N.append(dict(name=n, mesh=len(g.j["meshes"]) - 1, skin=0)); g.j["scenes"][0]["nodes"].append(len(N) - 1)
    return g


def made_from(a):
    """Everything this person's files come from, and the mark of each: studio/tools/check_levels.py tells by it which files are older than what they show."""
    need = ["library/core.people", "library/levels.people", "library/hair_far.people", "library/shapes/shape_%02d.people" % a["body"], "faces/faces.people", "faces/%s_skin.jpg" % a["face"]["base"], "hair/hair.json", "skins/eye_map.png"]
    need += ["skins/%s_%s.%s" % (p, q, e) for p in ("face", "body") for q, e in (("young_pigment", "jpg"), ("old_pigment", "jpg"), ("young_relief", "jpg"), ("old_relief", "jpg"), ("marks", "png"))] + (["hair/%s.people" % hair_file(a["hair"])] if a["hair"]["style"] != "none" else [])
    need += ["outfits/%s%s" % (g["name"], e) for g in a["outfit"].values() if g and g.get("name") for e in (".people", "_info.png", "_fold.png")]
    mark = lambda raw: hashlib.sha1(raw).hexdigest()[:12]; out = {f: mark(open(os.path.join(paths.PEOPLE, f), "rb").read()) for f in need}
    out.update({"generator/" + f: mark(open(os.path.join(paths.HERE, f), "rb").read()) for f in ("build_people.py", "compose.py")}); out["appearance"] = mark(json.dumps(a, sort_keys=True).encode()); return out


def build(i):
    c = compose.cast()[i]; b = compose.Body(c["appearance"]); b.worn = compose.outfit(b); b.skins = {}; name = "%s_%s_%s" % (c["sex"], c["age"], c["wear"]); out = os.path.join(paths.PEOPLE, "bodies", name); os.makedirs(out, exist_ok=True)
    b.moves = []
    for k, n in enumerate(b.ch["expressions"]):
        p = b.express({n: 1.0}); b.moves.append((p - b.p, b.normals(p) - b.n if k < 13 else None))
    parts = [pieces(b, l) for l in range(4)]; img = views(b, parts[2], atlas(b)); v = np.round(np.clip(img, 0, 1) * 255).astype("u1")[..., [2, 1, 0, 3]]; _, raw = cv2.imencode(".png", v); open(os.path.join(out, "crowd_1024.png"), "wb").write(raw.tobytes())
    counts = {}
    for l, n in enumerate(LEVELS):
        g = save_level(b, l, parts[l], raw.tobytes()); g.save(os.path.join(out, n + ".glb")); counts[n] = dict(triangles=int(sum(len(o["tri"]) for o in parts[l])), points=int(sum(len(o["P"]) for o in parts[l])), pieces=len(parts[l]))
    e = dict(id=name, sex=c["sex"], age=c["age"], wear=c["wear"], height_m=round(float(max(o["P"][:, 1].max() for o in parts[0])), 3), reference_body=i, counts=counts, made_from=made_from(b.a)); json.dump(e, open(os.path.join(out, "body.json"), "w")); print(name, {k: v["triangles"] for k, v in counts.items()}, [round(os.path.getsize(os.path.join(out, n + ".glb")) / 1e6, 1) for n in LEVELS], flush=True)


if __name__ == "__main__":
    for i in map(int, sys.argv[1:] or range(16)):
        build(i)
