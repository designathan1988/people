"""Data the game's graphics card reads directly: the crowd's movements by bone, and the hair strands' constants.
Usage: python3 build_crowd.py [motion strands paint]"""
import glob
import json
import os

import numpy as np

import compose
import footing
import pack
import paths
import retarget
from build_people import picture as picture_of
from compose import read, unit

RATE = 15
GROUPS = {"f": 0, "m": 8, "g": 6, "b": 14}  # the body whose proportions stand for its group


def motion():
    names, par = read("library/core")[0]["bone_names"], read("library/core")[0]["parents"]
    keep = [i for i, n in enumerate(names) if not any(x in n for x in ("index", "middle", "pinky", "ring", "thumb", "root", "toe"))]; to = {b: i for i, b in enumerate(keep)}
    def home(i):
        while i not in to:
            i = names.index("pelvis") if names[i] == "root" else par[i]
        return to[i]
    arrays, clips = {}, {}
    for g, body in GROUPS.items():
        b = compose.Body(dict(body=body)); h, m = read("library/motion_" + dict(f="woman", m="man", g="girl", b="boy")[g]); J = b.joints; k = J[27, 1] / h["pelvis_rest"][1]; rows_r, rows_p, book, at = [], [], [], 0
        for c in h["clips"]:
            t = m["time"][c["start"]:c["start"] + c["frames"]]; n = max(2, int(np.ceil(c["seconds"] * RATE)) + 1); s = np.linspace(0, c["seconds"], n); q = unit(m["rotation"][c["start"]:c["start"] + c["frames"]] / 32767); i = np.clip(np.searchsorted(t, s, "right") - 1, 0, max(len(t) - 2, 0)); j = np.minimum(i + 1, len(t) - 1); f = np.clip((s - t[i]) / np.maximum(t[j] - t[i], 1e-6), 0, 1)[:, None]
            a, d = q[i], q[j]; d = np.where((a * d).sum(-1, keepdims=True) < 0, -d, d); q = unit(a * (1 - f[..., None]) + d * f[..., None]); pel = m["pelvis"][c["start"]:c["start"] + c["frames"]]; hip = (pel[i] * (1 - f) + pel[j] * f - h["pelvis_rest"]) * k
            x, y, z, w = np.moveaxis(q, -1, 0); R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(n, 53, 3, 3); G, P, Q = np.zeros_like(R), np.zeros((n, 53, 3)), np.zeros((n, 53, 4)); done = set()
            def go(b_):
                if b_ in done:
                    return
                p = par[b_]; off = J[b_] - (J[p] if p >= 0 else 0) + (hip if b_ == 27 else 0) * 1.0
                if p < 0:
                    G[:, b_], P[:, b_], Q[:, b_] = R[:, b_], off, q[:, b_]
                else:
                    go(p); G[:, b_] = G[:, p] @ R[:, b_]; P[:, b_] = P[:, p] + (G[:, p] @ np.broadcast_to(off, (n, 3))[..., None])[..., 0]; Q[:, b_] = times(Q[:, p], q[:, b_])
                done.add(b_)
            for b_ in range(53):
                go(b_)
            Q = Q[:, keep]; Q[Q[..., 3] < 0] *= -1; rows_r.append(Q); rows_p.append(P[:, keep]); feet = P[:, [names.index("foot_l"), names.index("foot_r")]]; way = np.diff(feet, axis=0) * (n - 1) / c["seconds"]; high = (feet[1:, :, 1] + feet[:-1, :, 1]) / 2; stands = high < high.min(0) + .025
            speed, side = (float(-np.median(way[..., k][stands])) if c["name"].startswith(("walk", "run")) else 0.0 for k in (2, 0))  # how fast the ground goes by under the standing foot
            if speed or side:  # that was by the ankles, fifteen times a second: a first guess for the soles
                fine = int(c["seconds"] * 60) + 1; x = np.linspace(0, c["seconds"], fine); i = np.clip(np.searchsorted(t, x, "right") - 1, 0, max(len(t) - 2, 0)); f = np.clip((x - t[i]) / np.maximum(t[i + 1] - t[i], 1e-6), 0, 1)[:, None]; turn = unit(m["rotation"][c["start"]:c["start"] + c["frames"]] / 32767); a, d = turn[i], turn[i + 1]; d = np.where((a * d).sum(-1, keepdims=True) < 0, -d, d)
                W = retarget.globals_(unit(a * (1 - f[..., None]) + d * f[..., None])); A = retarget.places(W, J, (pel[i] * (1 - f) + pel[i + 1] * f - h["pelvis_rest"]) * k + J[27])[:, footing.FEET]; U = footing.under(W[:, footing.FEET], W[:, footing.TOES], A, body); was = footing.slides(U, (side, speed), 60); side, speed = (float(v) for v in footing.pace(U, (side, speed), 60)); print("   %s %-12s %.3f m/s, soles slide %2.0f mm (%2.0f before)" % (g, c["name"], speed, footing.slides(U, (side, speed), 60) * 1000, was * 1000))
            book.append(dict(name=c["name"], speed=round(speed, 3), side=round(side, 3), height=round(float(J[27, 1]), 4), start=at, frames=n, seconds=c["seconds"], loops=c["loops"])); at += n
        r = np.concatenate(rows_r); p = np.concatenate(rows_p); arrays["turn_" + g] = picture(r); arrays["place_" + g] = picture(np.concatenate([p, p[..., :1] * 0], -1)); arrays["joints_" + g] = J[keep].astype("f4"); clips[g] = book; print(g, r.shape)
    size = pack.write(os.path.join(compose.LIB, "crowd_motion.people"), arrays, kind="crowd_motion", rate=RATE, bones=len(keep), keep=keep, home=[home(i) for i in range(53)], clips=clips["m"], clips_f=clips["f"], clips_g=clips["g"], clips_b=clips["b"]); print(size / 1e6, "MB")


def picture(a):
    """Frames x bones x 4 as half floats, 50 frames side by side in every row of a picture 1000 wide."""
    full = np.zeros((-(-len(a) // 50) * 50, 20, 4), "f2"); full[: len(a)] = a
    return full.reshape(-1, 1000, 4).view("u2")


def times(a, b):
    x1, y1, z1, w1 = np.moveaxis(a, -1, 0); x2, y2, z2, w2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], -1)


def three(a, b=0, c=0):
    """Three bytes in one number a float holds exactly."""
    return (np.asarray(a).astype("i8") * 65536 + np.asarray(b).astype("i8") * 256 + np.asarray(c)).astype("f4")


def pack_strands(guide, share, normal, seed, big, *places):
    """The strands as the game's shader reads them, a picture 1000 wide: which guides and how much of each; the scalp's direction and eight numbers; then places."""
    n = len(guide); t = np.zeros((n, 2 + len(places), 4), "f4"); g = guide.astype("i8"); w = np.round(share / share.sum(1, keepdims=True) * 4095).astype("i8"); m = np.round(normal * 127).astype(int) + 128; s, b = np.round(seed * 255).astype(int), np.round(big * 255).astype(int)
    t[:, 0] = np.stack([g[:, 0] * 1024 + g[:, 1], g[:, 2] * 1024 + g[:, 3], w[:, 0] * 4096 + w[:, 1], w[:, 2] * 4096 + w[:, 3]], 1); t[:, 1] = np.stack([three(*m.T), three(*s[:, :3].T), three(s[:, 3], b[:, 0], b[:, 1]), three(b[:, 2], b[:, 3])], 1)
    for i, p in enumerate(places):
        t[:, 2 + i, :3] = p
    full = np.zeros((-(-n * t.shape[1] // 1000) * 1000, 4), "f4"); full[: n * t.shape[1]] = t.reshape(-1, 4)
    return full


def strands():
    """Combed hair and beards: five points of the picture a strand, with its place beside the guides and the middles of its two locks."""
    out = {}; many = {}
    for key, name in (("hair", "roots"), ("beard", "beard")):
        h, d = read("hair/" + name); o = d["strand_offset"] * h["offset_step"]; many[key] = len(o)
        out[key] = pack_strands(d["strand_guide"], d["strand_share"] / 65535, d["strand_normal"] / 127, d["strand_seed"] / 255, d["big_seed"] / 255, o, d["strand_lock"] * h["offset_step"] + o, d["strand_big"] * h["offset_step"] + o)
    h, d = read("hair/beard"); f = d["strand_fade"].reshape(len(h["sets"]), -1)
    for k, v in zip(h["sets"], f):  # how much of each hair a beard keeps
        q = np.zeros(-(-len(v) // 1000) * 1000, "u1"); q[: len(v)] = v; out["fade_" + k] = q
    print(pack.write(os.path.join(compose.LIB, "strands.people"), out, kind="strands", width=1000, many=many) / 1e6, "MB")


def same_strands():
    """Every measured cut holds its strands twice, as the page reads them and as the game does. Comb.py and sleek.py change the first; here the second is made from it, so both draw the same hair."""
    for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "hair", "*.people"))):
        h, a = pack.read(f)
        if "strands_game" not in a:
            continue
        t = pack_strands(a["strand_guide"], a["strand_share"] / 65535, a["strand_normal"] / 127, a["strand_seed"] / 255, a["big_seed"] / 255)
        if not np.array_equal(t, a["strands_game"]):
            off = (t != a["strands_game"]).any(1).sum(); h.pop("arrays"); a = dict(a, strands_game=t); pack.write(f + ".new", a, **h); os.replace(f + ".new", f); print(os.path.basename(f), "brought up to date,", off, "of", len(t))


def paint():
    """Small copies of the pictures, from which the game paints a whole person's own small picture (people_paint.gd)."""
    small = lambda name, w, h: np.round(picture_of(name, (w, h)) * 255).astype("u1"); out = {}
    for part, w, h in (("face", 112, 112), ("body", 80, 112)):
        for age in ("young", "old"):
            out["%s_pigment_%s" % (part, age)] = small("skins/%s_%s_pigment.jpg" % (part, age), w, h); out["%s_shade_%s" % (part, age)] = small("skins/%s_%s_relief.jpg" % (part, age), w, h)[..., 2]
        out[part + "_marks"] = small("skins/%s_marks.png" % part, w, h)
    for f in json.load(open(os.path.join(paths.HERE, "people.json")))["faces"]:
        out["photo_" + f["id"]] = small("faces/%s_skin.jpg" % f["id"], 112, 112)
    out["eye"] = small("skins/eye_map.png", 128, 128); sizes = dict(top=(128, 128), full=(128, 128), bottom=(96, 96), shoes=(96, 48), accessory=(32, 32))
    for f in sorted(os.listdir(os.path.join(paths.PEOPLE, "outfits"))):
        if f.endswith(".people"):
            n = f[:-7]; out["info_" + n] = small("outfits/%s_info.png" % n, *sizes[read("outfits/" + n)[0]["slot"]])
    print(pack.write(os.path.join(compose.LIB, "paint.people"), out, kind="paint") / 1e6, "MB")


if __name__ == "__main__":
    import sys
    for k in sys.argv[1:] or ("motion", "strands", "same_strands", "paint"):
        globals()[k]()
