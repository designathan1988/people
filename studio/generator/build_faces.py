"""The faces to choose from and the live controls of a face, both as moves of the scan's points (its own centimetres)."""
import json
import os
import sys

import cv2
import numpy as np

import core
import ict
import lips
import pack
import paths
from sculpt import sculpt, step

OUT = os.path.join(paths.PEOPLE, "faces")
# places found by the drawing of the texture, the same on every face
MARK = dict(nose_tip=(.5, .605), nose_root=(.5, .735), nose_base=(.5, .535), wing_r=(.445, .565), wing_l=(.555, .565), mouth_r=(.447, .432), mouth_l=(.553, .432), lip_top=(.5, .468),
            lip_mid_u=(.5, .445), lip_mid_d=(.5, .418), lip_low=(.5, .392), chin=(.5, .315), chin_low=(.5, .25), eye_ri=(.405, .716), eye_ro=(.315, .716), eye_li=(.595, .716), eye_lo=(.685, .716),
            lid_ru=(.35, .725), lid_rd=(.35, .708), lid_lu=(.65, .725), lid_ld=(.65, .708), brow_r=(.36, .785), brow_l=(.64, .785), bone_r=(.24, .62), bone_l=(.76, .62), jaw_r=(.14, .42), jaw_l=(.86, .42),
            forehead=(.5, .90), ear_ru=(.02, .66), ear_rd=(.05, .50), ear_lu=(.98, .66), ear_ld=(.95, .50), cheek_r=(.28, .47), cheek_l=(.72, .47))


def traits():
    d = ict.load()
    fu = np.unique(d["ft"][d["material"] == "M_Face"])
    uv = d["vt"][fu]
    owner = np.zeros(len(d["vt"]), int); owner[d["ft"].reshape(-1)] = d["fv"].reshape(-1)
    m = {k: int(owner[fu[np.argmin(((uv - v) ** 2).sum(1))]]) for k, v in MARK.items()}
    I = d["identity"].astype(float)
    dif = lambda a, b, e: I[:, m[a], e] - I[:, m[b], e]
    mid = lambda a, b, e: (I[:, m[a], e] + I[:, m[b], e]) / 2
    T = dict(nose_width=dif("wing_l", "wing_r", 0), nose_length=dif("nose_root", "nose_base", 1), nose_tip=I[:, m["nose_tip"], 2] - mid("wing_r", "wing_l", 2),
             mouth_width=dif("mouth_l", "mouth_r", 0), upper_lip=dif("lip_top", "lip_mid_u", 1), lower_lip=dif("lip_mid_d", "lip_low", 1), face_width=dif("bone_l", "bone_r", 0),
             jaw_width=dif("jaw_l", "jaw_r", 0), chin_height=dif("lip_low", "chin_low", 1), chin_forward=I[:, m["chin"], 2] - I[:, m["lip_low"], 2], cheeks=I[:, m["cheek_l"], 0] - I[:, m["cheek_r"], 0],
             eye_opening=dif("lid_ru", "lid_rd", 1) + dif("lid_lu", "lid_ld", 1), eye_width=dif("eye_ri", "eye_ro", 0) + dif("eye_lo", "eye_li", 0), eye_distance=dif("eye_li", "eye_ri", 0),
             eye_tilt=dif("eye_ro", "eye_ri", 1) + dif("eye_lo", "eye_li", 1), brow_height=mid("brow_r", "brow_l", 1) - mid("lid_ru", "lid_lu", 1), forehead=dif("forehead", "nose_root", 1),
             ear_size=dif("ear_ru", "ear_rd", 1) + dif("ear_lu", "ear_ld", 1), face_length=dif("nose_root", "chin_low", 1))
    A = np.stack(list(T.values())); A /= np.linalg.norm(A, axis=1, keepdims=True)
    go = np.linalg.solve(A @ A.T + .12 * np.eye(len(A)), A)
    go /= np.linalg.norm(go, axis=1, keepdims=True)
    go *= np.sign((go * A).sum(1, keepdims=True))
    return list(T), go


def person(seed, spread=.8):
    r = np.random.default_rng(seed)
    c = r.normal(size=100)
    return np.clip(c, -2.2, 2.2) * spread


def sheet(kind, path, first=0, count=32):
    """A contact sheet of chance faces on one sort of head, to choose from by eye."""
    from PIL import Image, ImageDraw
    import bodies, headfit, mh, raster
    d, f, tie = ict.load(), headfit.fit(), bodies.neck_tie()
    raw = mh.shape(**kind)
    keep = np.isin(d["material"], ["M_Face", "M_BackHead", "M_ScleraLeft", "M_ScleraRight"])
    tri, _ = raster.triangles(d["fv"][keep])
    j = mh.joints(raw)["head"]
    tiles = []
    for s in range(first, first + count):
        x = (d["p"] + np.tensordot(person(s), d["identity"], 1)) * f["scale"] + f["shift"] + headfit.carry(raw) - j
        eye = (x[tri].mean(1)[:, 2] > .06) & np.isin(np.arange(len(tri)), np.flatnonzero((tri >= 21451).all(1)))
        col = np.where((tri[:, :1] >= 21451), (.8, .8, .8), (.72, .5, .4))
        im = Image.fromarray(np.hstack([raster.render([dict(v=x, tri=tri, color=col)], yaw=y, center=(0, .03, .05), span=.27, size=(170, 230)) for y in (0, .8)]))
        ImageDraw.Draw(im).text((4, 4), str(s), fill=(255, 255, 0)); tiles.append(np.array(im))
    Image.fromarray(np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, count, 8)])).save(path)


def brow_place(p):
    """Where a hair stands in the brow that fuzz.py lets grow: 0 at the nose to 1 at the tail, and -1 at its lower edge to 1 at the upper one."""
    s = (np.abs(p[:, 0]) - 1.10) / 4.15; mid = 4.92 + .70 * np.sin(np.clip(np.maximum(s, 0) / .70, 0, 1) * 1.45) - 1.45 * np.maximum(s - .64, 0) ** 1.35; wide = .62 * step(-.16, .10, s) * (1 - .30 * s) * (1 - .55 * step(.80, 1.12, s)) + .05
    return s, (p[:, 1] - mid) / wide


def brow_cut(v, s, high, lower=0, upper=0, tail=0, fill=0):
    """A brow of one's own out of the shared one: how much of its lower and upper part and of its tail is gone (0 to 1), and how thick it stands at least where the picture shows too little."""
    v = np.maximum(v, 235 * fill * np.exp(-np.abs(high * 1.25) ** 4) * step(-.10, .06, s) * step(1.06, .80, s)); a, b = -1 + 2 * lower * (.55 + .75 * np.clip(s, 0, 1)), 1 - 2 * upper
    return v * (step(a - .30, a + .20, high) if lower else 1) * (step(b + .20, b - .30, high) if upper else 1) * (step(1.12 - tail, .92 - tail, s) if tail else 1)


def brows(book):
    """For each face and each point of a hair how likely the hair is there, from the brow its picture shows; lashes stay."""
    h, c = pack.read(os.path.join(paths.PEOPLE, "library", "core.people")); d = ict.load(); q = next(x for x in h["pieces"] if x["name"] == "skin_face"); used = np.unique(c["index"].reshape(-1)[q["start"]:q["start"] + q["count"]]); at = np.zeros((len(c["own"]), 2)); at[c["point"][used]] = c["uv"][used]
    first = np.repeat(c["hair_offset"].any(1).reshape(-1), 1); lash = next(x for x in h["pieces"] if x["name"] == "lash"); from_ = c["point"][c["index"].reshape(-1)[lash["start"]:lash["start"] + lash["count"]]].min() - len(c["own"]); uv = (at[c["hair_point"]] * c["hair_share"][..., None]).sum(1); out = []; del first
    root = np.r_[0, np.flatnonzero(np.diff(c["hair_seed"].astype(float)) != 0) + 1]; root = np.repeat(root, np.diff(np.r_[root, len(uv)])); at_root = (c["own"][c["hair_point"][root]] * c["hair_share"][root][..., None]).sum(1); s, high = brow_place(at_root)
    for f in book["faces"]:
        p = os.path.join(OUT, f["id"] + "_skin.jpg"); v = np.full(len(uv), 255, "u1")
        if os.path.exists(p):
            m = cv2.imread(p)[..., 0]; n = m.shape[0]; m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 9))); m = cv2.GaussianBlur(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 7))), (0, 0), 3.0)  # a brow has no holes and no hard rim
            v = m[np.clip(((1 - uv[:, 1]) * n).astype(int), 0, n - 1), np.clip((uv[:, 0] * n).astype(int), 0, n - 1)].astype(float); v = 235 * np.clip((v - 30) / 200, 0, 1) ** 1.1; core = (c["hair_seed"] * 7.3) % 1 < .30; far = np.abs((c["own"][c["hair_point"], 0] * c["hair_share"]).sum(1)); v = np.maximum(v, core * 70 * (np.clip((far - 3.0) / .8, 0, 1) if v[:from_].mean() > 30 else 1)).astype("u1"); v = brow_cut(v.astype(float), s, high, **f.get("brow", {})).astype("u1"); v[from_:] = 255  # the thin tail, and an old or fair face's whole brow, are more than the picture shows; elsewhere, where the picture is not sure there is a brow, there is none
        out.append(v)
    return np.stack(out)


def opened(d, x, photo, ex):
    """The eyes stand as far open as in the person's own picture, against the distance between them."""
    at = np.array(json.load(open(os.path.join(paths.ICT, "vertex_indices.json")))["idx_to_landmark_verts"]); m = np.load(os.path.join(paths.CACHE, "free", "ffhquv", "fit", "%06d.npz" % photo))["marks_front"].astype(float)
    far = lambda q, a, b: np.linalg.norm(q[a] - q[b]); ratio = lambda q: (far(q, 37, 41) + far(q, 38, 40) + far(q, 43, 47) + far(q, 44, 46)) / 4 / (np.linalg.norm(q[36] + q[39] - q[42] - q[45]) / 2)
    wide = d["expression"][ex["eyeWide_L"]] + d["expression"][ex["eyeWide_R"]]; blink = (d["expression"][ex["eyeBlink_L"]] + d["expression"][ex["eyeBlink_R"]]) * .06; now = lambda k: ratio((d["p"] + x + blink + wide * k)[at][:, :2]); want = ratio(m)
    for _ in range(24):
        if now(0) >= want:
            break
        x = x + wide * .04
    return x


def apart(book, x):
    """The heads found in pictures lie closer together than people do: in each group every face goes on, by the group's own part, from their mean."""
    at = {f["id"]: i for i, f in enumerate(book["faces"])}; out = x.copy()
    for g in book.get("apart", []):
        i = [at[n] for n in g["faces"]]; m = x[i].mean(0); out[i] = m + (x[i] - m) * g["by"]
    return out


def sockets(p, x, found):
    """The depth of eye, lids and brow against each other stays as the pictures gave it: set apart and widened, faces got lids that stood out like humps."""
    y = p + found
    for side in (-1, 1):
        r = np.sqrt((((y - np.array([3.1 * side, 4.0, 8.6])) / np.array([2.7, 2.4, 3.6])) ** 2).sum(1)); w = step(1.4, .65, r); dz = x[:, 2] - found[:, 2]; x[:, 2] -= w * .9 * (dz - (w * dz).sum() / w.sum())
    return x


def shaped(book, move):
    """Each face of the book as moves of the scan's points: the head behind its pictures, set apart from the others, then what people.json asks of it."""
    d = ict.load(); kept = np.load(os.path.join(paths.CACHE, "faces.npz")); ex = {str(n): i for i, n in enumerate(d["names"])}; out = []; n = len(d["p"])
    found = np.stack([kept["%06d" % f["photo"]].astype(float) for f in book["faces"]])
    for f, x, own in zip(book["faces"], apart(book, found), found):
        for k, v in f.get("traits", {}).items():
            x = x + move[k][:n] * v
        x = sockets(d["p"], x.copy(), own); x = x + sculpt(d["p"] + x, **f.get("sculpt", {}))
        for k, v in f.get("rest", {}).items():  # nobody's face hangs quite empty
            x = x + d["expression"][ex[k]] * v
        out.append(core.grow(lips.closed(opened(d, x, f["photo"], ex))))
    return np.stack(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = ict.load()
    names, go = traits()
    plain = np.zeros_like(d["p"], float)
    move = np.stack([core.grow(lips.level(np.tensordot(g * 2.4, d["identity"], 1), plain)) for g in go])
    book = json.load(open(os.path.join(paths.HERE, "people.json"))); faces = shaped(book, dict(zip(names, move)))
    a, sa = pack.squeeze(faces); b, sb = pack.squeeze(move)
    size = pack.write(os.path.join(OUT, "faces.people"), dict(faces=a, traits=b, brows=brows(book)), kind="faces", face_names=[f["id"] for f in book["faces"]], face_step=sa, trait_names=names, trait_step=sb)
    print("faces", len(faces), "traits", len(names), size)


if __name__ == "__main__":
    if sys.argv[1:2] == ["sheet"]:
        f = dict(gender=0, age=.45, african=1, asian=.7, caucasian=1.6); m = dict(gender=1, age=.5, african=1, asian=.6, caucasian=1.6)
        sheet(f, sys.argv[2] + "_f.png"); sheet(m, sys.argv[2] + "_m.png", 100)
    else:
        main()
