"""What a head of hair looks like from beyond nine metres, taken from its own strands: laid out round the head, the outermost on top.
One picture a cut, for the skin of hair in hair_hull.py: how light it is there, how much of it is covered, and which way the hair runs.
Usage: python3 build_hair_far.py [cut ...]   (after every change of a cut; without names: all)"""
import glob
import hashlib
import os
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter

import compose
import pack
import paths

MIDDLE = np.array([0, 5.0, -1.5])  # of the head, centimetres; the same in people_crowd.gdshader
ROUND = 10.0  # centimetres of the picture for a radian over the crown
WIDE, STEP = 256, .34  # points round the head; centimetres a point downwards
FILE = os.path.join(paths.PEOPLE, "library", "hair_far.people")
MORE = ("hair/beard.people", "library/core.people", "faces/faces.people")  # beards, brows and lids come from these
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def chart(p):
    """Way round (0 to 1, the face in the middle), centimetres down from the crown, distance from the middle."""
    q = p - MIDDLE; flat = np.hypot(q[..., 0], q[..., 2]); up = q[..., 1] > 0; r = np.where(up, np.linalg.norm(q, axis=-1), flat)
    return np.arctan2(q[..., 0], q[..., 2]) / (2 * np.pi) + .5, np.where(up, np.arctan2(flat, np.maximum(q[..., 1], 0)) * ROUND, np.pi / 2 * ROUND - q[..., 1]), r


def strands(h, a, many=16000, points=110):
    """The hair at rest on the neutral head, as people_hair_strands.gdshader puts it together: guides, and what each strand has beside them."""
    n = min(many, len(a["strand_guide"])); points = min(points, h["shape_points"] * 3); g, w = a["strand_guide"][:n].astype(int), a["strand_share"][:n] / 65535.0; w = w / w.sum(1, keepdims=True); G = a["guides"][0].astype(float) * h["step"]; s = a["strand_seed"][:n, 3] / 255.0
    along = np.linspace(0, 1, points); y = np.minimum(along[None] * s[:, None], .99999) * 19; i = y.astype(int); f = (y - i)[..., None]; P = np.zeros((n, points, 3)); row = np.arange(n)[:, None]
    for e in range(4):
        P += w[:, e, None, None] * (G[g[:, e, None], i] * (1 - f) + G[g[:, e, None], i + 1] * f)
    m = h["shape_points"]; S = a["shape"][:n].astype(float); S = (S[..., :3] - 128) * np.exp2(S[..., 3:] * .05) * .02 / 127; y = np.minimum(along * (m - 1), m - 1.0001); i = y.astype(int); f = (y - i)[None, :, None]; aside = S[row, i[None]] * (1 - f) + S[row, i[None] + 1] * f
    return P + aside, a["strand_seed"][:n, 0] / 255.0, a["big_seed"][:n, 0] / 255.0


def picture(P, own, lock):
    d = np.diff(P, axis=1); L = np.linalg.norm(d, axis=2); mid = (P[:, 1:] + P[:, :-1]) / 2; k = max(1, int(np.ceil(np.percentile(L, 98) / (STEP * .7)))); u, v, r = chart(mid); _, high, _ = chart(P); deep = float(np.percentile(high, 99.8)) + 1.5
    H = int(np.clip(np.ceil(deep / STEP / 4) * 4, 48, 192)); step = deep / H; tone = np.zeros((H, WIDE)); mass, fine, c2, s2, top = (np.zeros_like(tone) for _ in range(5))
    # the way a strand runs in the picture: east and down at its place
    q = mid - MIDDLE; flat = np.maximum(np.hypot(q[..., 0], q[..., 2]), .3); east = np.stack([q[..., 2] / flat, 0 * flat, -q[..., 0] / flat], -1); out = unit(np.where(q[..., 1:2] > 0, q, q * [1, 0, 1])); down = np.cross(east, out); t = unit(d); te, td = (t * east).sum(-1), (t * down).sum(-1); down = None
    parts = [(u + (j / k - .5 + .5 / k) * (te * L / (flat * 2 * np.pi)), v + (j / k - .5 + .5 / k) * td * L) for j in range(k)]; at = [(np.floor(a * WIDE).astype(int) % WIDE, np.clip((b / step).astype(int), 0, H - 1)) for a, b in parts]
    for x, y in at:
        np.maximum.at(top, (y, x), r)
    round_ = lambda a, s: gaussian_filter(a, s, mode=("nearest", "wrap")); size = np.maximum(2 * np.pi * np.sin(np.clip((np.arange(H) + .5) * step / ROUND, 0, np.pi / 2)) * 10.5, 2)[:, None] / WIDE * step  # square centimetres of a point
    few = np.arange(len(P)) < len(P) // 4; bright = np.broadcast_to((.66 + .70 * own)[:, None] * (.86 + .28 * ((lock * 9.1) % 1))[:, None], L.shape)  # near by a third of the hairs are drawn, wider: their light and dark is what the eye knows
    n = np.maximum(np.hypot(te, td), 1e-6); C, S_ = (te * te - td * td) / n ** 2, 2 * te * td / n ** 2
    add = lambda cells, w: np.bincount(cells.reshape(-1), w.reshape(-1), H * WIDE).reshape(H, WIDE)
    for x, y in at:  # what lies more than some millimetres beneath the outermost is hardly seen
        c = y * WIDE + x; w = L / k * np.exp(-np.maximum(top[y, x] - r, 0) / .35); z = (w * np.exp(-np.maximum(top[y, x] - r, 0) / .12))[few]; tone += add(c[few], z * bright[few]); fine += add(c[few], z); mass += add(c, w); c2 += add(c, w * C); s2 += add(c, w * S_)
    full = round_(mass, .6); some = np.maximum(full, 1e-6); c2, s2 = (round_(a, .6) / some for a in (c2, s2)); tone = (round_(tone, .5) + 1e-4) / (round_(fine, .5) + 1e-4); wide = .021 * 26000 / len(P)
    cover = 1 - np.exp(-full / size * wide * 3.2); seen = np.where(top > 0, top, 0); hole = seen == 0; near = np.where(hole, 0, 1.0); soft = lambda a, s: round_(a * near, s) / np.maximum(round_(near, s), 1e-6)
    level = soft(seen, 1.0); hills = level - soft(seen, 7); rough = float(np.std(hills[(cover > .9)])); groove = maximum_filter(soft(seen, .7), (int(1.6 / step) | 1, 9), mode=("nearest", "wrap")) - soft(seen, .7)
    tone = tone * np.exp(-np.clip(groove - .15, 0, 2) * .85); tone = tone / np.average(tone, weights=cover + 1e-6)
    y, x = distance_transform_edt(np.tile(cover < .25, (1, 3)), return_distances=False, return_indices=True)[:, :, WIDE:2 * WIDE]; tone, c2, s2 = (a[y, x % WIDE] for a in (tone, c2, s2))  # beyond the hair its own colour goes on: an edge is not dark
    return np.stack([np.clip(tone * .5, 0, 1), cover, c2 * .5 + .5, s2 * .5 + .5], -1), deep, rough


def beards(size=112):
    """How much of the skin each beard covers, over the picture of the face: its strands, laid on the skin they grow from."""
    from scipy.spatial import cKDTree
    h, a = pack.read(os.path.join(paths.PEOPLE, "hair", "beard.people")); ch, c = compose.read("library/core"); q = next(q for q in ch["pieces"] if q["name"] == "skin_face"); t = c["index"][q["start"] // 3:(q["start"] + q["count"]) // 3].astype(int); own = c["own"][np.minimum(c["point"].astype(int), len(c["own"]) - 1)].astype(float); uv = c["uv"].astype(float)
    r = np.random.default_rng(1); e = own[t]; big = np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1) / 2; k = r.choice(len(t), 400000, p=big / big.sum()); w = r.dirichlet((1, 1, 1), len(k)); at = (e[k] * w[..., None]).sum(1); flat = (uv[t][k] * w[..., None]).sum(1)
    cell = lambda x: (np.clip(((1 - x[:, 1]) * size).astype(int), 0, size - 1), np.clip((x[:, 0] * size).astype(int), 0, size - 1)); area = np.zeros((size, size)); np.add.at(area, cell(flat), big.sum() / len(k)); tree = cKDTree(at); out = {}; area = gaussian_filter(area, .7)
    g, m = a["strand_guide"].astype(int), a["strand_share"] / 65535.0; m = m / m.sum(1, keepdims=True); y = np.linspace(0, .95, 6) * 19; i = y.astype(int); f = (y - i)[None, :, None]
    for n, name in enumerate(h["sets"]):
        G = a["guides"][n].astype(float) * h["step"]; P = sum(m[:, j, None, None] * (G[g[:, j]][:, i] * (1 - f) + G[g[:, j]][:, i + 1] * f) for j in range(4)) + (a["strand_offset"] * h["offset_step"])[:, None]; L = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1); keep = a["strand_fade"][n] / 255.0
        d, j = tree.query(P.reshape(-1, 3)); mass = np.zeros((size, size)); np.add.at(mass, cell(flat[j]), np.repeat(L * keep / 6, 6) * (d < 1.6) * np.tile(np.linspace(1, .35, 6), len(L))); cover = 1 - np.exp(-gaussian_filter(mass, .7) / np.maximum(area, 1e-3) * .0092 * 1.7); out["beard_" + name] = np.round(np.clip(cover, 0, 1) * 255).astype("u1"); print(name, "covers %.0f %% where it is" % (100 * cover[cover > .1].mean()))
    q = next(q for q in ch["pieces"] if q["name"] == "brow"); k = np.unique(c["point"][c["index"][q["start"] // 3:(q["start"] + q["count"]) // 3]].astype(int)) - len(c["own"]); hairs = (c["own"][c["hair_point"][k].astype(int)] * c["hair_share"][k][..., None]).sum(1); spot = cell(flat[tree.query(hairs)[1]]); fh, F = compose.read("faces/faces"); wide = c["hair_width"][k] / max(c["hair_width"][k].max(), 1e-9)
    for n, f in enumerate(fh["face_names"]):  # the hairs this face's brows have, the thin ones a little
        m = F["brows"][n][k] / 255.0; mass = np.zeros((size, size)); np.add.at(mass, spot, m * wide); mass = gaussian_filter(mass, .55) / np.maximum(area, 1e-3); out["brow_" + f] = np.round(np.clip(1 - np.exp(-mass / np.percentile(mass[mass > mass.max() * .1], 60) * 1.1), 0, 1) * 255).astype("u1")
    # the edge of the lids, where the lashes stand: the upper one is a dark line even from afar
    q = next(q for q in ch["pieces"] if q["name"] == "lash"); k = np.unique(c["point"][c["index"][q["start"] // 3:(q["start"] + q["count"]) // 3]].astype(int)) - len(c["own"]); rim = (c["own"][c["hair_point"][k].astype(int)] * c["hair_share"][k][..., None]).sum(1)
    d = np.linalg.norm(c["hair_offset"][k], axis=1); rim = rim[d <= np.percentile(d, 20) + 1e-6]; low_, high_ = np.percentile(rim[:, 1], (2, 98)); over = rim[:, 1] > (low_ + high_) / 2; print("lids:", len(rim), "roots of lashes from %.2f to %.2f" % (low_, high_)); line = np.zeros((size, size)); d = cKDTree(rim[over]).query(at)[0]; low = cKDTree(rim[~over]).query(at)[0]; np.add.at(line, cell(flat), np.maximum(np.exp(-(d / .20) ** 2), .40 * np.exp(-(low / .14) ** 2))); many = np.zeros((size, size)); np.add.at(many, cell(flat), 1); out["lids"] = np.round(np.clip(gaussian_filter(line, .35) / np.maximum(gaussian_filter(many, .35), 1e-3), 0, 1) * 255).astype("u1")
    return out


def mark(f):
    return hashlib.sha1(open(f, "rb").read()).hexdigest()[:12]


def main(names):
    old = pack.read(FILE)[1] if names and os.path.exists(FILE) else {}; book = pack.read(FILE)[0]["cuts"] if old else {}; arrays = dict(old)
    for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "hair", "*.people"))):
        name = os.path.basename(f)[:-7]
        if names and name not in names:
            continue
        h, a = pack.read(f)
        if "hull_2" not in a:
            continue
        p, deep, rough = picture(*strands(h, a)); arrays[name] = np.round(p * 255).astype("u1"); book[name] = dict(of=mark(f), deep=round(deep, 3), rough=round(rough, 3), rows=len(p)); print(name, p.shape[:2], "deep %.1f rough %.2f covered %.2f" % (deep, rough, p[..., 1].mean()), flush=True)
    arrays.update(beards())
    print(pack.write(FILE, arrays, kind="hair_far", wide=WIDE, cuts=book, beards_of=[mark(os.path.join(paths.PEOPLE, f)) for f in MORE]) / 1e6, "MB")


if __name__ == "__main__":
    main(sys.argv[1:])
