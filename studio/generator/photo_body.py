"""Lays photographed skin over the painted body: colour, creases of the joints, tendons and nails of the hands, the grain of arms and legs.

The photographs are the free skins of the MakeHuman community, whose drawing our body shares, so every point has its place already. As in scan_skin.py
colour is told as melanin and blood against the person's own tone, so one photograph serves every tone. Only what the painted body already shows is touched:
the parts that are always clothed stay empty. Run after paint_skin.py body_young body_old.
Usage: python3 photo_body.py"""
import os
import shutil

import cv2
import numba as nb
import numpy as np

import pack
import paths
from build_hair import step

OUT = os.path.join(paths.PEOPLE, "skins"); KEEP = os.path.join(paths.CACHE, "painted"); X = os.path.join(paths.HOME if hasattr(paths, "HOME") else "/home/user", "dl", "x"); A = os.path.join(X, "makehuman_system_assets", "skins"); M = os.path.join(X, "skins02", "skins", "mindfront_aksel_skin")
YOUNG = [os.path.join(M, "Aksel_Skin_diffuse.png"), os.path.join(A, "young_caucasian_female", "young_lightskinned_female_diffuse.png"), os.path.join(X, "skins02", "skins", "mindfront_skin_male_african_middleage", "skin_male_african_middleage.png")]
OLD = [os.path.join(A, "old_caucasian_female", "old_lightskinned_female_diffuse.png"), os.path.join(A, "old_caucasian_male", "old_lightskinned_male_diffuse.png")]
SIZE = 4096
blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)


def humours(path):
    """Melanin and blood of a photograph (the lines of pigment() turned round)."""
    al = cv2.imread(path).astype("f4") / 255; lin = np.where(al <= .04045, al / 12.92, ((al + .055) / 1.055) ** 2.4)[..., ::-1]; y = -np.log(np.clip(lin, .004, 1) / np.array([.875, .785, .700], "f4")); inv = np.linalg.pinv(np.array([[.56, .82, 1.06], [.045, .42, .34]], "f4")).astype("f4"); q = y @ inv
    return q[..., 0], q[..., 1]


def own_part(a, on, s):
    """What a place has beside its surroundings, counting only the skin."""
    w = blur(on, s) + 1e-3; return (a - blur(a * on, s) / w) * on


@nb.njit(cache=True)
def _lay(uv, val, out):
    """Values of the corners over every face of the picture, a little past its edges."""
    n = out.shape[0]
    for t in range(len(uv)):
        x, y = uv[t, :, 0] * n, (1 - uv[t, :, 1]) * n; d = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0])
        if abs(d) < 1e-9: continue
        for j in range(max(0, int(y.min()) - 1), min(n, int(y.max()) + 3)):
            for i in range(max(0, int(x.min()) - 1), min(n, int(x.max()) + 3)):
                a = ((i + .5 - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (j + .5 - y[0])) / d; b = ((x[1] - x[0]) * (j + .5 - y[0]) - (i + .5 - x[0]) * (y[1] - y[0])) / d; c = 1 - a - b
                if min(a, b, c) > -.02:
                    for e in range(out.shape[2]): out[j, i, e] = c * val[t, 0, e] + a * val[t, 1, e] + b * val[t, 2, e]


def places():
    """Where in the picture hands and legs lie, and how far along its last bone each place of a finger is (metres beyond the joint)."""
    h, c = pack.read(os.path.join(paths.PEOPLE, "library", "core.people")); q = next(x for x in h["pieces"] if x["name"] == "skin_body"); at = c["index"].reshape(-1)[q["start"]:q["start"] + q["count"]].reshape(-1, 3).astype(int); N = h["bone_names"]; p = c["point"].astype(int)
    s = pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_08.people"))[1]; J = s["joints"].astype(float); W = np.zeros((len(c["bones"]), 53)); np.add.at(W, (np.arange(len(W))[:, None], c["bones"].astype(int)), c["shares"] / 65535.0); of = lambda *k: W[:, [i for i, n in enumerate(N) if n.startswith(k)]].sum(1)
    tip = np.zeros(len(W))
    for g in ("thumb", "index", "middle", "ring", "pinky"):
        for e in "lr":
            a, b = J[N.index(f"{g}_02_{e}")], J[N.index(f"{g}_03_{e}")]; k = W[:, N.index(f"{g}_03_{e}")] > .5; tip[k] = (s["points"][:len(W)][k] - b) @ (b - a) / np.linalg.norm(b - a)
    V = np.stack([of("hand", "thumb", "index", "middle", "ring", "pinky"), of("thigh", "calf", "foot", "toe", "forearm"), tip], 1); out = np.zeros((SIZE, SIZE, 3), "f8"); _lay(c["uv"][at].astype("f8"), V[p[at]], out); return out.astype("f4")


def seams():
    """Places of the body that lie twice in the picture, at the edges of two of its pieces: where each of the two is, and which belong together."""
    h, c = pack.read(os.path.join(paths.PEOPLE, "library", "core.people")); q = next(x for x in h["pieces"] if x["name"] == "skin_body"); at = np.unique(c["index"].reshape(-1)[q["start"]:q["start"] + q["count"]]); p = c["point"][at].astype(int); n = np.bincount(p); at = at[n[p] > 1]; p = c["point"][at].astype(int)
    xy = np.stack([c["uv"][at, 0], 1 - c["uv"][at, 1]], 1) * SIZE; return np.clip(np.round(xy).astype(int), 0, SIZE - 1), np.unique(p, return_inverse=True)[1].reshape(-1)


def mended(a, drawn, wide=46):
    """The two sides of a seam agree: each gives half of the difference, less and less away from the edge."""
    xy, i = seams(); w = blur(drawn, 5) + 1e-3; out = a.copy()
    for e in range(a.shape[2]):
        v = (blur(a[..., e] * drawn, 5) / w)[xy[:, 1], xy[:, 0]]; seen = w[xy[:, 1], xy[:, 0]] > .15; one = np.bincount(i, v * seen) / np.maximum(np.bincount(i, seen * 1.0), 1); both = np.bincount(i, seen * 1.0) > 1; go = np.where(both[i] & seen, one[i] - v, 0); num, den = np.zeros((SIZE // 4, SIZE // 4), "f4"), np.zeros((SIZE // 4, SIZE // 4), "f4"); k = both[i] & seen
        np.add.at(num, (xy[k, 1] // 4, xy[k, 0] // 4), go[k]); np.add.at(den, (xy[k, 1] // 4, xy[k, 0] // 4), 1.0); num, den = blur(num, wide / 4), blur(den, wide / 4); peak = np.median(den[xy[k, 1] // 4, xy[k, 0] // 4]); f = num / (den + 1e-6) * np.clip(den / peak, 0, 1); out[..., e] = np.clip(a[..., e] + cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR), 0, 1)
    return out


def main():
    os.makedirs(KEEP, exist_ok=True); get = lambda age, k: cv2.imread(os.path.join(KEEP, f"body_{age}_{k}.jpg"))[..., ::-1].astype("f4") / 255
    for age in ("young", "old"):
        for k in ("pigment", "relief"):
            kept = os.path.join(KEEP, f"body_{age}_{k}.jpg")
            if not os.path.exists(kept):
                shutil.copy(os.path.join(OUT, f"body_{age}_{k}.jpg"), kept)
    P = get("young", "pigment"); back = P[SIZE - 20, SIZE - 20]; drawn = (np.abs(P - back).max(-1) > .02).astype("u1"); drawn = cv2.morphologyEx(drawn, cv2.MORPH_CLOSE, np.ones((15, 15), "u1")).astype("f4")
    small = cv2.resize(drawn, (2048, 2048), interpolation=cv2.INTER_AREA); up = lambda a: cv2.resize(a.astype("f4"), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC); yy, xx = np.mgrid[0:2048, 0:2048] / 1932 * (1932 / 2048)
    where = places(); less = lambda a: cv2.resize(a, (2048, 2048), interpolation=cv2.INTER_AREA); hands = step(.3, .7, less(where[..., 0])) * small; legs = step(.3, .7, less(where[..., 1])) * small
    # pieces of the picture that meet on the body (wrists, ankles) do not know of each other: towards their edges the photograph fades out
    rim = np.clip(cv2.distanceTransform((small > .5).astype("u1"), cv2.DIST_L2, 5) / 34, 0, 1); rim = rim * rim * (3 - 2 * rim)
    # the neck joins the face, which has its own photograph: ours fades in below the collar
    throat = 1 - step(.30, .14, yy) * step(.17, .23, xx) * step(.59, .53, xx)
    # the strips between the hands and the shins do not belong to them
    nails = cv2.imread(os.path.join(paths.STUDIO, "assets", "nails.png"), 0); nail = cv2.resize(nails, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC).astype("f4") / 255; nail = step(.30, .55, nail)
    # relief photographed on a hand: tendons, knuckles, creases
    n = cv2.imread(os.path.join(M, "Aksel_Skin_NRM.png")).astype("f4") / 127.5 - 1; nx, ny = n[..., 2], n[..., 1]; h = slice(1650, 2030), slice(760, 1560); curl = lambda s: np.abs(np.gradient(nx[h], axis=0) - s * np.gradient(ny[h], axis=1)).mean(); down = 1 if curl(1) < curl(-1) else -1; print("green points", "down" if down > 0 else "up")
    # shins, ankle bones, tendons and knuckles are wide forms: on hands and legs they stay, elsewhere only the grain does
    ny = ny * down; wide = np.clip(blur(hands, 3) + blur(legs, 3), 0, 1); nx, ny = (own_part(a, small, 40) * (1 - wide) + own_part(a, small, 220) * wide for a in (nx, ny)); near = np.clip(cv2.distanceTransform((small > .5).astype("u1"), cv2.DIST_L2, 5) / 16, 0, 1); nx, ny = nx * near, ny * near
    # nails: where the bed ends in the moon and in the free edge
    k, lab, box, _ = cv2.connectedComponentsWithStats((nail > .5).astype("u1")); moon, free = np.zeros_like(nail), np.zeros_like(nail)
    for i in range(1, k):
        if box[i, 4] > 200:
            x, y, w, h_ = box[i, :4]; b = slice(max(0, y - 6), y + h_ + 6), slice(max(0, x - 6), x + w + 6); on = lab[b] == i; t = where[b][..., 2]; lo, hi = np.percentile(t[on], (2, 98)); t = (t - lo) / max(hi - lo, 1e-6); moon[b] = np.maximum(moon[b], step(.24, .06, t) * nail[b]); free[b] = np.maximum(free[b], step(.80, .90, t) * nail[b])
    for age, photos in (("young", YOUNG), ("old", OLD)):
        old = age == "old"; mel, blood = np.zeros((2048, 2048), "f4"), np.zeros((2048, 2048), "f4")
        for f in photos:
            m, b = humours(f); mid = np.median(m[hands > .5]); mel += own_part(m, small, 34) / max(mid, .25) / len(photos); blood += own_part(b, small, 34) / len(photos)
        if old:  # spots, not stains: hands and arms of the old keep what is small and dark
            fine = own_part(mel, small, 7); mel = mel * (1 - .62 * hands) + np.maximum(fine, 0) * .30 * hands; blood = blood * (1 - .55 * hands)
        mel, blood = mel * rim, blood * rim
        on = blur(cv2.dilate(small, np.ones((9, 9))), 2) * throat; hand = blur(hands, 6); P = R = None; P, R = get(age, "pigment"), get(age, "relief")
        gain = 1.0; m_, b_ = up(np.clip(mel * gain * (1.15 if old else 1), -.45, .7) * on), up(np.clip(blood * gain * (1.2 if old else 1), -.5, .8) * on)
        lum = up(np.clip(own_part(mel + .5 * blood, small, 6) * 1.2 * on, -.3, .4)); C = R[..., 2] * np.clip(1 - np.maximum(lum, 0) * (1.4 if old else .9), .45, 1)
        # hands and feet a little redder than arms and shins, not as from the cold
        A_ = P.copy(); far = up(np.clip(hands + legs, 0, 1)); usual = np.median(P[..., 1][(far > .9) & (where[..., 1] > .9) & (nail < .1)]); A_[..., 1] = P[..., 1] + np.minimum(usual + .02 - P[..., 1], 0) * .55 * far * (1 - nail); A_[..., 0] = np.clip(P[..., 0] + m_ * .5 * (1 - nail), 0, 1); A_[..., 1] = np.clip(A_[..., 1] + b_ / 3 * (1 - nail), 0, 1); A_[..., 2] = np.clip(P[..., 2] + up(on * hand) * .02, 0, 1)
        g = (.55 + (1.15 if old else 1.20) * hand + 1.30 * blur(legs, 6) * (1 - hand)) * on; X_, Y_ = R[..., 0] * 2 - 1 + up(nx * g) * (1 - .8 * nail), R[..., 1] * 2 - 1 - up(ny * g) * (1 - .8 * nail)
        # nails: a smooth plate that catches the light, pale at its moon and free edge, set in a fold of skin
        edge = np.clip(blur(nail, 5) * (1 - nail) * 3.2, 0, 1); inner = blur(nail, 7) * nail; A_[..., 0] = A_[..., 0] * (1 - nail) + (.24 - .06 * moon - .12 * free) * nail; A_[..., 1] = A_[..., 1] * (1 - nail) + (.44 + .12 * inner - .10 * moon - .30 * free) * nail + edge * .06; A_[..., 2] = A_[..., 2] * (1 - nail) + .20 * nail; C = C * (1 - .38 * edge); s = blur(nail, 4); X_ -= np.gradient(s, axis=1) * 5.5; Y_ += np.gradient(s, axis=0) * 5.5
        A_ = mended(A_, drawn); C = mended(C[..., None], drawn)[..., 0]
        for name, a in (("pigment", A_), ("relief", np.dstack([X_ * .5 + .5, Y_ * .5 + .5, C]))):
            cv2.imwrite(os.path.join(OUT, f"body_{age}_{name}.jpg"), np.round(np.clip(a, 0, 1) * 255).astype("u1")[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
        print(age, "done")


if __name__ == "__main__":
    main()
