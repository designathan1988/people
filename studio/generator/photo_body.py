"""Lays photographed skin over the painted body: colour, creases of the joints, tendons and nails of the hands, the grain of arms and legs.

The photographs are the free skins of the MakeHuman community, whose drawing our body shares, so every point has its place already. As in scan_skin.py
colour is told as melanin and blood against the person's own tone, so one photograph serves every tone. Only what the painted body already shows is touched:
the parts that are always clothed stay empty. Run after paint_skin.py body_young body_old.
Usage: python3 photo_body.py"""
import os
import shutil

import cv2
import numpy as np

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


def main():
    os.makedirs(KEEP, exist_ok=True); pic = {}
    for age in ("young", "old"):
        for k in ("pigment", "relief"):
            kept = os.path.join(KEEP, f"body_{age}_{k}.jpg")
            if not os.path.exists(kept):
                shutil.copy(os.path.join(OUT, f"body_{age}_{k}.jpg"), kept)
            pic[age, k] = cv2.imread(kept)[..., ::-1].astype("f4") / 255
    back = pic["young", "pigment"][SIZE - 20, SIZE - 20]; drawn = (np.abs(pic["young", "pigment"] - back).max(-1) > .02).astype("u1"); drawn = cv2.morphologyEx(drawn, cv2.MORPH_CLOSE, np.ones((15, 15), "u1")).astype("f4")
    small = cv2.resize(drawn, (2048, 2048), interpolation=cv2.INTER_AREA); up = lambda a: cv2.resize(a.astype("f4"), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC); yy, xx = np.mgrid[0:2048, 0:2048] / 1932 * (1932 / 2048)
    hands = ((yy > .795) & (xx > .355) & (xx < .772) & ~((yy < .868) & (xx > .545) & (xx < .57) & (yy < .855))).astype("f4") * small
    # the neck joins the face, which has its own photograph: ours fades in below the collar
    throat = 1 - step(.30, .14, yy) * step(.17, .23, xx) * step(.59, .53, xx)
    # the strips between the hands and the shins do not belong to them
    nails = cv2.imread(os.path.join(paths.STUDIO, "assets", "nails.png"), 0); nail = cv2.resize(nails, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC).astype("f4") / 255; nail = step(.30, .55, nail)
    # relief photographed on a hand: tendons, knuckles, creases
    n = cv2.imread(os.path.join(M, "Aksel_Skin_NRM.png")).astype("f4") / 127.5 - 1; nx, ny = n[..., 2], n[..., 1]; h = slice(1650, 2030), slice(760, 1560); curl = lambda s: np.abs(np.gradient(nx[h], axis=0) - s * np.gradient(ny[h], axis=1)).mean(); down = 1 if curl(1) < curl(-1) else -1; print("green points", "down" if down > 0 else "up")
    nx, ny = own_part(nx, small, 40), own_part(ny * down, small, 40)
    for age, photos in (("young", YOUNG), ("old", OLD)):
        old = age == "old"; mel, blood = np.zeros((2048, 2048), "f4"), np.zeros((2048, 2048), "f4")
        for f in photos:
            m, b = humours(f); mid = np.median(m[hands > .5]); mel += own_part(m, small, 34) / max(mid, .25) / len(photos); blood += own_part(b, small, 34) / len(photos)
        on = blur(cv2.dilate(small, np.ones((9, 9))), 2) * throat; hand = blur(hands, 6); P, R = pic[age, "pigment"], pic[age, "relief"]
        gain = 1.0; m_, b_ = up(np.clip(mel * gain * (1.15 if old else 1), -.45, .7) * on), up(np.clip(blood * gain * (1.2 if old else 1), -.5, .8) * on)
        lum = up(np.clip(own_part(mel + .5 * blood, small, 6) * 1.2 * on, -.3, .4)); C = R[..., 2] * np.clip(1 - np.maximum(lum, 0) * (1.4 if old else .9), .45, 1)
        A_ = P.copy(); A_[..., 0] = np.clip(P[..., 0] + m_ * .5 * (1 - nail), 0, 1); A_[..., 1] = np.clip(P[..., 1] + b_ / 3 * (1 - nail), 0, 1); A_[..., 2] = np.clip(P[..., 2] + up(on * hand) * .02, 0, 1)
        g = (.55 + (1.25 if old else .55) * hand) * on; X_, Y_ = R[..., 0] * 2 - 1 + up(nx * g) * (1 - .8 * nail), R[..., 1] * 2 - 1 - up(ny * g) * (1 - .8 * nail)
        # nails: a smooth plate that catches the light, pale at its moon and free edge, set in a fold of skin
        edge = np.clip(blur(nail, 5) * (1 - nail) * 3.2, 0, 1); inner = blur(nail, 7) * nail; A_[..., 0] = A_[..., 0] * (1 - nail) + .17 * nail; A_[..., 1] = A_[..., 1] * (1 - nail) + (.40 + .10 * inner) * nail + edge * .06; A_[..., 2] = A_[..., 2] * (1 - nail) + .20 * nail; C = C * (1 - .38 * edge); s = blur(nail, 4); X_ -= np.gradient(s, axis=1) * 5.5; Y_ += np.gradient(s, axis=0) * 5.5
        for name, a in (("pigment", A_), ("relief", np.dstack([X_ * .5 + .5, Y_ * .5 + .5, C]))):
            cv2.imwrite(os.path.join(OUT, f"body_{age}_{name}.jpg"), np.round(np.clip(a, 0, 1) * 255).astype("u1")[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
        print(age, "done")


if __name__ == "__main__":
    main()
