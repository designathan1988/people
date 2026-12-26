"""The drawing of the eye, shared by every colour, out of a photographed one: r fibres of the iris, g the light ring round the pupil and the crypts, b veins of the white.
The picture covers 3.2 cm of the eye seen from the front. Source: the free head of 3D Scan Store (personal use, see people/people.json)."""
import os

import cv2
import numpy as np

import paths

SIZE = 2048
PHOTO = os.path.join(paths.CACHE, "free", "scanstore", "x", "Textures", "JPG", "Eyes", "Eyes_Balls_Diffuse.jpg")
MIDDLE, IRIS = (2052, 2063), 466  # in the photograph's points


def blur(a, s):
    return cv2.GaussianBlur(a.astype("f4"), (0, 0), s)


def main():
    a = cv2.imread(PHOTO)[..., ::-1].astype("f4") / 255; k = IRIS / (.60 / 3.2 * SIZE)
    a = cv2.warpAffine(a, np.array([[k, 0, MIDDLE[0] - k * SIZE / 2], [0, k, MIDDLE[1] - k * SIZE / 2]], "f4"), (SIZE, SIZE), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    y, x = np.mgrid[:SIZE, :SIZE]; ex, ey = (x + .5) / SIZE * 3.2 - 1.6, 1.6 - (y + .5) / SIZE * 3.2; r = np.hypot(ex, ey) / .60; light = a @ np.array([.4, .45, .15], "f4")
    # the iris: every ring brought to the same light, so that only its fibres and crypts are left
    ring = np.clip((r * 200).astype(int), 0, 199); inside = r < 1.02; count = np.bincount(ring[inside], minlength=200) + 1e-6
    mean = np.bincount(ring[inside], light[inside], 200) / count; mean = np.convolve(np.pad(mean, 6, "edge"), np.ones(13) / 13, "valid"); flat = light / np.maximum(np.interp(r * 200, np.arange(200) + .5, mean), .02)
    spread = np.sqrt(np.bincount(ring[inside], ((flat - 1) ** 2)[inside], 200) / count); spread = np.interp(r * 200, np.arange(200) + .5, np.convolve(np.pad(spread, 10, "edge"), np.ones(21) / 21, "valid"))
    fibre = np.clip(.46 + .21 * (flat - 1) / np.maximum(spread, .03), 0, 1)
    edge = np.clip((.93 - r) / .16, 0, 1) * np.clip((r - .345) / .04, 0, 1); fibre = .46 + (fibre - .46) * edge
    near = np.exp(-((r - .50) / .13) ** 2); crypt = np.clip(1 - blur(flat, 3) , 0, .5) * 2
    g = np.clip(.52 + .42 * near * (.55 + .9 * fibre) - .75 * crypt * edge, 0, 1)
    # the white: what is redder than the place around it, and the places that are red as a whole
    red = a[..., 0] / np.maximum((a[..., 1] + a[..., 2]) / 2, .05); fine = np.clip((red - blur(np.where(r < 1.15, 1.03, red), 26)) * 2.6, 0, 1); wide = np.clip((blur(red, 30) - 1.06) * .9, 0, .45); vein = np.clip(fine + wide * .6, 0, 1) * np.clip((r - 1.15) / .25, 0, 1)
    v = np.clip((r - 1.0) / .06, 0, 1); R = fibre * (1 - v) + .5 * v; Gc = g * (1 - v) + .5 * v
    out = np.stack([R, Gc, vein], 2); os.makedirs(os.path.join(paths.PEOPLE, "skins"), exist_ok=True)
    cv2.imwrite(os.path.join(paths.PEOPLE, "skins", "eye_map.png"), np.round(np.clip(out, 0, 1)[..., ::-1] * 255).astype("u1"))


if __name__ == "__main__":
    main()
