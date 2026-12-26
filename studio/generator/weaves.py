"""Small tiles of real cloth, seen close: relief (x, y), shade. One picture of 256 points a weave; the size of each tile in metres is in weaves.json."""
import json
import os

import cv2
import numpy as np

import paths

N = 256
Y, X = np.mgrid[0:N, 0:N] / N
R = np.random.default_rng(5)
TAU = 2 * np.pi


def noise(freq, seed=0, octaves=3):
    r = np.random.default_rng(seed); out = np.zeros((N, N)); a = 1
    for o in range(octaves):
        f = freq * 2 ** o
        g = r.random((f, f)); g = np.pad(g, ((1, 2), (1, 2)), "wrap")
        u = (np.arange(N) / N * f); i = u.astype(int); k = u - i; k = k * k * (3 - 2 * k)
        a0 = g[1:-1][i][:, 1:-1][:, i] if False else None
        G = lambda y, x: g[(i + y)[:, None] + 1, (i + x)[None] + 1]
        v = (G(0, 0) * (1 - k) + G(0, 1) * k) * (1 - k)[:, None] + (G(1, 0) * (1 - k) + G(1, 1) * k) * k[:, None]
        out += a * (v - .5); a *= .5; del a0
    return out


def plain(n, thread=.5):
    u, v = X * n, Y * n
    over = ((np.floor(u) + np.floor(v)) % 2) == 0
    a = np.sqrt(np.maximum(1 - ((u % 1) * 2 - 1) ** 2, 0)); b = np.sqrt(np.maximum(1 - ((v % 1) * 2 - 1) ** 2, 0))
    bow = np.cos(((v % 1) - .5) * np.pi), np.cos(((u % 1) - .5) * np.pi)
    return np.where(over, a * (.5 + .5 * bow[0]), b * (.5 + .5 * bow[1])) + thread * noise(32, 2) * .3


def twill(n, slope=1, depth=1.0):
    u, v = X * n, Y * n
    d = (u + slope * v / 1.0) % 1
    ridge = np.sin(d * np.pi) ** .7
    thread = np.abs(np.sin((u - slope * v) * np.pi * 1.0)) ** .5
    return depth * ridge * (.7 + .3 * thread) + .35 * noise(64, 3, 2)


def knit(nx, ny, v_=.55):
    u, v = X * nx, Y * ny
    s = np.abs((u % 1) - .5) * 2
    w = (v + s * v_) % 1
    return np.sin(w * np.pi) ** .8 * np.sin(np.clip(1 - np.abs(s - .5) * 2, 0, 1) * np.pi / 2) ** .7 + .25 * noise(48, 4)


WEAVES = {
    # name: (height, metres of the tile, millimetres of relief, strength of the shade)
    "jersey": (knit(14, 18), .013, .10, .22),
    "poplin": (plain(26), .011, .05, .14),
    "denim": (twill(16, 1, 1.0) + .25 * noise(8, 9), .015, .13, .42),
    "wool": (twill(12, 1, .6) + .9 * noise(24, 6, 3), .018, .12, .30),
    "knit": (knit(6, 8, .7), .028, .55, .36),
    "satin": (.3 * twill(30, -1, .6) + .2 * noise(64, 8, 2), .010, .02, .06),
    "fleece": (.35 * knit(12, 16) + 1.1 * noise(20, 11, 4), .020, .12, .22),
    "mesh": (1 - np.exp(-(((X * 12 + .5 * (np.floor(Y * 14) % 2)) % 1 - .5) ** 2 + ((Y * 14) % 1 - .5) ** 2) * 14), .016, .14, .35),
    "pique": (np.maximum(np.cos((X + Y) * TAU * 7), np.cos((X - Y) * TAU * 7)) * .5 + .5 + .2 * noise(48, 12), .014, .16, .28),
    "leather": (noise(10, 13, 5) * 1.5 - np.abs(noise(14, 14, 3)) * 1.2, .05, .22, .16),
}

# Scanned cloth, seen straight from above: file, millimetres across the picture, how much of it is taken, how much its relief and its shade count.
# Free and without conditions (CC0): polyhaven.com and, for the sports mesh, ambientcg.com (Fabric070).
SCANS = {
    "jersey": ("cotton_jersey", 263.6, 1.0, 1.0, 1.0), "poplin": ("stretch_poplin", 291.0, 1.0, .8, 1.0), "denim": ("denim_fabric_03", 271.4, 1.0, 1.0, .75), "wool": ("terlenka", 265.7, 1.0, 1.0, 1.0),
    "knit": ("knitted_fleece", 266.4, 1.0, 1.25, .9), "satin": ("crepe_satin", 263.2, 1.0, .7, .8), "fleece": ("jogging_melange", 273.5, 1.0, 1.0, .9), "mesh": ("f70/Fabric070_2K-JPG", 200.0, 1.0, 1.0, .9),
    "pique": ("waffle_pique_cotton", 280.8 * .30, 1.0, .8, .8), "leather": ("leather_white", 300.0, 1.0, .8, .8)}
S = 512


def seamless(a, m=96):
    """The left and upper margins pass into what lies beyond the right and lower ones."""
    t = np.linspace(0, 1, m)[:, None, None]; t = t * t * (3 - 2 * t); b = a[:, :S].copy(); b[:, :m] = a[:, S:S + m] * (1 - t.transpose(1, 0, 2)) + a[:, :m] * t.transpose(1, 0, 2); c = b[:S].copy(); c[:m] = b[S:S + m] * (1 - t) + b[:m] * t; return c


def scanned(folder, name):
    f, across, _, relief, shade = SCANS[name]; get = lambda *k: next(cv2.imread(os.path.join(folder, f + q)) for q in k if os.path.exists(os.path.join(folder, f + q))).astype("f4") / 255
    n, d = get("_nor_gl.jpg", "_NormalGL.jpg") * 2 - 1, get("_Diffuse.jpg", "_Color.jpg"); size = n.shape[1]; part = slice(200, 200 + S + 96); lum = (np.where(d <= .04045, d / 12.92, ((d + .055) / 1.055) ** 2.4)).mean(-1); lum = lum / (cv2.GaussianBlur(lum, (0, 0), 24) + 1e-4)
    x, y = [q - cv2.GaussianBlur(q, (0, 0), 24) for q in (n[..., 2], n[..., 1])]; strong = relief * float(np.clip(.16 / max(np.hypot(x, y)[part, part].std(), .01), 1, 3)); shade *= float(np.clip(.15 / max(lum[part, part].std(), .01), 1, 2.2)); a = seamless(np.dstack([np.clip(1 + (lum - 1) * shade, .3, 1.8) * .5, y * strong * .5 + .5, x * strong * .5 + .5])[part, part]); return np.round(np.clip(a, 0, 1) * 255).astype("u1"), round(across * .001 * S / size, 4)


if __name__ == "__main__":
    out = os.path.join(paths.PEOPLE, "outfits", "weaves"); os.makedirs(out, exist_ok=True)
    book, folder = {}, os.environ.get("SCANNED_CLOTH", "/home/user/dl/real/fabric")
    for k in WEAVES:
        img, book[k] = scanned(folder, k); cv2.imwrite(os.path.join(out, k + ".png"), img, [cv2.IMWRITE_PNG_COMPRESSION, 9]); print(k, book[k], "relief", (img[..., 1:].astype(float).std() / 127.5).round(3), "shade", (img[..., 0].astype(float).std() / 127.5).round(3))
    json.dump(book, open(os.path.join(out, "weaves.json"), "w"), indent=1)
