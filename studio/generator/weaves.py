"""Small tiles of real cloth, seen close: relief (x, y), shade, and how much the threads shine. One picture of 512 points a weave; the size of each tile in metres is in weaves.json.

Cloth with a face of its own (jersey, denim, sweater, sweatshirt, leather, crepe) is scanned. Regular thread work whose size matters (poplin, suiting, pique, tricot, sports mesh)
is drawn thread by thread at its true gauge: scans of it held streaks and a faded band where their edges met."""
import json
import os

import cv2
import numpy as np

import paths

S = 512
Y, X = np.mgrid[0:S, 0:S] / S


def noise(fy, fx, seed, octaves=3):
    """Soft noise that closes on itself, -.5 to .5; more across than along when fy and fx differ."""
    r = np.random.default_rng(seed); out = np.zeros((S, S)); a = 1.0
    for o in range(octaves):
        h, w = min(fy * 2 ** o, S), min(fx * 2 ** o, S); g = np.pad(r.random((h, w)), 2, "wrap"); v = cv2.resize(g, None, fx=S / w, fy=S / h, interpolation=cv2.INTER_CUBIC); y, x = round(2 * S / h), round(2 * S / w); out += a * (v[y:y + S, x:x + S] - .5); a *= .5
    return out


def threads(n, seed, uneven=.12):
    """What makes one thread unlike the next: a number for each, and slow changes along it."""
    return np.random.default_rng(seed).normal(0, uneven, n)


def poplin():
    """Plain weave, 42 warp and 28 weft threads a centimetre."""
    nx, ny = 84, 56; u, v = X * nx, Y * ny; i, j = u.astype(int), v.astype(int); a, b = np.sqrt(1 - (2 * (u % 1) - 1) ** 2 * .96), np.sqrt(1 - (2 * (v % 1) - 1) ** 2 * .96); up = np.cos(np.pi * (i + v)) * 1.0; w = 1 / (1 + np.exp(-9 * np.cos(np.pi * (np.floor(u) + v - .5)) * 1.0)); del up
    h = w * (a * .9 + .25 * np.cos(np.pi * (i + v - .5))) + (1 - w) * (b * .8 - .25 * np.cos(np.pi * (i + v - .5))); shade = 1 + .10 * (h - h.mean()) + .05 * (w * threads(nx, 1, .5)[i] + (1 - w) * threads(ny, 2, .5)[j]) + .04 * noise(64, 64, 3)
    return h, shade, .020, .10


def suiting():
    """Fine two-and-two twill of melange yarn, 30 threads a centimetre; the ribs climb at 60 degrees."""
    n = 88; u, v = X * n, Y * 64; p = (u + v) / 4 % 1; warp = 1 / (1 + np.exp(-14 * (np.abs(p - .5) * 2 - .5))); a = np.sqrt(1 - (2 * (u % 1) - 1) ** 2 * .9); b = np.sqrt(1 - (2 * (v % 1) - 1) ** 2 * .9)
    h = warp * (a + .5 * np.cos(2 * np.pi * p)) + (1 - warp) * (b * .7) + .35 * noise(128, 40, 5); fibre = noise(20, 200, 6, 2) * (1 - warp) + noise(200, 20, 7, 2) * warp
    return h, 1 + .16 * (h - h.mean()) + .34 * fibre + .10 * noise(90, 90, 8, 2), .030, .11


def tricot():
    """Warp-knitted sports cloth: 40 fine wales in two centimetres, V beside V; to the eye it is smooth."""
    nx, ny = 40, 60; u, v = X * nx, Y * ny; s = np.abs(u % 1 - .5) * 2; w = (v + .9 * s) % 1; h = np.sin(w * np.pi) ** .6 * np.sin(np.clip(s, 0, 1) * np.pi) ** .55
    return h, 1 + .12 * (h - h.mean()) + .05 * noise(50, 90, 9), .020, .055


def pique():
    """Raised cells of a polo shirt in staggered rows, 1.3 by 1.1 mm, each of a few loops."""
    nx, ny = 14, 16; u, v = X * nx, Y * ny; u = u + .5 * (v.astype(int) % 2); a, b = (u % 1 - .5) * 2, (v % 1 - .5) * 2; cell = np.clip(1.12 - (np.abs(a) ** 2.2 + np.abs(b) ** 2.2), 0, None) ** .55; w = (Y * ny * 4 + .7 * np.abs((X * nx * 4) % 1 - .5) * 2) % 1; loop = np.sin(w * np.pi) ** .8 * np.sin(np.abs((X * nx * 4) % 1 - .5) * 2 * np.pi) ** .6
    h = cell * 2.6 + .42 * loop; return h, 1 + .13 * (h - h.mean()) + .05 * noise(60, 60, 10), .0182, .20


def mesh():
    """Sports mesh: small round openings in staggered rows, three millimetres apart, in fine knit."""
    nx, ny = 8, 10; u, v = X * nx, Y * ny; u = u + .5 * (v.astype(int) % 2); a, b = (u % 1 - .5) * 2, (v % 1 - .5) * 2; r = np.hypot(a * 1.0, b * .86); hole = 1 / (1 + np.exp((r - .47) * 16)); w = (Y * 80 + .8 * np.abs((X * 56) % 1 - .5) * 2) % 1; loop = np.sin(w * np.pi) ** .7 * np.sin(np.abs((X * 56) % 1 - .5) * 2 * np.pi) ** .6
    h = -3.2 * hole + .9 * np.exp(-((r - .62) / .16) ** 2) + .34 * loop * (1 - hole); return h, 1 - .42 * hole + .06 * (loop - .5) * (1 - hole) + .04 * noise(60, 60, 11), .024, .17


DRAWN = dict(poplin=poplin, wool=suiting, tricot=tricot, pique=pique, mesh=mesh)
# Scanned cloth, seen straight from above: file, millimetres across the picture, how much its relief and its shade count.
# Free and without conditions (CC0): polyhaven.com
SCANS = {"jersey": ("cotton_jersey", 263.6, 1.0, 1.0), "denim": ("denim_fabric_03", 271.4, 1.0, .9), "knit": ("knitted_fleece", 266.4, 1.25, .9), "satin": ("crepe_satin", 263.2, .7, .8), "fleece": ("jogging_melange", 273.5, 1.0, .9), "leather": ("leather_white", 300.0, .45, .8)}
# How much light the threads mirror, from sweatshirt to leather: the fourth channel, read by CLOTH_F and people_cloth.gdshader
SHINE = dict(fleece=.02, knit=.05, jersey=.12, denim=.16, pique=.18, mesh=.27, poplin=.30, wool=.40, tricot=.30, satin=.86, leather=1.0)


def drawn(name):
    h, shade, metres, strong = DRAWN[name](); x, y = np.roll(h, -1, 1) - np.roll(h, 1, 1), np.roll(h, -1, 0) - np.roll(h, 1, 0); k = strong / np.hypot(x, y).std(); x, y = np.tanh(-x * k * .8) / .8, np.tanh(y * k * .8) / .8
    return np.dstack([shade / shade.mean() * .5, y * .5 + .5, x * .5 + .5]), metres


def seamless(a, name, m=20):
    """A tile whose edges meet thread on thread: the size near 512 points at which the scan repeats itself best, then a short passage."""
    g = a.mean(-1); g = g - g.mean(); best = []
    for ax in (0, 1):
        q = g if ax == 0 else g.T; q = q - cv2.GaussianBlur(q, (0, 0), 6); strip = q[40:40 + 3 * m, 40:440]; c = [float((strip * q[40 + p:40 + p + 3 * m, 40 + d:440 + d]).mean()) for p in range(440, 580) for d in (0,)]; best.append(440 + int(np.argmax(c)))
    P, Q = best; t = np.linspace(0, 1, m); t = t * t * (3 - 2 * t); b = a[40:40 + P + m, 40:40 + Q + m].copy(); keep = 1 / np.sqrt(t ** 2 + (1 - t) ** 2)  # two unlike pieces lose relief when mixed: given back
    mid = np.array([.5, .5, .5]); mix = lambda u, v, w, k: mid + ((u - mid) * w + (v - mid) * (1 - w)) * k
    b[:, :m] = mix(b[:, :m], b[:, Q:Q + m], t[None, :, None], keep[None, :, None]); b = b[:, :Q]; b[:m] = mix(b[:m], b[P:P + m], t[:, None, None], keep[:, None, None]); b = b[:P]; print("  ", name, "repeats after", P, Q)
    return cv2.resize(np.pad(b, ((8, 8), (8, 8), (0, 0)), "wrap"), None, fx=S / Q, fy=S / P, interpolation=cv2.INTER_CUBIC)[round(8 * S / P):round(8 * S / P) + S, round(8 * S / Q):round(8 * S / Q) + S], (P + Q) / 2


def scanned(folder, name):
    f, across, relief, shade = SCANS[name]; get = lambda q: cv2.imread(os.path.join(folder, f + q)).astype("f4") / 255
    n, d = get("_nor_gl.jpg") * 2 - 1, get("_Diffuse.jpg"); size = n.shape[1]; part = slice(160, 160 + 720); lum = (np.where(d <= .04045, d / 12.92, ((d + .055) / 1.055) ** 2.4)).mean(-1); lum = lum / (cv2.GaussianBlur(lum, (0, 0), 24) + 1e-4)
    x, y = [q - cv2.GaussianBlur(q, (0, 0), 24) for q in (n[..., 2], n[..., 1])]; strong = relief * float(np.clip(.16 / max(np.hypot(x, y)[part, part].std(), .01), 1, 3)); shade *= float(np.clip(.15 / max(lum[part, part].std(), .01), 1, 2.2))
    a, points = seamless(np.dstack([np.clip(1 + (lum - 1) * shade, .3, 1.8) * .5, y * strong * .5 + .5, x * strong * .5 + .5])[part, part], name); return a, round(across * .001 * points / size, 4)


if __name__ == "__main__":
    out = os.path.join(paths.PEOPLE, "outfits", "weaves"); os.makedirs(out, exist_ok=True)
    book, folder = {}, os.environ.get("SCANNED_CLOTH", "/home/user/dl/real/fabric")
    for k in sorted([*DRAWN, *SCANS]):
        a, book[k] = drawn(k) if k in DRAWN else scanned(folder, k); img = np.round(np.clip(np.dstack([np.round(a * 64) / 64, np.full((S, S), SHINE[k])]), 0, 1) * 255).astype("u1")  # in sixty-four steps, which nobody sees and which halves the file
        f = os.path.join(out, k + ".png"); cv2.imwrite(f, img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        print(k, book[k], "relief", (img[..., 1:3].astype(float).std() / 127.5).round(3), "shade", (img[..., 0].astype(float).std() / 127.5).round(3), os.path.getsize(f))
    json.dump(book, open(os.path.join(out, "weaves.json"), "w"), indent=1)
