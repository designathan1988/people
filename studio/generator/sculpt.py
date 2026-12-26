"""Moves a face by hand, on top of the scan's own modes: what tells a child, an elder or a family apart. Centimetres of the scan, both sides alike."""
import numpy as np

EYE = np.array([3.095, 3.62, 8.1])


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def sculpt(p, **k):
    """The moves of points p. Every number is 0 (or absent) for no change; about 1 is as strong as people get."""
    known = set("eye_size nose_small nose_wide nose_hump nose_droop nose_bridge jaw_wide jaw_square lower_short lower_long chin_out chin_point cheek_full cheek_bone cheek_hollow brow_ridge brow_tilt brow_low lid_fold lip_full mouth_wide forehead_round "
                "sag bag ears face_narrow jaw_line".split())
    assert set(k) <= known, set(k) - known
    g = lambda n: float(k.get(n, 0)); q = p.astype(float).copy(); start = q.copy(); s = np.sign(q[:, 0]); s[s == 0] = 1; q[:, 0] = np.abs(q[:, 0])
    x, y, z = q.T; d = np.zeros_like(q); f = step(2, 7, z)

    def near(c, r):
        return np.exp(-(((q - np.array(c)) / np.array(r)) ** 2).sum(1))
    # the whole face
    neck = step(-15, -9, y)
    d[:, 0] -= x * .07 * g("face_narrow") * f * neck
    low = np.where(y < -1.5, np.maximum(y, -8.5) + 1.5, 0) * neck * step(-1, 5, z); d[:, 1] += low * (-.15 * g("lower_short") + .13 * g("lower_long"))
    side = step(-.5, -4.5, y) * neck * step(-3, 2, z) * step(2.5, 5.5, x); d[:, 0] += side * (.42 * g("jaw_wide") + .16 * g("jaw_square"))
    corner = near((6.0, -4.2, 3.4), (2.2, 2.4, 3.4)); d[:, 0] += corner * .20 * g("jaw_square"); d[:, 1] -= corner * .22 * g("jaw_square")
    # the edge of the jaw: from the lobe to the chin the skin turns in under the bone
    way = np.array([[7.1, -.6, .6], [6.75, -3.0, 1.9], [6.0, -5.0, 4.0], [4.3, -6.9, 7.2], [2.3, -8.0, 9.4], [0, -8.35, 10.0]]); way = np.stack([np.interp(np.linspace(0, 5, 60), np.arange(6), way[:, e]) for e in range(3)], 1)
    r2 = ((q[:, None] - way[None]) ** 2).sum(-1); far = np.sqrt(r2.min(1)); u = np.exp(-(r2 - r2.min(1, keepdims=True)) / .5); u /= u.sum(1, keepdims=True); off = q - u @ way; part = u @ np.linspace(0, 1, 60)  # the nearest stretch of the edge, not its nearest point: that made steps
    beneath = -off[:, 1] + .35 * np.maximum(-off[:, 2], 0); soft = step(0, .12, part) * step(1.0, .86, part) * .85 + .15
    hollow = step(-.5, 1.9, beneath) * step(4.6, 1.4, far) * soft; edge = np.exp(-(far / 1.3) ** 2) * soft; d[:, 0] -= hollow * .58 * g("jaw_line") * step(.6, 3.0, x); d[:, 1] += hollow * .42 * g("jaw_line"); d[:, 0] += edge * .10 * g("jaw_line"); d[:, 1] -= edge * .06 * g("jaw_line")
    chin = near((0, -6.8, 10.8), (2.1, 1.7, 2.6)); d[:, 2] += chin * .7 * g("chin_out"); d[:, 0] -= x * near((0, -6.8, 9.6), (3.8, 1.9, 4)) * .20 * g("chin_point"); d[:, 1] -= chin * .35 * g("chin_point")
    full = near((4.5, -.7, 8.4), (2.8, 2.9, 3.2)); d[:, 0] += full * .40 * (g("cheek_full") - .75 * g("cheek_hollow")); d[:, 2] += full * .42 * (g("cheek_full") - .75 * g("cheek_hollow"))
    bone = near((5.7, 1.3, 7.6), (1.9, 1.5, 2.6)); d[:, 0] += bone * .32 * g("cheek_bone"); d[:, 2] += bone * .30 * g("cheek_bone")
    d[:, 2] += near((0, 8.6, 9.8), (5.2, 2.8, 4)) * .60 * g("forehead_round")
    # brows
    ridge = near((2.9, 5.0, 10.2), (2.4, .95, 1.8)); d[:, 2] += ridge * .45 * g("brow_ridge"); line = near((3.3, 5.4, 9.8), (2.6, 1.0, 2.2))
    d[:, 1] += line * ((x - 3.2) * .22 * g("brow_tilt") - .42 * g("brow_low"))
    # nose
    nose = step(2.3, 1.5, x) * step(-2.4, -1.5, y) * step(5.0, 3.4, y) * step(10.0, 10.9, z + .12 * np.abs(y - 1)); ground = 11.25 - .16 * np.clip(y + 1.5, 0, 6); tall = np.maximum(z - ground, 0)
    d[:, 2] -= nose * tall * .34 * g("nose_small"); d[:, 0] -= nose * x * .16 * g("nose_small"); d[:, 1] += nose * (np.clip(y, -1.7, 4) - 3.4) * -.10 * g("nose_small")
    wing = near((1.2, -.35, 11.7), (1.1, 1.1, 1.6)); d[:, 0] += wing * .42 * g("nose_wide"); d[:, 2] -= near((0, .3, 13.), (1.3, 1.2, 1.4)) * .28 * g("nose_wide")
    d[:, 2] += near((0, 2.3, 11.9), (.95, 1.05, 1.6)) * .42 * g("nose_hump"); d[:, 2] += near((0, 3.0, 11.2), (1.0, 1.5, 1.6)) * .55 * g("nose_bridge"); d[:, 0] -= near((.6, 2.4, 11.2), (.7, 1.6, 1.2)) * .10 * g("nose_bridge")
    tip = near((0, .3, 13.), (1.5, 1.2, 1.7)); d[:, 1] -= tip * .50 * g("nose_droop"); d[:, 2] += tip * .16 * abs(g("nose_droop"))
    # mouth
    lips = near((0, -3.35, 11.2), (2.7, .95, 2.2)); d[:, 1] += lips * np.clip(y + 3.35, -.8, .8) * .55 * g("lip_full"); d[:, 2] += near((0, -3.35, 11.2), (1.9, .75, 1.6)) * .26 * g("lip_full"); d[:, 0] += near((0, -3.4, 10.6), (3.4, 1.4, 3)) * x * .13 * g("mouth_wide")
    # the fold over the eye, and what the years do
    fold = near((3.2, 4.72, 9.7), (1.9, .52, 1.3)); d[:, 1] -= fold * .30 * g("lid_fold"); d[:, 2] += fold * .26 * g("lid_fold")
    jowl = near((4.3, -5.0, 8.0), (2.0, 1.7, 2.8)); d[:, 1] -= jowl * .42 * g("sag"); d[:, 0] += jowl * .16 * g("sag"); d[:, 1] -= near((3.6, -1.2, 9.6), (1.9, 1.9, 2)) * .32 * g("sag"); d[:, 2] += near((3.0, -.9, 10.2), (1.0, 1.4, 1.5)) * .22 * g("sag")
    bag = near((3.2, 2.1, 9.7), (1.3, .5, 1.2)); d[:, 2] += bag * .24 * g("bag"); d[:, 1] -= bag * .10 * g("bag")
    ear = step(7.0, 8.0, x) * near((8.4, 1.0, -.6), (2.2, 3.6, 3.2)); d += ear[:, None] * (q - np.array([7.4, .9, .2])) * .24 * g("ears")
    # eyes last: ball, lids and lashes grow as one, in breadth and height: forwards the lid would stand out like a hump
    a = q + d; r = np.linalg.norm((a - EYE) / np.array([1.12, 1, 1.05]), axis=1); d += (a - EYE) * np.array([1, 1, .2]) * (step(3.6, 1.75, r) * .13 * g("eye_size"))[:, None]
    q += d; q[:, 0] *= s; return q - start
