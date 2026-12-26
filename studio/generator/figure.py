"""figure.py : grown women have the build and the cut of clothes of women. Once a file.

Measured against ANSUR II (means of thousands of people): necks, arms, waists and hips were right, but the chest of the women was 20 cm deep where 25 is usual, and their tops hung as a tube
although the body beneath has a waist. Here the chest gets its depth, as one soft form, and the women's cut of the tops follows the waist. Joints never move; children and men stay as they are."""
import os
import sys

import numpy as np

import pack
import paths

SHAPES = os.path.join(paths.PEOPLE, "library", "shapes")
# how much of its distance from the waist a top gives up in the women's cut: close ones more, coats less
WAIST = dict(tee=.60, tee_fitted=.50, tee_long=.60, tee_wide=.25, tank=.60, blouse=.60, shirt=.45, shirt_fitted=.50, shirt_short=.40, polo=.50, sweater=.42, hoodie=.25, denim_jacket=.30, blazer=.40, blazer_fitted=.50, coat=.25, jersey=.35, track_jacket=.35, dress_long=.60, dress_office=.50, dress_summer=.55)


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def shape(ref):
    f = os.path.join(SHAPES, "shape_%02d.people" % ref); h, a = pack.read(f)
    if h.get("figure"):
        return
    a = {k: np.array(v) for k, v in a.items()}; P = a["points"].astype(float); J = a["joints"].astype(float); grown = h["age"] != "child"; woman = h["sex"] == "f"; tall = J[11, 1] / 1.476; was = P.copy()
    if not grown or not woman:
        return
    x, y, z = P.T; s = np.abs(x); low = J[26]
    P[:, 1] -= .010 * tall * np.exp(-((s - .082 * tall) / .034) ** 2) * step(low[1] - .10, low[1] - .03, y) * step(low[1] + .06, low[1] + .015, y)  # the slope from neck to shoulder falls sooner
    # the front of a grown woman's chest, one soft form as cloth lies over it
    x, y, z = P.T; c = J[27, 1] + (J[51, 1] - J[27, 1]) * (.735 if h["age"] != "elder" else .70); k = dict(young=.034, elder=.036).get(h["age"], .040)
    up = np.where(y > c, .088, .058) * tall; form = np.exp(-((np.abs(x) - .062 * tall) / (.060 * tall)) ** 2); form = np.where(np.abs(x) < .062 * tall, np.maximum(form, .80), form); P[:, 2] += k * form * np.exp(-((y - c) / up) ** 2) * step(.02, .07, z - J[42, 2]) * step(.19 * tall, .13 * tall, np.abs(x))
    a["points"] = P.astype("f4"); h.pop("arrays"); h["figure"] = True; pack.write(f, a, **h); print("shape", ref, h["sex"], h["age"], "moved up to %.1f mm" % (np.linalg.norm(P - was, axis=1).max() * 1000))


def cut(name):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f)
    if h.get("figure") or "fit_f" not in a:
        return
    import compose
    a = {k: np.array(v) for k, v in a.items()}; b = compose.Body(compose.cast()[0]["appearance"]); J = b.joints; P = np.asarray(compose.garment_points(a, h, "f", b.p)); F = a["fit_f"].astype(float); W = a["shares"] / a["shares"].sum(1, keepdims=True); arm = np.where(np.isin(a["bones"], [18, 19, 9, 10, 51, 52]), W, 0).sum(1)
    y = P[:, 1] - J[27, 1]; w = np.exp(-((y - .185) / np.where(y > .185, .085, .105)) ** 2) * (1 - step(.15, .5, arm)); give = WAIST[name] * w
    # towards the middle of the trunk, not towards the nearest point: folds keep their depth against each other
    out = P[:, [0, 2]] - (P[:, [0, 2]] - F[:, [0, 2]] * h["step"]); a["fit_f"][:, 0] = np.round(F[:, 0] * (1 - give)); a["fit_f"][:, 2] = np.round(F[:, 2] * (1 - give)); h.pop("arrays"); h["figure"] = True; pack.write(f, a, **h); print("cut", name, "up to %.1f mm nearer" % (np.linalg.norm(out * give[:, None], axis=1).max() * 1000))


if __name__ == "__main__":
    for ref in range(16):
        shape(ref)
    for name in WAIST:
        if os.path.exists(os.path.join(paths.PEOPLE, "outfits", name + ".people")):
            cut(name)
