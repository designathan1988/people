"""What each body adds to every movement: fuller people let their arms hang a little farther out, old people stoop and stand with their knees a little bent, hands lie on the thighs one has.

The clips are one for each sex and age; these numbers stand in the heads of the shape files (`arms` and `stoop` in degrees, `lap` in metres: how much higher the hands lie on who sits; loose trousers add to it, see LOFT). `lived` is the formula, the same as Person.own of the page and
PeopleMotion.lived of the game. Usage: python3 ways.py (after build_core.py, women.py and builds.py, which make the shapes anew)"""
import os

import numpy as np

import pack
import paths
import posture
import retarget as r

ARMS = {1: 2, 2: 4, 5: 2, 7: 4, 8: 2, 9: 6, 10: 6, 11: 2, 12: 5, 13: 5, 15: 2}; STOOP = {5: 7, 13: 7}; LAP = {4: .006, 7: .013, 11: -.025, 12: -.028, 13: -.030, 15: .006}; I = r.I; times = posture.times
SITS = ("sitDown", "sitIdle", "standUp", "chairSit", "carRide", "carRearRide", "cabRide")


# how much higher than on close trousers hands lie on loose ones (metres, on a grown-up); the hands of women were laid on slim jeans, those of the others on straight ones
LOFT = dict(trousers_wide=.017, shorts=.012, shorts_sport=.014, skirt_midi=.045, skirt_flared=.045, skirt_pencil=.045, dress_summer=.045, dress_long=.045, dress_office=.045);  LOFT_F = dict(LOFT, jeans=.010, trousers=.010, joggers=.012)


def lies(lap, bottom, sex, age, J):
    """How much higher the hands of this body lie in these trousers."""
    return lap + (LOFT_F if sex == "f" and age != "child" else LOFT).get(bottom, 0) * J[I["pelvis"], 1] / .95


def shape(body):
    return os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % body)


def ramp(x, a, b):
    k = np.clip((x - a) / (b - a), 0, 1); return k * k * (3 - 2 * k)


def about(axis, deg):
    h = np.radians(np.asarray(deg, float)) / 2; q = np.zeros(h.shape + (4,)); q[..., axis] = np.sin(h); q[..., 3] = np.cos(h); return q


def lived(name, q, hip, J, arms=0.0, stoop=0.0, lap=0.0):
    """Local turns (frames, 53, 4) and hips of a clip on such a body."""
    q, hip = q.copy(), hip.copy(); n = len(q)
    if lap and name in SITS:
        for c in "lr":  # the forearm rises from the elbow, the hand stays as it lies
            u, f, h = (I[b + c] for b in ("upperarm_", "forearm_", "hand_")); k = ramp(np.degrees(2 * np.arccos(np.minimum(np.abs(q[:, I["calf_" + c], 3]), 1))), 35, 60); was = q[:, f].copy(); q[:, f] = times(times(times(posture.back(q[:, u]), about(0, -np.degrees(lap / np.linalg.norm(J[h] - J[f])) * k)), q[:, u]), was); q[:, h] = times(times(posture.back(q[:, f]), was), q[:, h])
    if arms:
        for c, sg in (("l", 1), ("r", -1)):  # as long as an arm hangs; one that does something stays where it is
            up, fo, ha = (I[b + c] for b in ("upperarm_", "forearm_", "hand_")); u = q[:, up].copy(); down = lambda t, a, b: -posture.turned(t, r.unit(J[b] - J[a]))[:, 1]; k = ramp(down(u, up, fo), .75, .93) * ramp(down(times(u, q[:, fo]), fo, ha), .55, .85); a = sg * arms * k
            q[:, fo] = times(times(times(posture.back(u), about(2, -a / 2)), u), q[:, fo]); q[:, up] = times(about(2, a), u)
    if stoop and not name.startswith(("car", "cab", "moto", "bike")):  # hands on a wheel stay there
        add = lambda b, deg: q.__setitem__((slice(None), I[b]), times(about(0, np.broadcast_to(deg, n)), q[:, I[b]]))
        for b, part in (("spine_02", .45), ("spine_03", .55), ("clavicle_l", -1), ("clavicle_r", -1), ("neck", .3), ("head", -1.3)):
            add(b, stoop * part)
        drop = np.zeros(n)
        for c in "lr":
            flex = np.degrees(2 * np.arccos(np.minimum(np.abs(q[:, I["calf_" + c], 3]), 1))); f = .6 * stoop * (1 - ramp(flex, 18, 48)); add("thigh_" + c, -f); add("calf_" + c, 2 * f); add("foot_" + c, -f)
            leg = np.linalg.norm(J[I["calf_" + c]] - J[I["thigh_" + c]]) + np.linalg.norm(J[I["foot_" + c]] - J[I["calf_" + c]]); drop = np.maximum(drop, leg * (1 - np.cos(np.radians(f))))
        hip[:, 1] -= drop
    return q, hip


if __name__ == "__main__":
    for body in range(16):
        h, a = pack.read(shape(body)); new = dict(arms=float(ARMS.get(body, 0)), stoop=float(STOOP.get(body, 0)), lap=float(LAP.get(body, 0)))
        if {k: h.get(k) for k in new} != new:
            h.pop("arrays"); pack.write(shape(body) + ".new", a, **dict(h, **new)); os.replace(shape(body) + ".new", shape(body)); print("shape %02d" % body, new)
