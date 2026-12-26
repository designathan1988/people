"""Upright people: the recorded actors slouch, their heads hang forward. Every movement keeps its own motion; only its
lasting stoop is taken out of the trunk, the neck and the head. Arms, hips and legs keep their directions."""
import numpy as np

import mh

NAMES, PARENTS = mh.bone_names(), mh.bone_parents()
I = {n: k for k, n in enumerate(NAMES)}
ORDER = []
while len(ORDER) < len(PARENTS):
    ORDER += [b for b in range(len(PARENTS)) if b not in ORDER and (PARENTS[b] < 0 or PARENTS[b] in ORDER)]
# how much of a clip's lasting lean stays: hands that hold a wheel or a table must not leave it, so the trunk stays there
SEATED = ("carDrive", "carRide", "carRearRide", "cabDrive", "cabRide", "chairSit", "motoRide", "motoStop", "bikePedal", "bikeStop", "crouchDown", "crouchIdle", "crouchUp", "sitDown", "sitIdle", "standUp", "workTable", "dance", "walkInjured", "runInjured", "walkDrunk")
MOST = dict(workTable=20.0, walkInjured=13.0, runInjured=19.0, walkDrunk=15.0, bikeStop=6.0, motoStop=9.0)  # degrees these may lean forwards at most: some were recorded folded in two
LEAST = dict(carDrive=-14.0, carRide=-17.0, carRearRide=-17.0, cabDrive=-10.0, cabRide=-12.0, chairSit=-9.0)  # and these back: farther, the head would have to stand far before the shoulders
LEVEL = 6.5  # degrees the scan's head nods for its face to stand upright, read off its pictures: at zero it looks up and shows its nostrils
QUICK = {"run": 5.0, "walkFast": 3.0, "start": 2.5}
DOWN = ("phone", "read", "eatIdle", "workTable", "bag", "crouchDown", "crouchIdle", "crouchUp", "sitDown", "standUp", "knock", "drink", "headphones", "trolley")


def times(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0); bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def back(q):
    return q * [-1, -1, -1, 1]


def turned(q, v):
    v = np.broadcast_to(np.append(v, 0.0), q.shape); return times(times(q, v), back(q))[..., :3]


def world(r):
    w = np.empty_like(r)
    for b in ORDER:
        w[:, b] = r[:, b] if PARENTS[b] < 0 else times(w[:, PARENTS[b]], r[:, b])
    return w


def pitch(w, b, fw, axis):
    """Degrees a bone leans forward, seen from the side of the hips."""
    v = turned(w[:, b], axis); return np.degrees(np.arctan2((v * fw).sum(1), v[:, 1]))


def heading(w):
    f = turned(w[:, I["pelvis"]], [0, 0, 1.0]); f[:, 1] = 0; return f / np.linalg.norm(f, axis=1, keepdims=True)


def leans(r):
    w = world(r); f = heading(w); t, n, h = (pitch(w, I[k], f, [0, 1.0, 0]).mean() for k in ("spine_03", "neck", "head")); return t, n, h


def upright(name, r):
    """r: the turns of a clip (frames, 53, 4), each against its parent."""
    w = world(r); f = heading(w); side = np.cross([0, 1.0, 0], f); trunk, neck, head = leans(r)
    if name in SEATED:
        a = max(trunk - MOST.get(name, 90.0), 0.0) + min(trunk - LEAST.get(name, -90.0), 0.0)
    else:
        a = max(trunk - (QUICK.get(name, 1.8 if name.startswith("walk") else .3)), 0.0)
    left = trunk - a  # what remains of the trunk's lean
    down = name in DOWN
    n = max(neck - (left * .6 + (6.0 if down else 1.0)), 0.0)
    n = min(n, a + (9.0 if name not in SEATED else 12.0))
    if name in SEATED:
        n *= .8
        if neck < -8:
            n = neck + 8  # leaning back in a seat, the neck still carries the head upright
    if name in MOST:
        n = max(neck - (left * .75 + 5), 0.0)
    if name in LEAST:
        n = min(neck - (left * .45 - 2), 0.0)
    h = max(head - 32.0, 0.0) if name == "workTable" else 0.0 if down else head - LEVEL - np.clip(head - LEVEL, -2.0, 2.5)  # the gaze goes to the horizon, not to the pavement
    def by(deg):
        half = np.radians(deg) / 2; return np.concatenate([side * np.sin(half), np.full((len(side), 1), np.cos(half))], 1)
    out = w.copy()
    for bone, deg in (("spine_01", a * .4), ("spine_02", a * .75), ("spine_03", a), ("clavicle_l", a), ("clavicle_r", a), ("neck", n), ("head", h)):
        out[:, I[bone]] = times(by(-deg), w[:, I[bone]])
    if name == "runInjured":  # arms that hold the belly go with it
        for i, n_ in enumerate(NAMES):
            if n_.startswith(("upperarm", "forearm", "hand", "thumb", "index", "middle", "ring", "pinky")):
                out[:, i] = times(by(-a), w[:, i])
    new = r.copy()
    for b in ORDER:
        if PARENTS[b] >= 0:
            q = times(back(out[:, PARENTS[b]]), out[:, b]); new[:, b] = q * np.where((q * r[:, b]).sum(1, keepdims=True) < 0, -1, 1)
    return new, (a, n, h)


# ---- faults of the recordings
def power(q, k):
    """A share k of a turn."""
    q = q * np.where(q[..., 3:] < 0, -1, 1); v = q[..., :3]; s = np.linalg.norm(v, axis=-1, keepdims=True); a = np.arctan2(s, q[..., 3:]) * k
    return np.concatenate([v / np.maximum(s, 1e-9) * np.sin(a), np.cos(a)], -1)


def steps(r):
    return np.degrees(2 * np.arccos(np.clip(np.abs((r[1:] * r[:-1]).sum(-1)), 0, 1)))


def mended(name, r, p, loops):
    """Without frames that belong elsewhere, without the last frame that springs back to the first, without leaps."""
    r, p = r.copy(), p.copy(); n = len(r); said = []
    if not loops and n > 4 and steps(r)[-1].max() > 12:  # closed by mistake
        r[-1], p[-1] = r[-2], p[-2]; said.append("end")
    far = np.linalg.norm(np.diff(p, axis=0), axis=1); cut = np.flatnonzero(far > .25)
    if len(cut) == 2:  # a stretch from another place
        a, b = cut[0], cut[1] + 1; q = times(back(r[a]), r[b])
        for f in range(a + 1, b):
            k = (f - a) / (b - a); r[f] = times(r[a], power(q, k)); p[f] = p[a] + (p[b] - p[a]) * k
        said.append("%d frames" % (b - a - 1))
    reach = 7
    for _ in range(3):  # a leap is shared out among the frames around it
        s = steps(r); wide = np.pad(s, ((3, 3), (0, 0))); near = np.sort(np.stack([wide[i:i + len(s)] for i in (0, 1, 2, 4, 5, 6)]), 0)[3]
        leap = (s > 9) & (s > 2.4 * near + 4); found = np.argwhere(leap)
        if not len(found):
            break
        said.append("%d leaps" % len(found))
        for f, b in found:
            d = times(r[f, b], back(r[f + 1, b]))
            for k in range(reach):
                h = .5 * (1 - k / reach) ** 2
                if f - k > 0:
                    r[f - k, b] = times(power(back(d), h), r[f - k, b])
                if f + 1 + k < n - 1:
                    r[f + 1 + k, b] = times(power(d, h), r[f + 1 + k, b])
    return r / np.linalg.norm(r, axis=2, keepdims=True), p, said
