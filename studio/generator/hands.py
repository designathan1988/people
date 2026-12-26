"""Hands: how fingers rest and close, how far wrists and fingers can turn, and where a hand has to be (on a wheel, at the mouth, on the hip)."""
import numpy as np

import retarget as r

I = r.I; UP = np.array([0, 1.0, 0]); FOUR = ("index", "middle", "ring", "pinky")
# degrees a finger bends, added up from joint to joint, and how it leans to the forefinger
CURL = dict(index=(20, 47, 59, -4), middle=(24, 54, 68, -3), ring=(24, 53, 66, 11), pinky=(25, 53, 66, 16))  # hanging at rest: the outer two no more bent than the others, else a claw is seen from outside
LAID = dict(index=(6, 15, 23, -1), middle=(7, 17, 25, 0), ring=(8, 19, 28, 4), pinky=(9, 21, 31, 7))  # flat on something, as on the hip
FIST = dict(index=(36, 92, 120, 1), middle=(42, 102, 132, 0), ring=(46, 108, 138, -1), pinky=(48, 108, 138, -3))  # as runners carry them
GRIP = dict(index=(48, 112, 152, 1), middle=(54, 122, 164, 0), ring=(56, 124, 166, 1), pinky=(56, 120, 160, 0))  # round a wheel or a bar
PHONE = dict(index=(34, 84, 108, 3), middle=(38, 92, 122, 1), ring=(44, 104, 134, 0), pinky=(40, 96, 124, -2))  # round something flat and as wide as the palm

CUP = dict(index=(34, 80, 108, 3), middle=(36, 84, 112, 1), ring=(38, 86, 114, 2), pinky=(38, 84, 110, 2))  # round a glass


def fingers_of(c):
    return [I[f"{g}_0{e}_{c}"] for g in r.FINGERS for e in (1, 2, 3)]


def palm(J, c):
    """Of the open hand at rest: along the fingers, out of the palm, towards the forefinger."""
    a = r.unit(J[I["middle_01_" + c]] - J[I["hand_" + c]]); s = J[I["index_01_" + c]] - J[I["pinky_01_" + c]]; n = r.unit(np.cross(a, s)) * (1 if c == "l" else -1); return a, n, r.unit(s - a * (s @ a))


def resting(J, c, curl=CURL):
    """Turns of the finger bones against the hand for such a bend."""
    a, n, s = palm(J, c); out = {}
    for f, (*bend, lean) in curl.items():
        side = a * np.cos(np.radians(lean)) + s * np.sin(np.radians(lean))
        for k in range(3):
            q = np.radians(bend[k]); e = min(k, 1); out[f"{f}_0{k + 1}_{c}"] = r.least(J[I[f"{f}_0{e + 2}_{c}"]] - J[I[f"{f}_0{e + 1}_{c}"]], side * np.cos(q) + n * np.sin(q))
    return out


def shaped(R, J, c, curl, much):
    """Fingers that take such a bend by the share `much` (one number, or one a frame), joint by joint."""
    R0, R = R, R.copy(); m = np.broadcast_to(np.asarray(much, float), len(R)); want = resting(J, c, curl)
    for f in FOUR:
        for k in (1, 2, 3):
            i, up = I[f"{f}_0{k}_{c}"], I["hand_" + c] if k == 1 else I[f"{f}_0{k - 1}_{c}"]; L = want[f"{f}_0{k}_{c}"] if k == 1 else want[f"{f}_0{k - 1}_{c}"].T @ want[f"{f}_0{k}_{c}"]; R[:, i] = R[:, up] @ blend(np.swapaxes(R0[:, up], 1, 2) @ R0[:, i], L, m)
    return R


def blend(a, b, k):
    """A share k (frames) of the way from the turns a to b."""
    p, q = r.to_quat(a), r.to_quat(np.broadcast_to(b, a.shape)); q = q * np.where((p * q).sum(-1, keepdims=True) < 0, -1, 1); return r.to_mat(p * (1 - k[:, None]) + q * k[:, None])


def soft(x, lo, hi):
    """x between lo and hi, slowing down over the last third of the way."""
    out = x.copy()
    for lim, sg in ((hi, 1), (-lo, -1)):
        k = .67 * lim; far = x * sg > k; out[far] = sg * (k + (lim - k) * np.tanh((x[far] * sg - k) / (lim - k)))
    return out


def turns(axis, a):
    """Turns about one axis by the angles a (radians)."""
    x, y, z = axis; K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * (K @ K)


def able(R, J):
    """Wrists and fingers as far as they go in people: a wrist 65 degrees to the palm, 60 back, 30 to the little finger, 20 to the thumb; what is more in its twist the forearm does. How a wrist bends is told by the way the hand is turned. No finger bends backwards."""
    R = R.copy()
    for c in "lr":
        a, n, s = palm(J, c); h, f = I["hand_" + c], I["forearm_" + c]; own = [h] + fingers_of(c); u = r.unit(J[h] - J[f]); M = np.swapaxes(R[:, f], 1, 2) @ R[:, h]; q = r.to_quat(M); q = q * np.where(q[:, 3:] < 0, -1, 1); t = 2 * np.arctan2(q[:, :3] @ u, q[:, 3]); t = (t + np.pi) % (2 * np.pi) - np.pi
        S = turns(u, -t) @ M; q = r.to_quat(S); q = q * np.where(q[:, 3:] < 0, -1, 1); l = np.linalg.norm(q[:, :3], axis=1); v = q[:, :3] / np.maximum(l, 1e-9)[:, None] * (2 * np.arctan2(l, q[:, 3]))[:, None]
        fl, dv = (r.unit(np.cross(a, k) - u * (np.cross(a, k) @ u)) for k in (n, s)); x, y = soft(v @ fl, *np.radians((-60, 65))), soft(v @ dv, *np.radians((-30, 20))); w = x[:, None] * fl + y[:, None] * dv; l = np.linalg.norm(w, axis=1); g = w / np.maximum(l, 1e-9)[:, None]; S2 = r.to_mat(np.concatenate([g * np.sin(l / 2)[:, None], np.cos(l / 2)[:, None]], 1))
        t2 = soft(t, *np.radians((-50, 50))); fore = R[:, f] @ turns(u, t - t2); hand = R[:, f] @ turns(u, t) @ S2; D = hand @ np.swapaxes(R[:, h], 1, 2); R[:, own] = D[:, None] @ R[:, own]; R[:, f] = fore
        H = R[:, h]; bends, leans, dirs = {}, {}, {}
        for g_ in FOUR:
            for k in (1, 2, 3):
                e = min(k, 2); d = np.einsum("tji,tj->ti", H, R[:, I[f"{g_}_0{k}_{c}"]] @ r.unit(J[I[f"{g_}_0{e + 1}_{c}"]] - J[I[f"{g_}_0{e}_{c}"]])); dirs[g_, k] = d; bends[g_, k] = np.degrees(np.arctan2(d @ n, d @ a)); leans[g_, k] = np.degrees(np.arcsin(np.clip(d @ s, -1, 1)))
        joint = {g_: [bends[g_, 1], (bends[g_, 2] - bends[g_, 1] + 180) % 360 - 180, (bends[g_, 3] - bends[g_, 2] + 180) % 360 - 180] for g_ in FOUR}
        x, y, z = joint["index"], joint["middle"], joint["ring"]; y[0] = np.maximum(y[0], np.minimum(x[0], z[0]) - 3); y[1] = np.minimum(y[1], np.maximum(x[1], z[1]) + 6)  # the middle finger goes with its neighbours
        for g_ in FOUR:
            b = np.cumsum([np.clip(joint[g_][0], 2, 88), np.clip(joint[g_][1], 5, 105), np.clip(joint[g_][2], 2, 75)], 0)
            for k in (1, 2, 3):
                b_, l_ = np.radians(b[k - 1]), np.radians(np.clip(leans[g_, k], -14, 14)); d = (np.cos(b_)[:, None] * a + np.sin(b_)[:, None] * n) * np.cos(l_)[:, None] + np.sin(l_)[:, None] * s; i = I[f"{g_}_0{k}_{c}"]; R[:, i] = H @ r.turning(dirs[g_, k], d) @ np.swapaxes(H, 1, 2) @ R[:, i]
    return R


def facing(J, c, along, index):
    """The turn of a hand whose fingers point `along` and whose thumb side looks to `index` (frames or one, 3)."""
    a0, n0, s0 = palm(J, c); a = r.unit(np.atleast_2d(np.asarray(along, float))); s = np.atleast_2d(np.asarray(index, float)); s = r.unit(s - a * (s * a).sum(1, keepdims=True)); n = np.cross(a, s) * (1 if c == "l" else -1); return np.stack([a, n, s], 2) @ np.stack([a0, n0, s0], 0)


def put(R, J, hip, c, want, turn=None, pole=None, k=1.0, curl=None):
    """The wrist comes to `want` by the share k of every frame, the hand to `turn`, the elbow towards `pole`."""
    k = np.broadcast_to(np.asarray(k, float), len(R))[:, None]; P = r.places(R, J, hip); u, f, h = (I[n + c] for n in ("upperarm_", "forearm_", "hand_")); own = [h] + fingers_of(c); old = R[:, own].copy(); at = P[:, h] * (1 - k) + want * k; mid = P[:, f] if pole is None else P[:, f] * (1 - k) + pole * k
    out = r.two_bones(R, J, hip, u, f, h, at, mid); out[:, own] = old
    if turn is not None:
        new = blend(old[:, 0], turn, k[:, 0]); out[:, own] = (new @ np.swapaxes(old[:, 0], 1, 2))[:, None] @ old
    return out if curl is None else shaped(out, J, c, curl, k[:, 0])


def grasp(R, J, hip, c, bar, along, index, pole, thumb=None):
    """A hand closed round something: `bar` (frames, 3) is its middle under the palm."""
    a0, n0, s0 = palm(J, c); size = np.linalg.norm(J[I["middle_01_" + c]] - J[I["hand_" + c]]); turn = np.broadcast_to(facing(J, c, along, index), (len(R), 3, 3)); R = put(R, J, hip, c, bar - turn @ (a0 * size * .74 + n0 * size * .30), turn, pole, 1.0, GRIP)
    if thumb is not None:  # as the thumb lay against the hand
        for k in (1, 2, 3):
            R[:, I[f"thumb_0{k}_{c}"]] = R[:, I["hand_" + c]] @ thumb[k - 1]
    return R


def mouth(R, P):
    return P[:, I["head"]] + R[:, I["head"]] @ np.array([0, .012, .105])


def pinch(P, c):
    """Where thumb and fingers meet round a glass."""
    return (P[:, I["middle_02_" + c]] + P[:, I["thumb_03_" + c]]) / 2


def to_mouth(R, J, hip, c, below=(0, -.045, .045)):
    """A glass that is raised to the head comes to the lips."""
    P = r.places(R, J, hip); goal = mouth(R, P) + R[:, I["head"]] @ np.array(below); g = pinch(P, c); far = np.linalg.norm(goal - g, axis=1); k = np.clip((.34 - far) / .18, 0, 1); k = r.smooth(k * k * (3 - 2 * k), 3); return put(R, J, hip, c, P[:, I["hand_" + c]] + goal - g, None, None, k)


def akimbo(R, J, hip, c):
    """A hand that hangs beside the hip as if it lay there comes to lie on it: palm on the crest, fingers forwards, elbow out."""
    sg = 1 if c == "l" else -1; k = J[I["pelvis"]][1] / .84; P = r.places(R, J, hip); C = R[:, I["pelvis"]]; world = lambda v: C @ (np.array(v) * [sg, 1, 1]); at = P[:, I["pelvis"]] + world((.187 * k, .100 * k, .000)); near = np.clip((.30 - np.linalg.norm(P[:, I["hand_" + c]] - at, axis=1)) / .12, 0, 1); near = r.smooth(near * near * (3 - 2 * near), 3)
    return shaped(put(R, J, hip, c, at, facing(J, c, world((-.40, -.42, .81)), world((0, .80, .30))), (P[:, I["upperarm_" + c]] + at) / 2 + world((.22, .02, -.10)), near), J, c, LAID, near)


def bites(R, J, hip, c, time, at, up=1.2, stay=.40):
    """Who eats brings the hand to the mouth at the moments `at` (seconds); the head comes a little to meet it."""
    R = R.copy(); T = time[-1]; k = np.zeros(len(R)); sg = 1 if c == "l" else -1
    for t0 in at:
        d = np.abs((time - t0 + T / 2) % T - T / 2) - stay / 2; x = np.clip(1 - d / up, 0, 1); k = np.maximum(k, x * x * x * (10 - 15 * x + 6 * x * x))
    face = R[:, I["pelvis"]] @ np.array([0, 0, 1.0]); side = np.cross(UP, face)
    for b, deg in (("spine_02", 3), ("spine_03", 6), ("neck", 9), ("head", 12)):
        v = R[:, I[b], :, 2]; yaw = np.arctan2(face[:, 0], face[:, 2]) - np.arctan2(v[:, 0], v[:, 2]); yaw = (yaw + np.pi) % (2 * np.pi) - np.pi; R[:, I[b]] = around(side, np.radians(deg) * k) @ r.about("Y", yaw * k * (.9 if b in ("neck", "head") else 0)) @ R[:, I[b]]
    P = r.places(R, J, hip); H = R[:, I["head"]]; turn = H @ facing(J, c, (-sg * .42, .74, -.52), (sg * .62, .66, .42)); a0, n0, _ = palm(J, c); tip = (J[I["index_03_" + c]] - J[I["hand_" + c]]) @ a0; goal = mouth(R, P) + H @ np.array([0, -.030, .032]); want = goal - turn @ (a0 * tip * .86 + n0 * tip * .42)
    way = np.sin(np.pi * k)[:, None] * np.array([sg * .03, 0, .02]); pole = P[:, I["upperarm_" + c]] + H @ np.array([sg * .16, -.24, .10]); return put(R, J, hip, c, want + way, turn, pole, k, dict(index=(48, 86, 104, 2), middle=(52, 96, 118, 0), ring=(56, 110, 140, 0), pinky=(56, 112, 142, -2)))


def around(axis, a):
    """Turns by the angles a (radians) round the axes, row by row."""
    x, y, z = axis.T; o = 0 * x; K = np.stack([o, -z, y, z, o, -x, -y, x, o], 1).reshape(-1, 3, 3); return np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * K @ K
