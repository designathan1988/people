"""The 61 movements of the game, for man and woman, from full recordings.

BOOK says for every movement which recording it comes from and which frames of it. Each is cut so that its end meets its beginning, stood upright,
its hanging arms laid along the body, and every limb kept out of the body, the clothes and the other limbs, on a grown-up and on a child.
Usage: python3 build_motion.py [man|woman] [clip ...] -> people/library/motion_man.people, motion_woman.people (finished clips are kept in <cache>/moved; those that performance.py has put in <cache>/acted go first)"""
import json
import os
import sys

import numpy as np

import acting
import pack
import paths
import posture
import retarget as r
import rocket
import touch

I = r.I; KEEP = os.path.join(paths.CACHE, "moved"); LIB = os.path.join(paths.PEOPLE, "library"); READY = os.path.join(paths.CACHE, "acted"); BODIES = {"man": (8, 14), "woman": (0, 6)}
WHEEL = ("carDrive", "cabDrive", "motoRide", "bikePedal")  # hands that hold something stay where they are


def rb(name, a=None, b=None, fps=15):
    return dict(rocket=[(name, a, b)], fps=fps)


def chain(*parts, fps=15):
    return dict(rocket=list(parts), fps=fps)


KIT = dict(kit=True); STANDS = "idle talk listen look phone headphones bag photo read drink umbrella trolley wave laugh angry argue knock nervous workTable start stop turnLeft turnRight turnLeft180 turnRight180".split()
WAVE = dict(chain(("m_wave_01", 0, 56), ("m_wave_01", 29, 84), ("m_idle_neutral_01", 60, 150), fps=30), bend="r")
BOOK = {
    "man": dict(
        idle=rb("m_idle_neutral_01", 6, 348), talk=rb("m_gestic_talk_neutral_01", 190, 500, 30), listen=rb("m_gestic_listen_neutral_01", 218, 518), look=chain(("m_idle_look_around_01", None, None), ("m_idle_look_around_02", None, None)),
        phone=dict(rb("m_cell_phone_textmessage", 426, 726), idle="l"), headphones=dict(rb("m_headphones_idle", 42, 410), ear="r"), bag=rb("m_hold_bag_idle", 174, 386), photo=rb("m_take_picture", None, None, 30), read=rb("m_documents_check", 134, 284), drink=rb("m_drink_drinking", 34, 394),
        umbrella=rb("m_umbrella_idle_01", 658, 972), trolley=rb("m_trolley_idle", 342, 744), cheer=rb("m_cheer_01", 302, 590, 30), dance=rb("m_dancing_neutral", 94, 432, 30), wave=WAVE,
        laugh=rb("m_gestic_laugh_loud", 46, 378, 30), angry=rb("m_idle_angry_01", 278, 642, 30), argue=rb("m_gestic_talk_angry_01", None, None, 30), knock=rb("m_knock_door", 6, 238, 30), eatIdle=rb("m_sit_table_idle_neutral_01", 162, 530), workTable=rb("m_work_table", 6, 336),
        nervous=rb("m_idle_nervous_01", 446, 780, 30), sitDown=rb("m_sit_down_chair_01", None, None, 30), sitIdle=rb("m_sit_chair_idle_neutral_01", 78, 484), standUp=rb("m_sit_stand_up_chair_01", None, None, 30), crouchDown=rb("m_crouch_in", None, None, 30), crouchIdle=rb("m_crouch_idle", 6, 194), crouchUp=rb("m_crouch_out", None, None, 30)),
    "woman": dict(
        idle=rb("f_idle_neutral_01", 30, 448), talk=rb("f_gestic_talk_neutral_01", 90, 320, 30), listen=rb("f_gestic_listen_neutral_01", 62, 418), look=chain(("f_idle_look_around_01", None, None), ("f_idle_look_around_02", None, None)),
        phone=rb("f_cell_phone_textmessage", 230, 552), headphones=dict(rb("f_headphones_idle", 342, 760), ear="r"), bag=rb("f_hold_bag_idle_01", 154, 520), photo=rb("f_take_picture", None, None, 30), read=rb("m_documents_check", 245, 401), drink=rb("f_drink_drinking", 6, 354),
        umbrella=rb("f_umbrella_idle_01", 554, 936), trolley=rb("f_trolley_idle", 262, 660), cheer=rb("f_cheer_01", 6, 306, 30), dance=rb("f_dancing_neutral", 274, 496, 30), wave=WAVE,
        laugh=rb("f_gestic_laugh_loud", 46, 260, 30), angry=rb("f_idle_angry_01", 6, 204, 30), argue=rb("f_gestic_talk_angry_01", 658, 910, 30), knock=rb("f_knock_door", None, None, 30), eatIdle=rb("f_sit_table_idle_neutral_01", 46, 428), workTable=rb("f_work_table", 234, 514),
        nervous=rb("f_idle_nervous_01", 506, 898, 30), sitDown=rb("f_sit_down_chair_01", None, None, 30), sitIdle=rb("f_sit_chair_idle_neutral_01", 710, 990), standUp=rb("f_sit_stand_up_chair_01", None, None, 30), crouchDown=rb("f_crouch_in", None, None, 30), crouchIdle=rb("f_crouch_idle", 6, 296), crouchUp=rb("f_crouch_out", None, None, 30)),
}


def laps(R, hip, who, w=None):
    """Hands of who sits, by the share w of every frame: a man's lie on his thighs, a woman's one on the other in her lap, above a skirt too."""
    ref = BODIES[who][0]; J = r.joints(ref); P = r.places(R, J, hip); R = R.copy(); skins = touch.dressed(ref)[1]; w = np.ones(len(R)) if w is None else w; W = w[:, None]; fold = who == "woman"; up = np.array([0, 1.0, 0])
    for c, sg in (("l", 1), ("r", -1)):
        hand, el, sh = I["hand_" + c], I["forearm_" + c], I["upperarm_" + c]; th, kn = J[I["thigh_" + c]], J[I["calf_" + c]]; V = skins["thigh_" + c][0]; Rt = R[:, I["thigh_" + c]]; reach = np.linalg.norm(J[el] - J[sh]) + np.linalg.norm(J[hand] - J[el]); on = w > .5
        steep = np.clip(float(np.median((Rt @ r.unit(kn - th))[on, 1])) / .5, 0, 1); first = (.33 if c == "l" else .40) + .08 * steep if fold else (.60 if c == "l" else .67) - .24 * steep  # in a low seat the knees stand high: the hands lie nearer
        for f in np.linspace(first, .16, 24):
            at = th + (kn - th) * f; near = (np.abs((V - at) @ r.unit(kn - th)) < .018) & (np.abs(V[:, 0] - at[0]) < .02); top = V[near][:, 2].max(); rest = np.array([at[0] - sg * .012, at[1], top + .022]) if not fold else np.array([sg * .058, at[1], top + .080 - .036 * steep + (.026 if c == "r" else 0)]); want = np.einsum("tij,j->ti", Rt, rest - th) + P[:, I["thigh_" + c]]
            if np.linalg.norm(want - P[:, sh], axis=1)[on].max() < reach * .90:
                break
        way = r.unit(kn - th); go = np.array([-sg * .92, 0, -.10]) + way * .42 if fold else way * (1 - .55 * steep) - np.array([sg * (.22 + .75 * steep), 0, .10]); along = r.unit(np.einsum("tij,j->ti", Rt, r.unit(go))); down = np.einsum("tij,j->ti", Rt, np.array([sg * .18 * (not fold), 0, -1.0])); a0, n0, _ = palm(J, c); y = r.unit(down - along * (down * along).sum(1, keepdims=True)); turn = np.stack([along, y, np.cross(along, y)], 2) @ np.stack([a0, n0, np.cross(a0, n0)], 1).T
        pole = (P[:, sh] + want) / 2 + np.array([sg * (.16 if fold else .10), -.10, -.12]); old = R[:, [hand] + fingers_of(c)]; R = r.two_bones(R, J, hip, sh, el, hand, P[:, hand] * (1 - W) + want * W, P[:, el] * (1 - W) + pole * W); R[:, hand] = acting.slerp(old[:, 0], turn, W); rests = resting(J, c, LAID)
        for k, b in enumerate(fingers_of(c)):
            R[:, b] = acting.slerp(old[:, 1 + k], turn @ rests.get(r.NAMES[b], np.eye(3)), W)
    return R


def vehicle(who, clip):
    """Who sits in or on something breathes and looks about a little; hands hold the wheel, or lie in the lap."""
    K, rest = rocket.kit(who); t, G, p = K[clip]; ref = BODIES[who][0]; J = r.joints(ref); name, a, b = SEAT[who]; R, h, _ = rocket.recording(name); R, _ = closed(R, h, a, b, 15); q = r.locals_(R)[::3]; n = len(q); q0 = posture.upright(clip, r.locals_(G[:1]))[0][0]; out = np.repeat(q0[None], n, 0)
    for bone, gain in (("spine_01", .5), ("spine_02", .6), ("spine_03", .6), ("neck", .8), ("head", .9)):  # only how the sitter moves, not how he sits
        k = I[bone]; mid = r.unit(np.median(q[:, k], 0)); d = posture.power(posture.times(posture.back(np.repeat(mid[None], n, 0)), q[:, k]), gain); out[:, k] = posture.times(np.repeat(q0[k][None], n, 0), d)
    R = r.globals_(out); hip = np.repeat(p[:1], n, 0)
    if clip not in HOLD:
        return laps(R, hip, who), hip, np.arange(n) / 10.0
    P0 = r.places(np.repeat(G[:1], n, 0), J, hip)
    for c, sg in (("l", 1), ("r", -1)):
        hand, el, sh = I["hand_" + c], I["forearm_" + c], I["upperarm_" + c]; want = P0[:, hand] + ([0, .085, 0] if clip == "cabDrive" else [0, 0, 0]); pole = P0[:, el] if clip != "bikeStop" else (P0[:, sh] + want) / 2 + [sg * .14, -.35, -.10]
        R = r.two_bones(R, J, hip, sh, el, hand, want, pole); R[:, hand] = G[0, hand]
        for f, M in resting(J, c, GRIP).items():
            R[:, I[f]] = R[:, hand] @ M if clip in ("carDrive", "cabDrive") else G[0, I[f]]
        for k in (1, 2, 3):
            R[:, I[f"thumb_0{k}_{c}"]] = G[0, I[f"thumb_0{k}_{c}"]]
    return R, hip, np.arange(n) / 10.0


SEAT = {"man": ("m_sit_chair_idle_neutral_01", 78, 484), "woman": ("f_sit_chair_idle_neutral_01", 710, 990)}; HOLD = ("carDrive", "cabDrive", "motoRide", "motoStop", "bikeStop")


def ease(n):
    k = np.linspace(0, 1, n + 1)[1:]; return k * k * (3 - 2 * k)


def closed(R, hip, a, b, pad):
    """Frames a..b of a recording whose last one is its first: towards the end it runs over into what comes before the beginning."""
    pad = min(pad, a); q = r.locals_(R[a - pad:b + 1]); h = hip[a - pad:b + 1]; n = b - a + 1; k = ease(pad); out, move = q[pad:].copy(), h[pad:].copy(); go = q[n:n + pad]; to = q[1:pad + 1]; to = to * np.where((go * to).sum(-1, keepdims=True) < 0, -1, 1)
    out[n - pad:] = r.unit(go * (1 - k[:, None, None]) + to * k[:, None, None]); move[n - pad:] = h[n:n + pad] * (1 - k[:, None]) + h[1:pad + 1] * k[:, None]; return r.globals_(out), move


def joined(parts, pad=12):
    """Several recordings one after the other; each runs over into the next, the last into the first."""
    Q, H = [], []
    for name, a, b in parts:
        R, h, _ = rocket.recording(name); Q.append(r.locals_(R[a or 0:(b or len(R) - 1) + 1])); H.append(h[a or 0:(b or len(R) - 1) + 1])
    if len(Q) == 1:
        return Q[0], H[0]
    H = [h - h[0] + H[0][0] for h in H]; k = ease(pad); q, p = Q[0][:len(Q[0])], H[0]
    mix = lambda x, y, k: r.unit(x * (1 - k) + y * np.where((x * y).sum(-1, keepdims=True) < 0, -1, 1) * k)
    for q2, h2 in list(zip(Q, H))[1:]:
        q = np.concatenate([q[:-pad], mix(q[-pad:], q2[:pad], k[:, None, None]), q2[pad:]]); p = np.concatenate([p[:-pad], p[-pad:] * (1 - k[:, None]) + h2[:pad] * k[:, None], h2[pad:]])
    return q, p


def ringed(q, p, pad=12):
    """A movement that starts and ends almost alike, closed to a ring."""
    k = ease(pad)[:, None, None]; first = q[:1] * np.where((q[-pad:] * q[:1]).sum(-1, keepdims=True) < 0, -1, 1); q, p = q.copy(), p.copy(); q[-pad:] = r.unit(q[-pad:] * (1 - k) + first * k); p[-pad:] = p[-pad:] * (1 - k[:, 0]) + p[:1] * k[:, 0]; return q, p


def around(axis, a):
    """Turns by the angles a (radians) round the axes, row by row."""
    x, y, z = axis.T; o = 0 * x; K = np.stack([o, -z, y, z, o, -x, -y, x, o], 1).reshape(-1, 3, 3); return np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * K @ K


def fingers_of(c):
    return [I[f"{g}_0{e}_{c}"] for g in r.FINGERS for e in (1, 2, 3)]


def palm(J, c):
    """Of the open hand at rest: along the fingers, out of the palm, towards the forefinger."""
    a = r.unit(J[I["middle_01_" + c]] - J[I["hand_" + c]]); s = J[I["index_01_" + c]] - J[I["pinky_01_" + c]]; n = r.unit(np.cross(a, s)) * (1 if c == "l" else -1); return a, n, r.unit(s - a * (s @ a))


CURL = dict(index=(16, 34, 46, 2), middle=(22, 44, 58, 0), ring=(26, 50, 66, -2), pinky=(28, 52, 68, -5))  # degrees a resting finger bends, joint by joint, and how it leans to the forefinger


def resting(J, c, curl=None):
    """Turns of the finger bones against the hand when it hangs at rest."""
    a, n, s = palm(J, c); out = {}
    for f, (*bend, lean) in (curl or CURL).items():
        side = a * np.cos(np.radians(lean)) + s * np.sin(np.radians(lean))
        for k in range(3):
            q = np.radians(bend[k]); e = min(k, 1); out[f"{f}_0{k + 1}_{c}"] = r.least(J[I[f"{f}_0{e + 2}_{c}"]] - J[I[f"{f}_0{e + 1}_{c}"]], side * np.cos(q) + n * np.sin(q))
    return out


def healed(q, p, reach=3.0):
    """The jolt where a ring closes, shared out among the frames around it. The last frame is the first."""
    from scipy.ndimage import gaussian_filter1d
    n = len(q) - 1; a, h = q[:n].copy(), p[:n]; m = n // 2; a = np.roll(a, m, 0); h = np.roll(h, m, 0)  # the seam in the middle
    for k in range(1, n):
        a[k] *= np.where((a[k] * a[k - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    w = np.exp(-((np.arange(n) - m) / reach) ** 2); a = r.unit(a * (1 - w[:, None, None]) + gaussian_filter1d(a, 1.6, axis=0) * w[:, None, None]); h = h * (1 - w[:, None]) + gaussian_filter1d(h, 1.6, axis=0) * w[:, None]; a, h = np.roll(a, -m, 0), np.roll(h, -m, 0); return np.concatenate([a, a[:1]]), np.concatenate([h, h[:1]])


FIST = dict(index=(36, 92, 120, 1), middle=(42, 102, 132, 0), ring=(46, 108, 138, -1), pinky=(48, 108, 138, -3))  # loosely closed, as runners carry their hands: 40 degrees at the knuckle, 60 and 30 at the next joints, added up


def fists(R, J, much=.88):
    """Who runs carries the hands loosely closed. A little of the recorded play of the fingers stays."""
    R = R.copy()
    for c in "lr":
        for name, M in resting(J, c, FIST).items():
            q, w = r.to_quat(R[:, I[name]]), r.to_quat(R[:, I["hand_" + c]] @ M); w *= np.where((q * w).sum(1, keepdims=True) < 0, -1, 1); R[:, I[name]] = r.to_mat(q * (1 - much) + w * much)
    return R


GRIP = {k: (52, 72, 48, v[3]) for k, v in CURL.items()}; LAID = dict(index=(10, 24, 20, 2), middle=(12, 27, 23, 0), ring=(14, 30, 25, -2), pinky=(16, 32, 27, -5))  # round a wheel; laid on a thigh
EASE = {"man": dict(upper=(5.5, -5), fore=(2.5, 13)), "woman": dict(upper=(9, -5), fore=(5, 13))}  # degrees a hanging arm stands off: sideways, forwards


def at_ease(R, hip, who, lower=3.0, much=1.0):
    """Arms that hang, hang as in a person at rest: along the body, elbows behind, palms to the thighs, fingers half closed; shoulders down. What the arms do besides stays."""
    ref = BODIES[who][0]; J = r.joints(ref); R0 = R; R = R.copy(); P = r.places(R, J, hip); front = R[:, I["spine_03"]] @ np.array([0, 0, 1.0]); front[:, 1] = 0; front = r.unit(r.smooth(front, 4)); left = np.cross([0, 1.0, 0], front); up = np.array([0, 1.0, 0])
    for c, sg in (("l", 1), ("r", -1)):
        R[:, I["clavicle_" + c]] = around(front, np.full(len(R), -np.radians(lower) * sg)) @ R[:, I["clavicle_" + c]]; out = left * sg; J3 = [P[:, I[n + c]] for n in ("upperarm_", "forearm_", "hand_")]; u, f = r.unit(J3[1] - J3[0]), r.unit(J3[2] - J3[1])
        k = np.clip((-u[:, 1] - .68) / .14, 0, 1) * np.clip((-f[:, 1] - .64) / .18, 0, 1); k = r.smooth(k * k * (3 - 2 * k), 4) * much
        if k.max() < .05:
            continue
        rest = k > .6 if (k > .6).sum() > 8 else k >= np.sort(k)[-min(9, len(k))]; new = []
        for v, (side, fwd) in ((u, EASE[who]["upper"]), (f, EASE[who]["fore"])):
            a, b = (np.degrees(np.arctan2((v * w).sum(1), np.maximum(-v[:, 1], .2))) for w in (out, front)); a, b = (np.radians(t + .5 * np.clip(x - np.median(x[rest]), -25, 25)) for t, x in ((side, a), (fwd, b))); w = r.unit(out * np.tan(a)[:, None] + front * np.tan(b)[:, None] - up); new.append(r.unit(v * (1 - k[:, None]) + w * k[:, None]))
        u2, f2 = new; h, h2 = np.cross(u, f), np.cross(u2, f2); firm = np.clip((np.minimum(np.linalg.norm(h, axis=1), np.linalg.norm(h2, axis=1)) - .05) / .10, 0, 1)[:, None]
        frame = lambda v, h: np.stack([v, r.unit(h - v * (h * v).sum(1, keepdims=True)), np.cross(v, r.unit(h - v * (h * v).sum(1, keepdims=True)))], 2)
        h = r.unit(h) * firm - out * (1 - firm); h2 = r.unit(h2) * firm - out * (1 - firm); A, B = (frame(b, h2) @ np.swapaxes(frame(a, h), 1, 2) for a, b in ((u, u2), (f, f2))); far = lambda M: np.arccos(np.clip((np.trace(M, axis1=1, axis2=2) - 1) / 2, -1, 1)); lim = np.radians(40)
        calm = r.smooth(np.clip(1.6 - np.maximum(far(A), far(B)) / lim, 0, 1) * firm[:, 0], 3)[:, None]  # a straight arm has no plane of its own: then the shortest way
        A, B = (acting.slerp(r.turning(a, b), M, calm) for M, a, b in ((A, u, u2), (B, f, f2)))
        hand = [I["hand_" + c]] + fingers_of(c); R[:, I["upperarm_" + c]] = A @ R[:, I["upperarm_" + c]]; R[:, I["forearm_" + c]] = B @ R[:, I["forearm_" + c]]; R[:, hand] = B[:, None] @ R[:, hand]
        a0, n0, _ = palm(J, c); ax, n = R[:, I["hand_" + c]] @ a0, R[:, I["hand_" + c]] @ n0; want = -out * np.cos(.70) - front * np.sin(.70); want = r.unit(want - ax * (want * ax).sum(1, keepdims=True)); t = np.arctan2((np.cross(n, want) * ax).sum(1), (n * want).sum(1)); t = np.clip(np.median(t[rest]), -1.2, 1.2) * k
        R[:, hand] = around(ax, t)[:, None] @ R[:, hand]; R[:, I["forearm_" + c]] = around(f2, t * .5) @ R[:, I["forearm_" + c]]
        tip = r.unit(P[:, I["middle_03_" + c]] - P[:, I["middle_02_" + c]])[rest]; H = R0[rest, I["hand_" + c]]
        if np.degrees(np.median(np.arctan2((tip * (H @ n0)).sum(1), (tip * (H @ a0)).sum(1)))) > 60:  # it holds something: the fist stays
            continue
        for name, M in resting(J, c).items():
            q, w = r.to_quat(R[:, I[name]]), r.to_quat(R[:, I["hand_" + c]] @ M); w *= np.where((q * w).sum(1, keepdims=True) < 0, -1, 1); m = (.8 * k)[:, None]; R[:, I[name]] = r.to_mat(q * (1 - m) + w * m)
    return R


def bent(R, hip, who, c):
    """An arm that rises or sinks does it with the elbow bent: stretched out flat it would salute."""
    J = r.joints(BODIES[who][0]); P = r.places(R, J, hip); a, e, h = (P[:, I[n + c]] for n in ("upperarm_", "forearm_", "hand_")); full = np.linalg.norm(e - a, axis=1) + np.linalg.norm(h - e, axis=1); v = h - a; far = np.linalg.norm(v, axis=1); y = v[:, 1] / far; k = np.clip((far / full - .74) / .16, 0, 1) * np.clip((y + .80) / .35, 0, 1) * np.clip((.95 - y) / .35, 0, 1); k = r.smooth(k, 2)[:, None]
    hand = [I["hand_" + c]] + fingers_of(c); keep = R[:, hand]; out = r.two_bones(R, J, hip, I["upperarm_" + c], I["forearm_" + c], I["hand_" + c], a + v * (1 - .26 * k), e - np.array([0, .10, 0]) * k); out[:, hand] = keep; return out


def to_ear(R, hip, who, c):
    """The hand that is raised to the head touches the ear."""
    J = r.joints(BODIES[who][0]); P = r.places(R, J, hip); sg = 1 if c == "l" else -1; ear = P[:, I["head"]] + R[:, I["head"]] @ np.array([sg * .078, .055, .005]); m = P[:, I["middle_01_" + c]]; k = np.clip((P[:, I["hand_" + c], 1] - P[:, I["upperarm_" + c], 1] + .03) / .14, 0, 1); k = r.smooth(k * k * (3 - 2 * k), 2); v = ear - m; far = np.linalg.norm(v, axis=1, keepdims=True); go = v / far * np.maximum(far - .085, 0) * k[:, None]
    hand = [I["hand_" + c]] + fingers_of(c); keep = R[:, hand]; out = r.two_bones(R, J, hip, I["upperarm_" + c], I["forearm_" + c], I["hand_" + c], P[:, I["hand_" + c]] + go); out[:, hand] = keep; return out


def stance(R, hip, who, apart=None, out=9.0):
    """Feet under the hips, not planted wide and turned out: each foot goes over by the same way across its own length in every frame, so that a standing foot still stands."""
    ref = BODIES[who][0]; J = r.joints(ref); P = r.places(R, J, hip); d = np.linalg.norm((P[:, I["foot_l"]] - P[:, I["foot_r"]])[:, [0, 2]], axis=1); apart = apart or {"man": .195, "woman": .175}[who]; goal = np.zeros((len(R), 2, 3)); turns = np.zeros((len(R), 2, 3, 3)); wide = np.percentile(d, 30); s = max(0, wide - apart) / 2; up = np.tile([0, 1.0, 0], (len(R), 1)); face = R[:, I["pelvis"]] @ np.array([0, 0, 1.0]); yaw = lambda v: np.arctan2(v[:, 0], v[:, 2])
    for e, (c, sg) in enumerate((("l", 1), ("r", -1))):
        way = P[:, I["toe_" + c]] - P[:, I["foot_" + c]]; way[:, 1] = 0; way = r.unit(way); open_ = np.degrees(np.median((yaw(way) - yaw(face) + np.pi) % (2 * np.pi) - np.pi)) * sg; back = -np.radians(np.clip(open_ - out, 0, 16)) * sg; turns[:, e] = around(up, np.full(len(R), back)) @ R[:, I["foot_" + c]]; goal[:, e] = P[:, I["foot_" + c]] - np.cross(up, way) * sg * s
    a, b = P[:, [I["thigh_l"], I["thigh_r"]]], P[:, [I["foot_l"], I["foot_r"]]]; length = np.linalg.norm(a - b, axis=2); flat = np.linalg.norm((a - goal)[..., [0, 2]], axis=2); more = np.sqrt(np.maximum(length ** 2 - flat ** 2, .01)) - (a - goal)[..., 1]; hip = hip.copy(); hip[:, 1] += np.median(more.min(1)); knees = P[:, [I["calf_l"], I["calf_r"]]]; R = R.copy(); face[:, 1] = 0; ahead = r.unit(face)
    for e, (c, sg) in enumerate((("l", 1), ("r", -1))):  # the knee points where the foot does, or the legs would bow
        t, k, f = I["thigh_" + c], I["calf_" + c], I["foot_" + c]; way = turns[:, e] @ r.unit((J[I["toe_" + c]] - J[f]) * [1, 0, 1]); hipj = r.places(R, J, hip)[:, t]; mid = (hipj + goal[:, e]) / 2; bend = np.linalg.norm(knees[:, e] - (a[:, e] + b[:, e]) / 2, axis=1); R = r.two_bones(R, J, hip, t, k, f, goal[:, e], mid + r.unit(way * .7 + ahead * .3) * np.maximum(bend, .02)[:, None]); R[:, f] = turns[:, e]; R[:, I["toe_" + c]] = turns[:, e]
    return R, hip


def pass_by(R, hip, who, rest, most=.032):
    """Legs that would go through each other give way: the one in the air swings round the one that stands, two that stand share the way."""
    J0 = r.joints(BODIES[who][0]); P = r.places(R, J0, hip); feet = P[:, [I["foot_l"], I["foot_r"]]]; up = np.clip(.5 + (feet[:, 0, 1] - feet[:, 1, 1]) / .05, 0, 1); knees = P[:, [I["calf_l"], I["calf_r"]]]; turns = R[:, [I["foot_l"], I["foot_r"]]]; toes = R[:, [I["toe_l"], I["toe_r"]]]; O = np.zeros((len(R), 2, 3)); out, least, best = R, 1.0, R
    left = R[:, I["pelvis"]] @ np.array([1.0, 0, 0]) * .5 + r.unit((feet[:, 0] - feet[:, 1] + knees[:, 0] - knees[:, 1]) * [1, 0, 1]) * .5; left[:, 1] = 0; left = r.unit(r.smooth(left, 3))
    for _ in range(8):
        worst = []; step = np.zeros((len(R), 3))
        for ref in BODIES[who]:
            J = r.joints(ref); k = J[I["pelvis"]][1] / rest[1]; d, w = touch.leg_in_leg(out, J[I["pelvis"]] + (hip - rest) * k, ref, True); w = w * [1, 0, 1]; w = r.unit(w + left * .5 * (np.linalg.norm(w, axis=1, keepdims=True) > 0)); d = np.maximum(d - .008, 0) / k; worst.append(d.max()); more = d > np.linalg.norm(step, axis=1); step[more] = (w * d[:, None])[more]
        if sum(worst) < least:
            least, best = sum(worst), out
        if max(worst) < .003:
            break
        O[:, 0] += step * up[:, None]; O[:, 1] -= step * (1 - up)[:, None]; out = R
        for e, c in enumerate("lr"):
            go = touch.widen(O[:, e], min(2.5, len(R) / 8)); go = go * np.minimum(1, most / np.maximum(np.linalg.norm(go, axis=1, keepdims=True), 1e-6)); out = r.two_bones(out, J0, hip, I["thigh_" + c], I["calf_" + c], I["foot_" + c], feet[:, e] + go, knees[:, e] + go); out[:, I["foot_" + c]] = turns[:, e]; out[:, I["toe_" + c]] = toes[:, e]
    return best


def free_on(R, hip, who, rest, hold=False, rounds=3, lift=False):
    """Limbs out of the body and out of each other, on both bodies that share the movement."""
    for _ in range(rounds):
        worst = 0
        for ref in BODIES[who]:
            J = r.joints(ref); k = J[I["pelvis"]][1] / rest[1]; h = J[I["pelvis"]] + (hip - rest) * k; R = touch.freed(R, h, ref, keep_hands=hold, lift=lift); m = touch.measure(R, h, ref); worst = max(worst, max(v.max() for n, v in m.items() if n != "legs"))
        if worst < .010:
            break
    return R


def make(who, clip, clean=True):
    """One movement: local turns, hips, times, loops."""
    K, rest = rocket.kit(who); t, G, p = K[clip]; loops = {c["name"]: c["loops"] for c in json.load(open(os.path.join(paths.KIT, "reference", "clips.json")))}[clip]; spec = BOOK[who].get(clip, KIT); ref = BODIES[who][0]
    if clip in touch.VEHICLES + ("chairSit",) and clip != "bikePedal":
        R, p, time = vehicle(who, clip); q = r.locals_(R)
    elif spec.get("kit"):
        q, p, _ = posture.mended(clip, r.locals_(G), p.copy(), loops); q = r.locals_(r.globals_(posture.upright(clip, q)[0])); time = t
    else:
        parts = spec["rocket"]; fps = spec["fps"]
        if len(parts) == 1 and (parts[0][1] or 0) >= 15 and loops:
            n, a, b = parts[0]; R, h, _ = rocket.recording(n); R, h = closed(R, h, a, b, 15); q = r.locals_(R)
        else:
            q, h = joined(parts)
            if loops:
                q, h = healed(*ringed(q, h, 18), reach=5.0)
        q = posture.upright(clip, q)[0]; h = h + p[0] - h[0] if clip != "standUp" else h + p[0] - h[0]
        if not loops:  # ends where the game's own movement ends
            end = p[-2]; k = np.linspace(0, 1, len(h))[:, None]; h = h + (end - h[-1]) * k * k * (3 - 2 * k)
        step = max(1, round(30 / fps)); i = np.arange(0, len(q), step); i = np.unique(np.append(i[:-1] if len(i) > 1 and i[-1] != len(q) - 1 and len(q) - 1 - i[-1] < step else i, len(q) - 1)); q, p, time = q[i], h[i], i / 30.0
    if spec.get("idle"):  # an arm that only got in the way hangs as when idle
        f = np.load(os.path.join(KEEP, f"{who}_idle.npz")); arm = [I[n + spec["idle"]] for n in ("clavicle_", "upperarm_", "forearm_", "hand_")] + fingers_of(spec["idle"]); x = np.linspace(0, len(f["q"]) - 1.001, len(q)); a = x.astype(int); m = (x - a)[:, None, None]; g = f["q"].astype(float); q[:, arm] = r.unit(g[a][:, arm] * (1 - m) + g[a + 1][:, arm] * m)
    R = r.globals_(q)
    if clip in STANDS:
        R, p = stance(R, p, who)
    if clip not in touch.VEHICLES + ("chairSit",):
        if clip.startswith("run"):
            R = fists(R, r.joints(BODIES[who][0]))
        R = at_ease(R, p, who, much=0.0 if clip.startswith("run") else .55 if clip.startswith("walk") or clip == "start" else 1.0)
    if clean and clip not in ("bikePedal", "bikeStop", "motoRide", "motoStop"):
        R = pass_by(R, p, who, rest)
    if who == "woman" and clip in ("sitDown", "sitIdle", "standUp"):  # seated, the hands come to the lap
        low = p[:, 1].min(); w = np.clip((low + .085 - p[:, 1]) / .07, 0, 1); lean = np.degrees(np.arccos(np.clip(R[:, I["spine_03"], 1, 1], -1, 1))); w = w * np.clip((lean[0] + 22 - lean) / 14, 0, 1) if clip == "standUp" else w; w = r.smooth(w * w * (3 - 2 * w), 0 if loops else 5); R = laps(R, p, who, w)
    if spec.get("bend"):
        R = bent(R, p, who, spec["bend"])
    if spec.get("ear"):
        R = to_ear(R, p, who, spec["ear"])
    if clean and clip not in HOLD:
        R = free_on(R, p, who, rest, clip in WHEEL or who == "woman" and clip in ("chairSit", "sitIdle"), lift=clip.startswith("crouch") and who == "man", rounds=8 if clip in ("sitDown", "standUp") else 3)
    q = r.locals_(R); q, p, _ = posture.mended("walk" if loops else "", q, p, True); q = r.locals_(r.globals_(q))
    if loops and spec.get("kit") and len(q) > 12 and clip not in touch.VEHICLES:
        q, p = healed(q, p)
    if loops:
        q[-1] = q[0] * np.where((q[-1] * q[0]).sum(-1, keepdims=True) < 0, -1, 1); p[-1] = p[0]
    return q, p, np.asarray(time, float), bool(loops)


def square(q, hip, who, level=-14.0, keep=.30):
    """Recorded shoulders sink with the recorded body; on ours they would droop. What hangs below the level of a person at rest comes up again. Arms keep their direction, busy hands their place."""
    ref = BODIES[who][0]; J = r.joints(ref); R = r.globals_(q); P = r.places(R, J, hip); C = R[:, I["spine_03"]]; up, front = C @ np.array([0, 1.0, 0]), C @ np.array([0, 0, 1.0]); full = [np.linalg.norm(J[I["forearm_l"]] - J[I["upperarm_l"]]) + np.linalg.norm(J[I["hand_l"]] - J[I["forearm_l"]])][0]
    for c, sg in (("l", 1), ("r", -1)):
        a, b, f, h = (I[n + c] for n in ("clavicle_", "upperarm_", "forearm_", "hand_")); v = P[:, b] - P[:, a]; at = np.degrees(np.arcsin(np.clip((v * up).sum(1) / np.linalg.norm(v, axis=1), -1, 1))); x = level - at; low = .5 * (x + np.sqrt(x * x + 4.0)) - .4; turn = np.radians(np.clip(low, 0, 14) * (1 - keep)); W = around(front, turn * sg); R[:, a] = W @ R[:, a]
        shift = np.einsum("nij,nj->ni", W, v) - v; far = np.linalg.norm(P[:, h] - P[:, b], axis=1) / full; free = np.clip((far - .90) / .07, 0, 1); free = r.smooth(free * free * (3 - 2 * free), 2)[:, None]; hand = [h] + fingers_of(c); own = R[:, hand].copy(); R = r.two_bones(R, J, hip, b, f, h, P[:, h] + shift * free, P[:, f] + shift); R[:, hand] = own
    out = r.locals_(R); out *= np.where((out * q).sum(-1, keepdims=True) < 0, -1, 1); return out


def write(who, clips):
    rest = rocket.kit(who)[1]; at, L = 0, []
    for n, (q, p, t, loops) in clips.items():
        L.append(dict(name=n, start=at, frames=len(q), seconds=float(t[-1]), loops=loops)); at += len(q)
    cat = lambda k: np.concatenate([c[k] for c in clips.values()]); size = pack.write(os.path.join(LIB, f"motion_{who}.people"), dict(rotation=np.round(r.unit(cat(0)) * 32767).astype("i2"), pelvis=cat(1).astype("f4"), time=cat(2).astype("f4")), kind="motion", clips=L, pelvis_rest=rest.tolist()); print(who, len(L), "clips", at, "frames", size)


def main(who=("man", "woman"), only=()):
    os.makedirs(KEEP, exist_ok=True)
    for w in who:
        out = {}
        for c in rocket.kit(w)[0]:
            f = os.path.join(KEEP, f"{w}_{c}.npz"); ready = os.path.join(READY, f"{w}_{c}.npz")
            if os.path.exists(ready):  # played by one actor, body and face together (performance.py)
                z = np.load(ready); n = len(z["q"]); q = z["q"].astype(float).reshape(n, 53, 4); out[c] = (q, z["hip"].astype(float), np.arange(n) / float(z["rate"]), bool(z["loops"])); continue
            if c in only or not only and not os.path.exists(f):
                q, p, t, loops = make(w, c); np.savez_compressed(f, q=q.astype("f4"), p=p.astype("f4"), t=t, loops=loops); print(w, c, len(q), "%.1f s" % t[-1], flush=True)
            if not os.path.exists(f):  # only some were asked for
                continue
            z = np.load(f); out[c] = (z["q"].astype(float), z["p"].astype(float), z["t"], bool(z["loops"]))
        out = {c: (square(q, p, w), p, t, loops) for c, (q, p, t, loops) in out.items()}
        if len(out) == len(rocket.kit(w)[0]):
            write(w, out)
        else:
            print(w, "not written:", len(out), "of", len(rocket.kit(w)[0]), "movements made")


if __name__ == "__main__":
    a = sys.argv[1:]; main([w for w in a if w in BODIES] or list(BODIES), [c for c in a if c not in BODIES])
