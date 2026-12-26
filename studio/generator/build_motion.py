"""The 61 movements of the game, for man, woman, boy and girl, from full recordings.

BOOK says for every movement which recording it comes from and which frames of it. Each is cut so that its end meets its beginning, stood upright, set on feet that carry (footing.py),
its hanging arms laid along the body, its hands where they have to be (hands.py), and every limb kept out of the body, the clothes and the other limbs (touch.py). Children play the recordings of
grown-ups, worked out on a child's body.
Usage: python3 build_motion.py [man|woman|boy|girl] [clip ...] -> people/library/motion_<who>.people (finished clips are kept in <cache>/moved; those that build_acting.py has put in <cache>/acted go first)"""
import json
import os
import sys

import numpy as np
from scipy.ndimage import minimum_filter1d

import acting
import calm
import footing
import hands
import laid
import pack
import paths
import posture
import retarget as r
import rocket
import touch
from hands import around, fingers_of, palm

I = r.I; KEEP = os.path.join(paths.CACHE, "moved"); LIB = os.path.join(paths.PEOPLE, "library"); READY = os.path.join(paths.CACHE, "acted")
BODY = dict(man=8, woman=0, boy=14, girl=6); ADULT = dict(man="man", woman="woman", boy="man", girl="woman")
GRASP = ("carDrive", "cabDrive", "motoRide", "motoStop", "bikePedal", "bikeStop"); SITS = ("sitDown", "sitIdle", "standUp", "eatIdle"); ROUND = ("start", "stop", "turnLeft", "turnRight", "turnLeft180", "turnRight180")  # these: the ground turns or gathers speed under them


def rb(name, a=None, b=None, fps=15):
    return dict(rocket=[(name, a, b)], fps=fps)


def chain(*parts, fps=15):
    return dict(rocket=list(parts), fps=fps)


KIT = dict(kit=True); STANDS = "idle look phone headphones bag photo read drink umbrella trolley wave knock workTable start stop turnLeft turnRight turnLeft180 turnRight180".split(); APART = dict(man=.165, woman=.125, boy=.140, girl=.115)
# who walks: hips and shoulders turn by this share of the recording, arms swing by this share, a round lasts this much longer; steps shorten with it, so that the ground keeps its speed. Metres each foot goes to the middle
PACE = dict(
    woman=dict(walk=(.55, .60, .89, -.015), walkN2=(.55, .60, .89, -.020), walkN1=(.78, 1, .92, 0), walkN3=(.85, 1, .90, .005), walkCool=(.80, 1, .93, 0), walkFast=(.75, .85, .95, 0), walkStroll=(1, 1, .95, .005), walkSlow=(.9, 1, .97, 0), walkInjured=(.7, .40, 1.25, 0), runInjured=(.8, 1, 1.08, 0)),
    man=dict(walk=(1, .9, 1, .015), walkN1=(1, 1, .97, .035), walkN3=(1, .9, 1, .015), walkFast=(1, 1, 1, .025), walkStroll=(1, 1, 1, .035), walkCool=(1, 1, 1, .02), walkN2=(1, 1, 1, .02), walkSlow=(1, 1, 1, .01), runInjured=(1, 1, 1.22, 0)))
STRIDE = {("woman", "walkInjured"): .80, ("woman", "runInjured"): .90, ("man", "runInjured"): .76}  # else as the round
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


# in a low car: how far along the thigh the wrists lie, how far the elbows stand out and hang down from the line between shoulder and wrist (metres)
KNEES = dict(man=(.93, .33, .03), woman=(.88, .20, .06), boy=(.93, .27, .02), girl=(.88, .30, .04))


def laps(R, hip, who, w=None, knee=False):
    """Hands of who sits lie on the thighs, by the share w of every frame: a man's straight ahead, a woman's nearer to each other and turned inwards. knee: low in a car the thighs rise before the belly: there they lie on the knees, the elbows up and out, see KNEES."""
    ref = BODY[who]; J = r.joints(ref); P = r.places(R, J, hip); R = R.copy(); w = np.ones(len(R)) if w is None else w; W = w[:, None]; lady = ADULT[who] == "woman"
    for c, sg in (("l", 1), ("r", -1)):
        hand, el, sh = I["hand_" + c], I["forearm_" + c], I["upperarm_" + c]; th, kn = J[I["thigh_" + c]], J[I["calf_" + c]]; Rt = R[:, I["thigh_" + c]]; reach = np.linalg.norm(J[el] - J[sh]) + np.linalg.norm(J[hand] - J[el]); on = w > .5
        steep = np.clip(float(np.median((Rt @ r.unit(kn - th))[on, 1])) / .5, 0, 1); first = ((.50 if c == "l" else .55) if lady else (.60 if c == "l" else .64)) + .12 * steep; first, out, drop = KNEES[who] if knee else (first, .08, .12); bent_ = int(round(float(np.median(np.degrees(2 * np.arccos(np.clip(np.abs(r.locals_(R)[:, I["calf_" + c], 3]), 0, 1))))))) if knee else 0
        for f in np.linspace(first, .16, 24):
            if np.linalg.norm(np.einsum("tij,j->ti", Rt, (kn - th) * f + [0, 0, .11]) + P[:, I["thigh_" + c]] - P[:, sh], axis=1)[on].max() < reach * (.90 + .075 * steep):
                break
        inward = .42 if lady else .22; own = [hand] + fingers_of(c); base = R
        for _ in range(3):  # the hand points as the forearm comes, no wrist is bent sideways more than it can be; on its way to the thigh it goes over it, not through
            turn, at, rests, _ = laid.laid(ref, c, round(float(f), 2), round(inward, 1), .022 if lady else .012, knee=bent_); want = np.einsum("tij,j->ti", Rt, at - th) + P[:, I["thigh_" + c]]; turn = Rt @ turn; go = P[:, hand] * (1 - W) + want * W + 4 * W * (1 - W) * (Rt @ np.array([sg * .03, 0, .07])); pole = (P[:, sh] + want) / 2 + np.array([sg * out, -drop, -.12])
            R = r.two_bones(base, J, hip, sh, el, hand, go, P[:, el] * (1 - W) + pole * W); come = np.einsum("tji,tj->ti", Rt, want - r.places(R, J, hip)[:, el])[on]; way = np.median(np.arctan2(-sg * come[:, 0], come @ r.unit(kn - th))); inward = float(np.clip(inward, way - .25, way + .15))
        old = base[:, own]; R[:, hand] = acting.slerp(old[:, 0], turn, W)
        for k, b in enumerate(fingers_of(c)):
            R[:, b] = acting.slerp(old[:, 1 + k], turn @ rests.get(r.NAMES[b], np.eye(3)), W)
    return R


SEAT = {"man": ("m_sit_chair_idle_neutral_01", 78, 484), "woman": ("f_sit_chair_idle_neutral_01", 710, 990)}
# a wheel as it stands before the hips: its middle, its radius, how far its top leans away (degrees), and where on it the hands lie (degrees from the top). The hands of the kit lie at fifty degrees on this same wheel, arms stretched out
WHEEL = dict(carDrive=((0, .33, .40), .185, 25, 97), cabDrive=((0, .26, .36), .22, 50, 80))


def vehicle(who, clip):
    """Who sits in or on something breathes and looks about a little; hands lie in the lap, or hold what there is to hold."""
    sex, ref = ADULT[who], BODY[who]; K, rest = rocket.kit(sex); t, G, p = K[clip]; J = r.joints(ref); hip0 = own(who, p[:1], rest)
    if clip == "bikePedal":
        R = r.globals_(posture.upright(clip, r.locals_(G))[0]); hip = own(who, p, rest); time = np.asarray(t, float)
    else:
        name, a, b = SEAT[sex]; R, h, _ = rocket.recording(name); R, _ = closed(R, h, a, b, 15); q = r.locals_(R)[::3]; n = len(q); q0 = posture.upright(clip, r.locals_(G[:1]))[0][0]; out = np.repeat(q0[None], n, 0)
        for bone, gain in (("spine_01", .5), ("spine_02", .6), ("spine_03", .6), ("neck", .8), ("head", .9)):  # only how the sitter moves, not how he sits
            k = I[bone]; mid = r.unit(np.median(q[:, k], 0)); d = posture.power(posture.times(posture.back(np.repeat(mid[None], n, 0)), q[:, k]), gain); out[:, k] = posture.times(np.repeat(q0[k][None], n, 0), d)
        out, _ = calm.quiet(out, np.zeros((n, 3)), .1, True); R = r.globals_(out); hip = np.repeat(hip0, n, 0); time = np.arange(n) / 10.0
    if clip not in GRASP:
        return laps(R, hip, who, knee=clip in ("carRide", "carRearRide")), hip, time
    P0, P = r.places(G[:1], J, hip0), r.places(R, J, hip); n = len(R)
    for c, sg in (("l", 1), ("r", -1)):
        hand = I["hand_" + c]; closed_ = K["motoRide"][1][0]; thumb = [closed_[hand].T @ closed_[I[f"thumb_0{k}_{c}"]] for k in (1, 2, 3)]
        if clip in WHEEL:
            mid, size, lean, at = WHEEL[clip]; k = J[I["pelvis"]][1] / rest[1]; lean, at = np.radians((lean, at)); up = np.array([0, np.cos(lean), np.sin(lean)]); bar = hip0[0] + (np.array(mid) + np.array([sg * np.sin(at), 0, 0]) * size + up * np.cos(at) * size) * k; along, index, elbow = np.array([-sg * .28, .02, .96]), up + [-sg * .25, 0, 0], np.array([sg * .12, -.22, -.04])
        else:  # a bar whose ends come back a little: the hand looks forwards and out, the elbow stands off
            a0, n0, _ = palm(J, c); size = np.linalg.norm(J[I["middle_01_" + c]] - J[hand]); bar = P0[0, hand] + G[0, hand] @ (a0 * size * .74 + n0 * size * .30); along, index, elbow = np.array([sg * .12, -.08, .98]), np.array([-sg, 0, .13]), np.array([sg * .06, -.20, -.10 if clip == "bikeStop" else -.05])
        R = hands.grasp(R, J, hip, c, np.repeat(bar[None], n, 0), along, index, (P[:, I["upperarm_" + c]] + bar) / 2 + elbow, thumb)
    return R, hip, time


def own(who, p, rest):
    """Places of the kit's hips on this body."""
    j = r.joints(BODY[who])[I["pelvis"]]; return j + (p - rest) * j[1] / rest[1]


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


def healed(q, p, reach=3.0):
    """The jolt where a ring closes, shared out among the frames around it. The last frame is the first."""
    from scipy.ndimage import gaussian_filter1d
    n = len(q) - 1; a, h = q[:n].copy(), p[:n]; m = n // 2; a = np.roll(a, m, 0); h = np.roll(h, m, 0)  # the seam in the middle
    for k in range(1, n):
        a[k] *= np.where((a[k] * a[k - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    w = np.exp(-((np.arange(n) - m) / reach) ** 2); a = r.unit(a * (1 - w[:, None, None]) + gaussian_filter1d(a, 1.6, axis=0) * w[:, None, None]); h = h * (1 - w[:, None]) + gaussian_filter1d(h, 1.6, axis=0) * w[:, None]; a, h = np.roll(a, -m, 0), np.roll(h, -m, 0); return np.concatenate([a, a[:1]]), np.concatenate([h, h[:1]])


EASE = dict(man=dict(upper=(5.5, -5), fore=(2.5, 13)), woman=dict(upper=(6, -6), fore=(8, 13)), boy=dict(upper=(8, -5), fore=(5, 14)), girl=dict(upper=(8.5, -6), fore=(9, 14)))  # degrees a hanging arm stands off: sideways, forwards


def tucked(R, hip, who, off=17.0, much=.88):
    """Who runs carries the elbows near the body and the hands loosely closed. A little of the recorded play of the fingers stays."""
    J = r.joints(BODY[who]); face = r.unit(R[:, I["pelvis"]] @ np.array([0, 0, 1.0]) * [1, 0, 1]); left = np.cross([0, 1.0, 0], face)
    for c, sg in (("l", 1), ("r", -1)):
        R = hands.shaped(R, J, c, hands.FIST, much); P = r.places(R, J, hip); a, e, h = (P[:, I[n + c]] for n in ("upperarm_", "forearm_", "hand_")); v = e - a; more = np.median(np.degrees(np.arctan2((v * left).sum(1) * sg, -v[:, 1]))) - off
        if more > 0:
            turn = around(face, np.full(len(R), -np.radians(more) * sg)); R = hands.put(R, J, hip, c, h + ((turn @ v[..., None])[..., 0] - v) * .45, None, a + (turn @ v[..., None])[..., 0])
    return R


def at_ease(R, hip, who, lower=3.0, walks=False):
    """Arms that hang, hang as in a person at rest: along the body, elbows behind, palms to the thighs, fingers half closed; shoulders down. What the arms do besides stays, and all of the swing of who walks."""
    J = r.joints(BODY[who]); R0 = R; R = R.copy(); P = r.places(R, J, hip); front = R[:, I["spine_03"]] @ np.array([0, 0, 1.0]); front[:, 1] = 0; front = r.unit(r.smooth(front, 4)); left = np.cross([0, 1.0, 0], front); up = np.array([0, 1.0, 0])
    for c, sg in (("l", 1), ("r", -1)):
        R[:, I["clavicle_" + c]] = around(front, np.full(len(R), -np.radians(lower) * sg)) @ R[:, I["clavicle_" + c]]; out = left * sg; J3 = [P[:, I[n + c]] for n in ("upperarm_", "forearm_", "hand_")]; u, f = r.unit(J3[1] - J3[0]), r.unit(J3[2] - J3[1])
        k = np.clip((-u[:, 1] - .68) / .14, 0, 1) * np.clip((-f[:, 1] - .64) / .18, 0, 1); k = r.smooth(k * k * (3 - 2 * k), 4) if not walks else np.ones(len(R))
        if k.max() < .05:
            continue
        rest = k > .6 if (k > .6).sum() > 8 else k >= np.sort(k)[-min(9, len(k))]; new = []
        for v, (side, fwd) in ((u, EASE[who]["upper"]), (f, EASE[who]["fore"])):
            a, b = (np.degrees(np.arctan2((v * w).sum(1), np.maximum(-v[:, 1], .2))) for w in (out, front)); a = np.radians(side + (.35 if walks else .5) * np.clip(a - np.median(a[rest]), -25, 25)); b = np.radians(b if walks else fwd + .5 * np.clip(b - np.median(b[rest]), -25, 25)); b = r.smooth(np.maximum(b, last + .24), 1.0) if walks and new else b; last = b; w = r.unit(out * np.tan(a)[:, None] + front * np.tan(b)[:, None] - up); new.append(r.unit(v * (1 - k[:, None]) + w * k[:, None]))
        u2, f2 = new; h, h2 = np.cross(u, f), np.cross(u2, f2); firm = np.clip((np.minimum(np.linalg.norm(h, axis=1), np.linalg.norm(h2, axis=1)) - .05) / .10, 0, 1)[:, None]
        frame = lambda v, h: np.stack([v, r.unit(h - v * (h * v).sum(1, keepdims=True)), np.cross(v, r.unit(h - v * (h * v).sum(1, keepdims=True)))], 2)
        h = r.unit(h) * firm - out * (1 - firm); h2 = r.unit(h2) * firm - out * (1 - firm); A, B = (frame(b, h2) @ np.swapaxes(frame(a, h), 1, 2) for a, b in ((u, u2), (f, f2))); far = lambda M: np.arccos(np.clip((np.trace(M, axis1=1, axis2=2) - 1) / 2, -1, 1)); lim = np.radians(40)
        calm = r.smooth(np.clip(1.6 - np.maximum(far(A), far(B)) / lim, 0, 1) * firm[:, 0], 3)[:, None]  # a straight arm has no plane of its own: then the shortest way
        A, B = (acting.slerp(r.turning(a, b), M, calm) for M, a, b in ((A, u, u2), (B, f, f2)))
        hand = [I["hand_" + c]] + fingers_of(c); R[:, I["upperarm_" + c]] = A @ R[:, I["upperarm_" + c]]; R[:, I["forearm_" + c]] = B @ R[:, I["forearm_" + c]]; R[:, hand] = B[:, None] @ R[:, hand]
        a0, n0, _ = palm(J, c); ax, n = R[:, I["hand_" + c]] @ a0, R[:, I["hand_" + c]] @ n0; want = -out * np.cos(.38) - front * np.sin(.38); want = r.unit(want - ax * (want * ax).sum(1, keepdims=True)); t = np.arctan2((np.cross(n, want) * ax).sum(1), (n * want).sum(1)); t = np.clip(np.median(t[rest]), -1.2, 1.2) * k
        R[:, hand] = around(ax, t)[:, None] @ R[:, hand]; R[:, I["forearm_" + c]] = around(f2, t * .5) @ R[:, I["forearm_" + c]]
        tip = r.unit(P[:, I["middle_03_" + c]] - P[:, I["middle_02_" + c]])[rest]; H = R0[rest, I["hand_" + c]]
        if np.degrees(np.median(np.arctan2((tip * (H @ n0)).sum(1), (tip * (H @ a0)).sum(1)))) > 60 and not walks:  # it holds something: the fist stays
            continue
        R = hands.shaped(R, J, c, hands.CURL, .85 * k)
    return R


def hung(R, hip, who, walks=False):
    """The hand of an arm that hangs is two or three centimetres from the thigh, and the whole arm brings it there: a forearm that stands off by itself seems to carry a bucket."""
    ref = BODY[who]; J = r.joints(ref); P = r.places(R, J, hip); R = R.copy(); _, skins, arms = touch.dressed(ref, touch.seated(R)); front = r.unit(r.smooth(R[:, I["pelvis"], :, 2] * [1, 0, 1], 4)); left = np.cross([0, 1.0, 0], front)
    for c, sg in (("l", 1), ("r", -1)):
        sh, el, wr = (P[:, I[n + c]] for n in ("upperarm_", "forearm_", "hand_")); u, f = r.unit(el - sh), r.unit(wr - el); A, B = np.linalg.norm(J[I["forearm_" + c]] - J[I["upperarm_" + c]]), np.linalg.norm(J[I["middle_01_" + c]] - J[I["forearm_" + c]]); k = footing.ramp(-u[:, 1], .80, .93) * footing.ramp(-f[:, 1], .70, .87)
        if k.max() < .3:
            continue
        a0, n0, _ = palm(J, c); tip = r.unit(P[:, I["middle_03_" + c]] - P[:, I["middle_02_" + c]]); H = R[:, I["hand_" + c]]
        if np.degrees(np.median(np.arctan2((tip * (H @ n0)).sum(1), (tip * (H @ a0)).sum(1))[k > .29])) > 90:  # it carries something
            continue
        side = lambda v: np.arctan2((v * left).sum(1) * sg, -v[:, 1]); a, b = side(u), side(f); held = [I["hand_" + c]] + fingers_of(c)
        R[:, held] = around(front, np.maximum(b - np.radians(9) - side(H @ a0), 0) * k * sg)[:, None] @ R[:, held]; P = r.places(R, J, hip)  # a wrist that hangs is hardly bent
        x = touch.posed(R, P, J, *arms["hand_" + c]); gap = np.full(len(R), 9.0)
        for name in ("thigh_" + c, "pelvis"):
            V, N, tree = skins[name]; o = I[name]; y = np.einsum("tij,tpi->tpj", R[:, o], x - P[:, o][:, None]) + J[o]; d, i = tree.query(y.reshape(-1, 3)); d = np.where(((y.reshape(-1, 3) - V[i]) * N[i]).sum(1) < -.6 * d, -d, d); gap = np.minimum(gap, d.reshape(y.shape[:2]).min(1))
        spare = 0 if walks else r.smooth(minimum_filter1d(np.clip(gap - .026, 0, .12), 9, mode="nearest"), 4); lean = np.minimum(b - a, np.radians(3.5)); want = A * np.sin(a) + B * np.sin(b) - spare; a2 = a.copy()
        for _ in range(4):
            a2 -= (A * np.sin(a2) + B * np.sin(a2 + lean) - want) / (A * np.cos(a2) + B * np.cos(a2 + lean))
        a2 = np.maximum(a2, np.minimum(a, np.radians(3))); k = r.smooth(k, 2); R[:, I["upperarm_" + c]] = around(front, (a2 - a) * k * sg) @ R[:, I["upperarm_" + c]]; low = [I["forearm_" + c], I["hand_" + c]] + fingers_of(c); R[:, low] = around(front, (a2 + lean - b) * k * sg)[:, None] @ R[:, low]
    return R


def bent(R, hip, who, c):
    """An arm that rises or sinks does it with the elbow bent: stretched out flat it would salute."""
    J = r.joints(BODY[who]); P = r.places(R, J, hip); a, e, h = (P[:, I[n + c]] for n in ("upperarm_", "forearm_", "hand_")); full = np.linalg.norm(e - a, axis=1) + np.linalg.norm(h - e, axis=1); v = h - a; far = np.linalg.norm(v, axis=1); y = v[:, 1] / far; k = np.clip((far / full - .74) / .16, 0, 1) * np.clip((y + .80) / .35, 0, 1) * np.clip((.95 - y) / .35, 0, 1); k = r.smooth(k, 2)[:, None]
    hand = [I["hand_" + c]] + fingers_of(c); keep = R[:, hand]; out = r.two_bones(R, J, hip, I["upperarm_" + c], I["forearm_" + c], I["hand_" + c], a + v * (1 - .26 * k), e - np.array([0, .10, 0]) * k); out[:, hand] = keep; return out


def to_ear(R, hip, who, c):
    """The hand that is raised to the head touches the ear."""
    J = r.joints(BODY[who]); P = r.places(R, J, hip); sg = 1 if c == "l" else -1; ear = P[:, I["head"]] + R[:, I["head"]] @ np.array([sg * .078, .055, .005]); m = P[:, I["middle_01_" + c]]; k = np.clip((P[:, I["hand_" + c], 1] - P[:, I["upperarm_" + c], 1] + .03) / .14, 0, 1); k = r.smooth(k * k * (3 - 2 * k), 2); v = ear - m; far = np.linalg.norm(v, axis=1, keepdims=True); go = v / far * np.maximum(far - .085, 0) * k[:, None]
    hand = [I["hand_" + c]] + fingers_of(c); keep = R[:, hand]; out = r.two_bones(R, J, hip, I["upperarm_" + c], I["forearm_" + c], I["hand_" + c], P[:, I["hand_" + c]] + go); out[:, hand] = keep; return out


def pass_by(R, hip, who, most=.032):
    """Legs that would go through each other give way: the one in the air swings round the one that stands, two that stand share the way."""
    ref = BODY[who]; J = r.joints(ref); P = r.places(R, J, hip); feet = P[:, [I["foot_l"], I["foot_r"]]]; up = np.clip(.5 + (feet[:, 0, 1] - feet[:, 1, 1]) / .05, 0, 1); knees = P[:, [I["calf_l"], I["calf_r"]]]; turns = R[:, [I["foot_l"], I["foot_r"]]]; toes = R[:, [I["toe_l"], I["toe_r"]]]; O = np.zeros((len(R), 2, 3)); out, least, best = R, 1.0, R
    left = R[:, I["pelvis"]] @ np.array([1.0, 0, 0]) * .5 + r.unit((feet[:, 0] - feet[:, 1] + knees[:, 0] - knees[:, 1]) * [1, 0, 1]) * .5; left[:, 1] = 0; left = r.unit(r.smooth(left, 3))
    for _ in range(8):
        d, w = touch.leg_in_leg(out, hip, ref, True); w = w * [1, 0, 1]; w = r.unit(w + left * .5 * (np.linalg.norm(w, axis=1, keepdims=True) > 0)); d = np.maximum(d - .008, 0); step = w * d[:, None]
        if d.max() < least:
            least, best = d.max(), out
        if d.max() < .003:
            break
        O[:, 0] += step * up[:, None]; O[:, 1] -= step * (1 - up)[:, None]; out = R
        for e, c in enumerate("lr"):
            go = touch.widen(O[:, e], min(2.5, len(R) / 8)); go = go * np.minimum(1, most / np.maximum(np.linalg.norm(go, axis=1, keepdims=True), 1e-6)); out = r.two_bones(out, J, hip, I["thigh_" + c], I["calf_" + c], I["foot_" + c], feet[:, e] + go, knees[:, e] + go, 3.0); out[:, I["foot_" + c]] = turns[:, e]; out[:, I["toe_" + c]] = toes[:, e]
    return best


def free_on(R, hip, who, hold=False, rounds=3, lift=False):
    """Limbs out of the body and out of each other."""
    for _ in range(rounds):
        R = touch.freed(R, hip, BODY[who], keep_hands=hold, lift=lift)
        if max(v.max() for n, v in touch.measure(R, hip, BODY[who]).items() if n != "legs") < .010:
            break
    return R


def toned(R, hip, trunk, arms):
    """Hips and shoulders turn, arms swing by such a share of what was recorded."""
    R, hip = R.copy(), hip.copy(); S = R.copy(); low = [I[b] for b in ("pelvis", "spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r")]
    for bones, k in ((low, trunk), ([I["neck"]], (1 + trunk) / 2), ([I[n + c] for n in ("upperarm_", "forearm_", "hand_") for c in "lr"], arms)):
        for b in bones:
            u, _, v = np.linalg.svd(S[:-1, b].sum(0)); m = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v; q = posture.power(r.to_quat(m.T @ S[:, b]), k); new = m @ r.to_mat(q); D = new @ np.swapaxes(S[:, b], 1, 2); R[:, b] = new
            if b in (I["hand_l"], I["hand_r"]):
                f = fingers_of(r.NAMES[b][-1]); R[:, f] = D[:, None] @ S[:, f]
    mid = hip[:-1].mean(0); hip = mid + (hip - mid) * np.array([trunk, trunk, 1]); return R, hip


def source(who, clip, loops):
    """The recording of a movement: local turns, hips on this body, times."""
    sex = ADULT[who]; K, rest = rocket.kit(sex); t, G, p = K[clip]; spec = BOOK[sex].get(clip, KIT)
    if spec.get("kit"):
        q, p, _ = posture.mended(clip, r.locals_(G), p.copy(), loops); time = np.asarray(t, float)
    else:
        parts = spec["rocket"]; fps = spec["fps"]
        if len(parts) == 1 and (parts[0][1] or 0) >= 15 and loops:
            n, a, b = parts[0]; R, h, _ = rocket.recording(n); R, h = closed(R, h, a, b, 15); q = r.locals_(R)
        else:
            q, h = joined(parts)
            if loops:
                q, h = healed(*ringed(q, h, 18), reach=5.0)
        h = h + p[0] - h[0]
        if not loops:  # ends where the game's own movement ends
            end = p[-2]; k = np.linspace(0, 1, len(h))[:, None]; h = h + (end - h[-1]) * k * k * (3 - 2 * k)
        step = max(1, round(30 / fps)); i = np.arange(0, len(q), step); i = np.unique(np.append(i[:-1] if len(i) > 1 and i[-1] != len(q) - 1 and len(q) - 1 - i[-1] < step else i, len(q) - 1)); q, p, time = q[i], h[i], i / 30.0
    q = r.locals_(r.globals_(posture.upright(clip, q)[0])); p = own(who, p, rest)
    if len(q) > 12:
        q, p, _ = posture.mended("walk" if loops else "", q, p, True)
    if loops and spec.get("kit") and len(q) > 12:
        q, p = healed(q, p)
    if clip in calm.REST and len(q) > 20:
        q, p = calm.quiet(q, p, float(np.median(np.diff(time))), loops)
    if loops:
        q[-1] = q[0] * np.where((q[-1] * q[0]).sum(-1, keepdims=True) < 0, -1, 1); p[-1] = p[0]
    return q, p, time, spec


LOOPS = {c["name"]: bool(c["loops"]) for c in json.load(open(os.path.join(paths.KIT, "reference", "clips.json")))}


def make(who, clip):
    """One movement: local turns, hips, times, loops."""
    sex, ref = ADULT[who], BODY[who]; J = r.joints(ref); size = J[I["pelvis"]][1] / r.joints(BODY[sex])[I["pelvis"]][1]; loops = LOOPS[clip]
    if clip in touch.VEHICLES + ("chairSit",):
        R, p, time = vehicle(who, clip)
        if clip not in GRASP:
            n = len(R) - 1; ring = np.arange(-45, n + 46) % n; R = hands.able(free_on(R[ring], p[ring], who, True, 1), J)[45:46 + n]
        return finished(R, p, time, loops, J)
    q, p, time, spec = source(who, clip, loops); walks = clip.startswith(("walk", "run")) and clip != "walkRest"; trunk, arms, longer, near = PACE[sex].get(clip, (1, 1, 1, 0)); runs = clip.startswith("run")
    if spec.get("idle"):  # an arm that only got in the way hangs as when idle
        f = np.load(os.path.join(KEEP, f"{who}_idle.npz")); arm = [I[n + spec["idle"]] for n in ("clavicle_", "upperarm_", "forearm_", "hand_")] + fingers_of(spec["idle"]); x = np.linspace(0, len(f["q"]) - 1.001, len(q)); a = x.astype(int); m = (x - a)[:, None, None]; g = f["q"].astype(float); q[:, arm] = r.unit(g[a][:, arm] * (1 - m) + g[a + 1][:, arm] * m)
    R = r.globals_(q); step = float(np.median(np.diff(time)))
    if runs:  # the kit's hips drop in one picture when a foot comes down
        p[:-1, 1] = np.fft.irfft(np.fft.rfft(p[:-1, 1]) * np.exp(-.5 * (2 * np.pi * np.fft.rfftfreq(len(p) - 1) * 1.2) ** 2), len(p) - 1); p[-1] = p[0]
    if trunk != 1 or arms != 1:
        R, p = toned(R, p, trunk, arms)
    stands = clip in STANDS; R = R if walks else pass_by(R, p, who)
    if clip != "walkRest":
        R, p = footing.planted(R, p, ref, step, loops, walk=walks, pin=clip not in ROUND, apart=APART[who] if stands else None, turnout=9.0 if stands else None, inwards=near * size, stride=STRIDE.get((sex, clip), longer), seat=clip in SITS, straight=12.0 if runs else 3.2, lift=.005 if clip == "walkShuffle" else .016, low=.040 if clip == "runInjured" and sex == "woman" else .090 if clip.startswith("crouch") else None)
        R = pass_by(R, p, who) if walks else R
    time = time * longer
    n = len(R) - 1; pad = 0 if not loops or clip == "eatIdle" else 12 if walks else 45; ring = np.arange(-pad, n + pad + 1) % n if pad else np.arange(n + 1); R, p = R[ring], p[ring]  # what follows looks beyond both ends, or the ring has a seam
    if runs:
        R = tucked(R, p, who, 17.0 if sex == "man" else 15.0) if clip == "run" else hands.shaped(hands.shaped(R, J, "l", hands.CURL, .8), J, "r", hands.CURL, .8)
    elif clip not in ("sitIdle", "eatIdle"):
        R = at_ease(R, p, who, walks=walks)
    R = r.globals_(square(r.locals_(R), p, who)); P = r.places(R, J, p); busy = .95 * np.clip((P[:, I["hand_r"], 1] - P[:, I["forearm_r"], 1]) / (.10 * size) + 1, 0, 1)  # the right hand holds something as long as it is up
    if clip in SITS[:3]:  # seated, the hands come to the lap
        w = np.clip((p[:, 1].min() + .085 * size - p[:, 1]) / (.07 * size), 0, 1); lean = np.degrees(np.arccos(np.clip(R[:, I["spine_03"], 1, 1], -1, 1))); w = w * np.clip((lean[0] + 22 - lean) / 14, 0, 1) if clip == "standUp" else w; w = np.maximum.accumulate(w) if clip == "sitDown" else w; R = laps(R, p, who, r.smooth(w * w * (3 - 2 * w), 0 if loops else 5))
    if spec.get("bend"):
        R = bent(R, p, who, spec["bend"])
    if spec.get("ear"):
        R = to_ear(R, p, who, spec["ear"])
    if clip == "phone":
        R = hands.shaped(R, J, "r", hands.PHONE, busy)
    if clip == "drink":
        R = hands.to_mouth(hands.shaped(R, J, "r", hands.CUP, busy), J, p, "r")
    if clip == "eatIdle":
        f = R[:, I["pelvis"]] @ np.array([0, 0, 1.0]); h = R[:, I["head"]] @ np.array([0, 0, 1.0]); away = r.smooth(np.abs(np.arctan2(h[:, 0], h[:, 2]) - np.arctan2(f[:, 0], f[:, 2])), 8); at = [time[a + int(np.argmin(away[a:b]))] for a, b in ((int(len(R) * .14), int(len(R) * .36)), (int(len(R) * .55), int(len(R) * .80)))]; R = hands.bites(R, J, p, "r", time, at)  # when the head looks at the plate
    if clip == "dance" and sex == "woman":
        R = hands.akimbo(R, J, p, "l")
    R = hands.able(free_on(hands.able(R, J), p, who, clip == "sitIdle", lift=clip.startswith("crouch"), rounds=8 if clip in ("sitDown", "standUp") else 3), J)
    if not runs and clip not in ("sitIdle", "eatIdle"):
        R = hung(R, p, who, walks)
    R, p = R[pad:pad + n + 1], p[pad:pad + n + 1]
    if who == "girl" and clip.startswith("crouch"):  # her knees come up to her arms, which found no good way round them: they do what the woman's do
        q = make("woman", clip)[0]; own = r.locals_(R); arm = [I[b + c] for b in ("clavicle_", "upperarm_", "forearm_", "hand_") for c in "lr"] + fingers_of("l") + fingers_of("r"); own[:, arm] = q[:, arm]; R = hands.able(free_on(r.globals_(own), p, who, rounds=1), J)
    return finished(R, p, time, loops, J)


def finished(R, p, time, loops, J):
    """Local turns without leaps in the arms, the ring closed."""
    q = r.locals_(R)
    if len(q) > 12:
        arm = [I[n + c] for n in ("clavicle_", "upperarm_", "forearm_", "hand_") for c in "lr"] + fingers_of("l") + fingers_of("r"); q[:, arm] = posture.mended("walk" if loops else "", q, p, True)[0][:, arm]
    if loops:
        q[-1] = q[0] * np.where((q[-1] * q[0]).sum(-1, keepdims=True) < 0, -1, 1); p[-1] = p[0]
    return q, p, np.asarray(time, float), loops


def square(q, hip, who, level=-14.0, keep=.30):
    """Recorded shoulders sink with the recorded body; on ours they would droop. What hangs below the level of a person at rest comes up again. Arms keep their direction, busy hands their place."""
    J = r.joints(BODY[who]); R = r.globals_(q); P = r.places(R, J, hip); C = R[:, I["spine_03"]]; up, front = C @ np.array([0, 1.0, 0]), C @ np.array([0, 0, 1.0]); full = [np.linalg.norm(J[I["forearm_l"]] - J[I["upperarm_l"]]) + np.linalg.norm(J[I["hand_l"]] - J[I["forearm_l"]])][0]
    for c, sg in (("l", 1), ("r", -1)):
        a, b, f, h = (I[n + c] for n in ("clavicle_", "upperarm_", "forearm_", "hand_")); v = P[:, b] - P[:, a]; at = np.degrees(np.arcsin(np.clip((v * up).sum(1) / np.linalg.norm(v, axis=1), -1, 1))); x = level - at; low = .5 * (x + np.sqrt(x * x + 4.0)) - .4; turn = np.radians(np.clip(low, 0, 14) * (1 - keep)); W = around(front, turn * sg); R[:, a] = W @ R[:, a]
        shift = np.einsum("nij,nj->ni", W, v) - v; far = np.linalg.norm(P[:, h] - P[:, b], axis=1) / full; free = np.clip((far - .90) / .07, 0, 1); free = r.smooth(free * free * (3 - 2 * free), 2)[:, None]; hand = [h] + fingers_of(c); own = R[:, hand].copy(); R = r.two_bones(R, J, hip, b, f, h, P[:, h] + shift * free, P[:, f] + shift); R[:, hand] = own
    out = r.locals_(R); out *= np.where((out * q).sum(-1, keepdims=True) < 0, -1, 1); return out


def write(who, clips):
    rest = r.joints(BODY[who])[I["pelvis"]]; at, L = 0, []
    for n, (q, p, t, loops) in clips.items():
        L.append(dict(name=n, start=at, frames=len(q), seconds=float(t[-1]), loops=loops)); at += len(q)
    cat = lambda k: np.concatenate([c[k] for c in clips.values()]); size = pack.write(os.path.join(LIB, f"motion_{who}.people"), dict(rotation=np.round(r.unit(cat(0)) * 32767).astype("i2"), pelvis=cat(1).astype("f4"), time=cat(2).astype("f4")), kind="motion", clips=L, pelvis_rest=rest.tolist(), calm=True); print(who, len(L), "clips", at, "frames", size)


def one(job):
    w, c = job; q, p, t, loops = make(w, c); np.savez_compressed(os.path.join(KEEP, f"{w}_{c}.npz"), q=q.astype("f4"), p=p.astype("f4"), t=t, loops=loops); print(w, c, len(q), "%.1f s" % t[-1], flush=True)


def main(who=tuple(BODY), only=()):
    from multiprocessing import Pool
    os.makedirs(KEEP, exist_ok=True); names = list(rocket.kit("man")[0]); ready = lambda w, c: os.path.join(READY, f"{w}_{c}.npz"); jobs = [(w, c) for c in names for w in who if not os.path.exists(ready(w, c)) and (c in only or not only and not os.path.exists(os.path.join(KEEP, f"{w}_{c}.npz")))]; jobs.sort(key=lambda j: j[1] != "idle")
    with Pool(int(os.environ.get("CORES", 3))) as pool:
        first = [j for j in jobs if j[1] == "idle"]; pool.map(one, first, 1); pool.map(one, jobs[len(first):], 1)
    for w in who:
        out = {}
        for c in names:
            if os.path.exists(ready(w, c)):  # played by one actor, body and face together (build_acting.py)
                z = np.load(ready(w, c)); out[c] = (z["q"].astype(float), z["hip"].astype(float), np.arange(len(z["q"])) / float(z["rate"]), bool(z["loops"]))
            elif os.path.exists(os.path.join(KEEP, f"{w}_{c}.npz")):
                z = np.load(os.path.join(KEEP, f"{w}_{c}.npz")); out[c] = (z["q"].astype(float), z["p"].astype(float), z["t"], bool(z["loops"]))
        if len(out) == len(names):
            write(w, out)
        else:
            print(w, "not written:", len(out), "of", len(names), "movements made")


if __name__ == "__main__":
    a = sys.argv[1:]; main([w for w in a if w in BODY] or list(BODY), [c for c in a if c not in BODY])
