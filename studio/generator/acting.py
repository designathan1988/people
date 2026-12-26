"""Moments acted by real people (InterAct: body, fingers and face recorded together) as movements of the game.

A stretch is chosen where the end meets the beginning, set on the body, its feet put on the ground, its limbs kept out of the body, its two ends
melted into one. The face comes along as the 55 moves of ICT-FaceKit, counted from the actor's own resting face."""
import json
import os

import numpy as np

import paths
import retarget as r
import touch

HOME = os.path.join(paths.CACHE, "free", "moves"); I = r.I
ICT = "browDown_L browDown_R browInnerUp_L browInnerUp_R browOuterUp_L browOuterUp_R cheekPuff_L cheekPuff_R cheekRaiser_L cheekRaiser_R cheekSquint_L cheekSquint_R eyeBlink_L eyeBlink_R eyeLookDown_L eyeLookDown_R eyeLookIn_L eyeLookIn_R eyeLookOut_L eyeLookOut_R eyeLookUp_L eyeLookUp_R eyeSquint_L eyeSquint_R eyeWide_L eyeWide_R jawForward jawLeft jawOpen jawRight mouthClose mouthDimple_L mouthDimple_R mouthFrown_L mouthFrown_R mouthFunnel mouthLeft mouthLowerDown_L mouthLowerDown_R mouthPress_L mouthPress_R mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthSmile_L mouthSmile_R mouthStretch_L mouthStretch_R mouthUpperUp_L mouthUpperUp_R noseSneer_L noseSneer_R".split()
UPRIGHT = dict(pelvis=0, spine_01=.5, spine_02=1.5, spine_03=2.5, neck=8, head=3)  # degrees a relaxed person leans, bone by bone
REF = {"m": 8, "f": 0}


def tables():
    return json.load(open(os.path.join(HOME, "bias.json"))), {k: np.array(v) for k, v in json.load(open(os.path.join(HOME, "neutral.json"))).items()}


def recorded(take, a, b, sex, pad=20):
    """World turns, hips and face of a stretch, with `pad` frames before it."""
    B, N = tables(); who = take.split("_")[1]; rec = r.Recording(open(os.path.join(HOME, "interact", "bvhs", take + ".bvh")).read(), a - pad, b + 1); R, hip, _ = r.carry(rec, r.interact_map(), REF[sex])
    for k, t in UPRIGHT.items():  # the markers sat a little differently on every actor
        R[:, I[k]] = R[:, I[k]] @ r.about("X", np.array(np.radians(t - B[who][k])))
    face = np.load(os.path.join(HOME, "interact", "face_ict", take + ".npy"))[a - pad:b + 1] - N[who]; n = min(len(R), len(face)); hip[:, [0, 2]] -= hip[pad:, [0, 2]].mean(0); return R[:n], hip[:n], face[:n]


def slerp(p, q, k):
    p, q = r.to_quat(p), r.to_quat(q); q = q * np.where((p * q).sum(-1, keepdims=True) < 0, -1, 1); return r.to_mat(p * (1 - k) + q * k)


def looped(R, hip, face, pad=20):
    """The last frames run over into those before the first."""
    n = len(R) - pad; k = np.linspace(0, 1, pad + 1)[1:]; k = k * k * (3 - 2 * k); R2, h2, f2 = R[pad:].copy(), hip[pad:].copy(), face[pad:].copy(); L = lambda M: r.to_mat(r.locals_(M)); A, B = L(R[n:n + pad]), L(R[:pad])
    A = slerp(A, B, k[:, None, None]); q = r.to_quat(A); R2[n - pad:n] = r.globals_(q); h2[n - pad:n] = h2[n - pad:n] * (1 - k[:, None]) + hip[:pad] * k[:, None]; f2[n - pad:n] = f2[n - pad:n] * (1 - k[:, None]) + face[:pad] * k[:, None]; return R2, h2, f2


def steady(face):
    """Evens the camera's tremble, not the blinks and not the lips."""
    s = r.smooth(face, .8); lips = [ICT.index(x) for x in ("jawOpen", "eyeBlink_L", "eyeBlink_R", "mouthClose")]; s[:, lips] = face[:, lips]; return s


def moment(take, a, b, sex, seat=None, loop=True, clear=True):
    R, hip, face = recorded(take, a, b, sex); J = r.joints(REF[sex]); R, hip = r.grounded(R, J, hip, 30) if seat is None else seated(R, J, hip, seat)
    if loop:
        R, hip, face = looped(R, hip, face)
    else:
        R, hip, face = R[20:], hip[20:], face[20:]
    if clear:
        R = touch.freed(R, hip, REF[sex])
    return R, hip, steady(face)


def seated(R, J, hip, height):
    """On a chair: the hips rest at `height`, the thighs lie, the feet stand flat before it."""
    hip = hip.copy(); hip[:, 1] += height - np.median(hip[:, 1]); return r.grounded(R, J, hip, 30)
