"""Whole performances: body, fingers, head, gaze, blinks and face of one actor at the same moments (BEAT: Vicon and iPhone ARKit, 30 speakers, 8 feelings).

The 51 face numbers are Apple's blend shape coefficients: 0 is the resting face, 1 the whole move, and the scan's moves carry the same names, so they are laid on as they are.
Only what a speaker's face reads at rest is taken off, and nothing is limited, smoothed or added."""
import functools
import json
import os

import numpy as np

import core
import paths
import retarget as r

HOME = os.path.join(paths.CACHE, "free", "moves", "beat"); N = core.ARKIT; RATE = 30


def bones():
    m = r.interact_map(); m["neck"] = "Neck"
    return m


@functools.lru_cache(8)
def face(take):
    d = json.load(open(os.path.join(HOME, take + ".json"))); w = np.array([f["weights"] for f in d["frames"]], "f4"); out = np.zeros((len(w), 52), "f4")
    for i, n in enumerate(d["names"]):
        out[:, N.index(n)] = w[:, i]
    return out


@functools.lru_cache(None)
def rest(speaker):
    """What the phone reads on this actor's quiet face: the low end of the calm take. Blinks and glances have none."""
    calm = [t for t in sorted(os.listdir(HOME)) if t.startswith(speaker + "_") and t.endswith(".json")]; q = np.min([np.percentile(face(t[:-5]), 15, axis=0) for t in ([speaker + "_0_1_1.json"] if speaker + "_0_1_1.json" in calm else calm)], axis=0); q[[i for i, n in enumerate(N) if n.startswith(("eyeLook", "eyeBlink"))]] = 0; return q


def acted(take, start, seconds):
    """The 52 moves, 30 a second, from `start` seconds on."""
    w = face(take); q = rest("_".join(take.split("_")[:2])); t = (start + np.arange(int(round(seconds * RATE)) + 1) / RATE) * 60; i = np.clip(np.floor(t).astype(int), 0, len(w) - 2); k = (t - i)[:, None]; v = w[i] * (1 - k) + w[i + 1] * k
    return np.clip((v - q) / (1 - q + 1e-6), 0, 1)


def body(take, start, seconds, sex):
    """World turns and hips at the same moments."""
    text = open(os.path.join(HOME, take + ".bvh")).read(); head, rows = text.split("MOTION", 1); rows = rows.strip().splitlines(); step = float(rows[1].split(":")[1]); first = 2 + int(round(start / step)); every = int(round(1 / RATE / step)); pick = rows[first:first + int(round(seconds * RATE)) * every + 1:every]
    rec = r.Recording(head + "MOTION\nFrames: %d\nFrame Time: %f\n" % (len(pick), 1 / RATE) + "\n".join(pick)); table = {k: v for k, v in bones().items() if v in rec.at}; ref = 8 if sex == "m" else 0; R, hip, _ = r.carry(rec, table, ref); return R, hip


UPRIGHT = dict(pelvis=0, spine_01=.5, spine_02=1.5, spine_03=2.5, neck=7, head=6.5)  # degrees a relaxed person leans, bone by bone; the head as posture.LEVEL


@functools.lru_cache(4)
def whole(take):
    """A take at 30 frames a second on the skeleton: faces us, stands upright (the markers sat a little differently on every actor). Kept, so that the big recording may go."""
    kept = os.path.join(HOME, "whole", take + ".npz")
    if os.path.exists(kept):
        z = np.load(kept); return r.globals_(z["q"] / 32767.0), z["hip"].astype(float)
    n = len(face(take)) // 2 - 2; R, hip = body(take, 0, n / RATE, "m"); I = r.I; f = R[:, I["pelvis"]] @ [0, 0, 1.0] + R[:, I["spine_03"]] @ [0, 0, 1.0]; f[:, 1] = 0; f /= np.linalg.norm(f, axis=1, keepdims=True); m = np.median(f, axis=0); H = r.about("Y", np.array(-np.arctan2(m[0], m[2]))); R, hip, f = H @ R, hip @ H.T, f @ H.T
    side = np.cross([0, 1.0, 0], f)

    def lean(R, axis, a):
        c, s = np.cos(a), np.sin(a); K = np.zeros((len(R), 3, 3)); K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -axis[:, 2], axis[:, 1], axis[:, 2], -axis[:, 0], -axis[:, 1], axis[:, 0]; return (np.eye(3) + s * K + (1 - c) * K @ K) @ R
    for b, want in UPRIGHT.items():  # forwards, and to neither side
        v = R[:, I[b], :, 1]; R[:, I[b]] = lean(R[:, I[b]], side, np.radians(want - np.median(np.degrees(np.arctan2((v * f).sum(1), v[:, 1])))))
        v = R[:, I[b], :, 1]; R[:, I[b]] = lean(R[:, I[b]], f, np.median(np.arctan2((v * side).sum(1), v[:, 1])))
    os.makedirs(os.path.dirname(kept), exist_ok=True); np.savez_compressed(kept, q=np.round(r.locals_(R) * 32767).astype("i2"), hip=hip.astype("f4")); return R, hip


def everything(take):
    """Face of the whole take at 30 a second, frame for frame with whole()."""
    w = face(take); q = rest("_".join(take.split("_")[:2])); return np.clip((w[::2] - q) / (1 - q + 1e-6), 0, 1)
