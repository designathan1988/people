"""The full recordings of Microsoft Rocketbox (30 frames a second, with fingers) on the skeleton of the game.

The kit brings 61 of them thinned out, some to three frames a second. Where kit and recording show the same moment, the constant turn between their bones is read off; with it every other recording fits too."""
import functools
import json
import os
import sys

import numpy as np

import paths
import retarget as r

HOME = os.path.join(paths.CACHE, "free", "rocket"); I = r.I; F = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # Blender's Z up to Y up
SAME = {"m": ("talk", "m_gestic_talk_neutral_01"), "f": ("talk", "f_gestic_talk_neutral_01")}


def table():
    m = dict(pelvis="Pelvis", spine_01="Spine", spine_02="Spine1", spine_03="Spine2", neck="Neck", head="Head")
    for s in "lr":
        S = s.upper() + " "; m.update({"clavicle_" + s: S + "Clavicle", "upperarm_" + s: S + "UpperArm", "forearm_" + s: S + "Forearm", "hand_" + s: S + "Hand", "thigh_" + s: S + "Thigh", "calf_" + s: S + "Calf", "foot_" + s: S + "Foot", "toe_" + s: S + "Toe0"})
        m.update({f"{f}_0{k + 1}_{s}": f"{S}Finger{e}{k or ''}" for e, f in enumerate(r.FINGERS) for k in range(3)})
    return {k: "Bip01 " + v for k, v in m.items()}


def raw(name):
    z = np.load(os.path.join(HOME, "npz", name + ".npz")); at = {str(n): k for k, n in enumerate(z["names"])}; T = table(); pick = [at[T[n]] if n in T else -1 for n in r.NAMES]; G = z["G"].astype(float); R = np.tile(np.eye(3), (len(G), 53, 1, 1))
    for b, k in enumerate(pick):
        if k >= 0:
            m = G[:, k, :3, :3]; R[:, b] = F @ (m / np.linalg.norm(m, axis=1, keepdims=True))
    return R, G[:, at["Bip01 Pelvis"], :3, 3] @ F.T, float(z["rate"])


@functools.lru_cache(None)
def kit(who):
    """The thinned clips of the kit as they came: name -> (times, world turns, hips); and the hips at rest."""
    sys.path.insert(0, paths.KIT); import check_delivery as check; g = check.Glb(os.path.join(paths.KIT, "reference", who + "_all_clips.glb")); j = g.json; joints = j["skins"][0]["joints"]; bone = {n: i for i, n in enumerate(joints)}; out = {}
    for a in j["animations"]:
        t = q = p = None
        for ch in a["channels"]:
            s = a["samplers"][ch["sampler"]]; b = bone[ch["target"]["node"]]; v = g.read(s["output"])
            if ch["target"]["path"] == "rotation":
                t = g.read(s["input"])[:, 0]; q = np.tile(np.array([0, 0, 0, 1.0]), (len(t), 53, 1)) if q is None else q; q[:, b] = v
            elif r.NAMES[b] == "pelvis":
                p = v
        out[a["name"]] = (t.astype(float), r.globals_(q), np.repeat(p[:1], len(t), 0).astype(float) if len(p) != len(t) else p.astype(float))
    return out, -g.read(j["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4)[r.NAMES.index("pelvis"), 3, :3]


@functools.lru_cache(None)
def fitting(sex):
    clip, name = SAME[sex]; t, K, p = kit("man" if sex == "m" else "woman")[0][clip]; R, hip, rate = raw(name); i = np.clip(np.round(t * rate).astype(int), 0, len(R) - 1); D = np.einsum("tbji,tbjk->tbik", R[i], K); Q = np.zeros((53, 3, 3)); off = np.zeros(53)
    for b in range(53):  # the mean turn and how well it holds
        u, _, v = np.linalg.svd(D[:, b].sum(0)); Q[b] = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v; off[b] = np.degrees(np.arccos(np.clip((np.einsum("tij,ij->t", D[:, b], Q[b]) - 1) / 2, -1, 1))).max()
    k = np.ptp(p[:, 1]) / max(np.ptp(hip[i][:, 1]), 1e-6); return Q, off, k, (p - hip[i]).mean(0), np.abs((p - hip[i]) - (p - hip[i]).mean(0)).max()


def recording(name):
    """World turns (frames, 53, 3, 3), hips of the reference body, frames a second."""
    R, hip, rate = raw(name); Q, _, _, d, _ = fitting(name[0]); return R @ Q, hip + d, rate


if __name__ == "__main__":
    for s in "mf":
        Q, off, k, d, e = fitting(s); print(s, "worst degrees", off.max().round(2), r.NAMES[off.argmax()], "hips scale %.3f" % k, "shift", d.round(3), "left %.4f" % e)
