"""The acted movements: talk, listen, argue, angry, laugh, nervous as whole performances (body, fingers, head, gaze, blinks and face of one actor at the same moments),
and quieter stretches of real faces for all the other movements. Everything comes from BEAT, as it was recorded; see performance.py.

python3 build_acting.py -> <cache>/acted/<man|woman>_<clip>.npz (build_motion.py puts them into the movement library) and people/library/acting.people"""
import json
import os
import sys

import numpy as np

import core
import pack
import paths
import performance as p
import posture
import retarget as r
import touch
from acting import slerp

RATE, MODES, MELT = p.RATE, 28, 14
# clip: (man's take, first, last frame), (woman's)
WHOLE = dict(
    talk=(("1_wayne_1_2_2", 1412, 1721), ("6_carla_0_3_3", 146, 482)),
    listen=(("2_scott_1_3_3", 16970, 17183), ("6_carla_1_2_2", 12002, 12245)),
    argue=(("3_solomon_0_73_73", 722, 1043), ("21_ayana_0_73_73", 866, 1118)),
    angry=(("15_carlos_0_73_73", 1334, 1619), ("9_miranda_0_73_73", 422, 680)),
    laugh=(("1_wayne_0_65_65", 1148, 1382), ("21_ayana_0_65_65", 38, 359)),
    nervous=(("1_wayne_0_103_103", 1310, 1520), ("21_ayana_0_103_103", 302, 524)),
)
# faces alone; they run by themselves, every person at a moment of their own
FACES = dict(calm_man=("4_lawrence_0_81_81", 1095, 1515), calm_woman=("7_sophie_1_1_1", 17160, 17580), warm=("6_carla_1_2_2", 12240, 12660), joy=("20_li_0_65_65", 150, 570), tense=("15_carlos_0_111_111", 945, 1365),
             sad=("26_reamey_0_81_81", 880, 1240), surprise=("21_ayana_0_95_95", 250, 520), disgust=("21_ayana_0_111_111", 210, 470))
WARM = "look phone photo headphones walkCool walkStroll wave bag".split(); JOY = "cheer dance".split(); TENSE = "walkInjured runInjured".split()


def level(w):
    """The phone sat a little above or below the actor's eyes: the middle of the gaze is straight ahead, and lids that hung for that reason are open."""
    w = w.copy(); AT = {n: i for i, n in enumerate(p.N)}
    for S in ("Left", "Right"):
        for plus, minus in (("eyeLookUp", "eyeLookDown"), ("eyeLookOut", "eyeLookIn")):
            i, j = AT[plus + S], AT[minus + S]; v = w[:, i] - w[:, j]; v = v - np.median(v); w[:, i], w[:, j] = np.maximum(v, 0), np.maximum(-v, 0)
        i = AT["eyeBlink" + S]; q = np.percentile(w[:, i], 20); w[:, i] = np.clip((w[:, i] - q) / (1 - q), 0, 1)
    return w


def face(take, a, b, silent=False):
    w = level(p.everything(take)[a - MELT:b]); a, b = MELT, len(w)
    if silent:  # who says nothing keeps the lips together: what the phone reads there all the time is its error, what goes beyond is a swallow or a word
        for n in ("jawOpen", "mouthFunnel", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight", "mouthShrugUpper"):
            i = p.N.index(n); q = np.percentile(w[:, i], 80); w[:, i] = np.clip((w[:, i] - q) / (1 - q), 0, 1)
    k = np.linspace(0, 1, MELT + 1)[1:]; k = (k * k * (3 - 2 * k))[:, None]; o = w[a:b].copy(); o[-MELT:] = o[-MELT:] * (1 - k) + w[a - MELT:a] * k; return o


def body(take, a, b, sex):
    """The same frames of the body, its end melted into its beginning, its feet on the ground and its arms out of the clothes of grown-ups and children."""
    ref, small = (8, 14) if sex == "m" else (0, 6); J = r.joints(ref); R, hip = p.whole(take); R, hip = R[a - MELT:b].copy(), hip[a - MELT:b].copy(); hip[:, [0, 2]] -= hip[:, [0, 2]].mean(0); hip[:, 1] *= J[r.I["pelvis"]][1] / r.joints(8)[r.I["pelvis"]][1]; R, hip = r.grounded(R, J, hip, RATE)
    k = np.linspace(0, 1, MELT + 1)[1:]; k = k * k * (3 - 2 * k); L = lambda M: r.to_mat(r.locals_(M)); R2, h2 = R[MELT:].copy(), hip[MELT:].copy(); R2[-MELT:] = r.globals_(r.to_quat(slerp(L(R2[-MELT:]), L(R[:MELT]), k[:, None, None]))); h2[-MELT:] = h2[-MELT:] * (1 - k[:, None]) + hip[:MELT] * k[:, None]
    scale = r.joints(small)[r.I["pelvis"]] - J[r.I["pelvis"]]; s = r.joints(small)[r.I["pelvis"]][1] / J[r.I["pelvis"]][1]
    for _ in range(2):  # the same turns move both sizes
        R2 = touch.freed(R2, h2, ref); R2 = touch.freed(R2, J[r.I["pelvis"]] + scale + (h2 - J[r.I["pelvis"]]) * s, small)
    for who, h in ((ref, h2), (small, J[r.I["pelvis"]] + scale + (h2 - J[r.I["pelvis"]]) * s)):
        d = touch.measure(R2, h, who); print("   on body %2d" % who, {k: round(float(v.max()) * 100, 1) for k, v in d.items() if v.max() > .012 and k != "legs"})
    q = r.locals_(R2); return np.concatenate([q, q[:1] * np.where((q[:1] * q[-1:]).sum(-1, keepdims=True) < 0, -1, 1)]), np.concatenate([h2, h2[:1]])


def folding(w):
    """How deep the skin folds, as Person.folding in the page: the smile, the corner of the eye, the forehead, between the brows, the nose."""
    AT = {n: i for i, n in enumerate(p.N)}; v = lambda k: w[:, AT[k]]; both = lambda k: (v(k + "Left") + v(k + "Right")) / 2; c = lambda x: np.clip(x, 0, 1.15); smile = c(both("mouthSmile") * 1.1 + both("mouthUpperUp") * .5 + both("cheekSquint") * .35 + both("mouthStretch") * .3 - .12)
    return np.stack([smile, c(both("cheekSquint") * .7 + smile * .45 - .12), c(v("browInnerUp") * .55 + both("browOuterUp") * .65 - .08), c(both("browDown") * .85 - .08), np.maximum(c(both("noseSneer") * 1.1), smile * .15)], 1)


def squeezed(W, k):
    """The k modes that lose least of what the skin does: weights (T, 52) -> curves (T, k), modes (k, 52)."""
    names, M = core.expressions(); M = np.stack([M[names.index(n)] for n in p.N]).reshape(52, -1); C = M @ M.T; e, V = np.linalg.eigh(C + np.eye(52) * np.trace(C) * 1e-6); R, back = (V * np.sqrt(e)) @ V.T, (V / np.sqrt(e)) @ V.T; u, s, vt = np.linalg.svd(W @ R, full_matrices=False); q, b = u[:, :k] * s[:k], vt[:k] @ back
    d = (W - q @ b)[::16] @ M; far = np.linalg.norm(d.reshape(len(d), -1, 3), axis=2); return q, b, float(np.percentile(far.max(1), 95)) * 1000


if __name__ == "__main__":
    out = os.path.join(paths.CACHE, "acted"); os.makedirs(out, exist_ok=True); W, tracks, at, clips = [], [], 0, {}
    def add(name, w):
        global at
        W.append(w); tracks.append(dict(name=name, start=at, frames=len(w))); at += len(w)
    for clip, two in WHOLE.items():
        for who, cut in zip(("man", "woman"), two):
            add(clip + "_" + who, face(*cut)); print(clip, who, cut, "%.1f s" % ((cut[2] - cut[1]) / RATE), flush=True)
            if "faces" not in sys.argv:
                q, hip = body(*cut, who[0] if who == "man" else "f"); np.savez_compressed(os.path.join(out, who + "_" + clip + ".npz"), q=q.astype("f4"), hip=hip.astype("f4"), rate=RATE, loops=True)
        clips[clip] = dict(man=clip + "_man", woman=clip + "_woman", own=False)
    for name, cut in FACES.items():
        add(name, face(*cut, silent=name.startswith(("calm", "warm", "tense"))))
    W = np.concatenate(W); q, b, off = squeezed(W, MODES); qs, bs = np.abs(q).max() / 32700, np.abs(b).max() / 32700; print("frames", len(W), "modes", MODES, "largest error of 95 frames in 100: %.2f mm" % off)
    for c in json.load(open(os.path.join(paths.KIT, "reference", "clips.json"))):
        n = c["name"]; t = "warm" if n in WARM else "joy" if n in JOY else "tense" if n in TENSE else None; clips.setdefault(n, dict(man=t or "calm_man", woman=t or "calm_woman", own=True))
    print(pack.write(os.path.join(paths.PEOPLE, "library", "acting.people"), dict(basis=np.round(b / bs).astype("i2"), curves=np.round(q / qs).astype("i2"), folds=np.round(np.clip(folding(W) / 1.2, 0, 1) * 255).astype("u1")), kind="acting", rate=RATE, names=list(p.N), curve_step=float(qs), basis_step=float(bs), tracks=tracks, clips=clips))
