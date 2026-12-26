"""Puts recorded people (BVH files of several studios) on the skeleton of the game: body, fingers and feet.

A recording is read once, turned to face the viewer, carried over bone by bone, and its feet are set on the ground."""
import os

import numpy as np

import mh
import pack
import paths

NAMES, PARENTS = mh.bone_names(), mh.bone_parents()
I = {n: k for k, n in enumerate(NAMES)}
ORDER = []
while len(ORDER) < len(PARENTS):
    ORDER += [b for b in range(len(PARENTS)) if b not in ORDER and (PARENTS[b] < 0 or PARENTS[b] in ORDER)]
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def interact_map():
    m = dict(pelvis="Hips", spine_01="Spine1", spine_02="Spine2", spine_03="Spine3", neck="Neck", head="Head")
    for s, S in (("_l", "Left"), ("_r", "Right")):
        m.update({"clavicle" + s: S + "Shoulder", "upperarm" + s: S + "Arm", "forearm" + s: S + "ForeArm", "hand" + s: S + "Hand", "thigh" + s: S + "UpLeg", "calf" + s: S + "Leg", "foot" + s: S + "Foot", "toe" + s: S + "ToeBase"})
        m.update({f"{f}_0{k}{s}": f"{S}Hand{f.capitalize()}{k}" for f in FINGERS for k in (1, 2, 3)})
    return m


def snap_map():
    m = dict(pelvis="C_pelvis0001_bind_JNT", spine_01="C_spine0001_bind_JNT", spine_02="C_spine0002_bind_JNT", spine_03="C_spine0003_bind_JNT", neck="C_neck0001_bind_JNT", head="C_head_bind_JNT")
    for s in "lr":
        S = s.upper(); m.update({"clavicle_" + s: S + "_clavicle_bind_JNT", "upperarm_" + s: S + "_armUpper0001_bind_JNT", "forearm_" + s: S + "_armLower0001_bind_JNT", "hand_" + s: S + "_hand0001_bind_JNT",
                                 "thigh_" + s: S + "_legUpper0001_bind_JNT", "calf_" + s: S + "_legLower0001_bind_JNT", "foot_" + s: S + "_foot0001_bind_JNT", "toe_" + s: S + "_foot0002_bind_JNT"})
    return m


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def about(axis, a):
    c, s = np.cos(a), np.sin(a); o, l = np.zeros_like(c), np.ones_like(c)
    r = {"X": [l, o, o, o, c, -s, o, s, c], "Y": [c, o, s, o, l, o, -s, o, c], "Z": [c, -s, o, s, c, o, o, o, l]}[axis]
    return np.stack(r, -1).reshape(a.shape + (3, 3))


def least(a, b):
    """The smallest turn that takes direction a to direction b."""
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float)); v, c = np.cross(a, b), float(a @ b)
    if c < -.9999:
        w = unit(np.cross(a, [1.0, 0, 0] if abs(a[0]) < .9 else [0, 1.0, 0])); return 2 * np.outer(w, w) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + k + k @ k / (1 + c)


def to_quat(m):
    """Matrices to turns x, y, z, w."""
    t = np.stack([1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2], 1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]], -1); k = t.argmax(-1)
    a, b, c = m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]; d, e, f = m[..., 1, 0] + m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 2, 1] + m[..., 1, 2]
    q = np.where((k == 0)[..., None], np.stack([t[..., 0], d, e, a], -1), np.where((k == 1)[..., None], np.stack([d, t[..., 1], f, b], -1), np.where((k == 2)[..., None], np.stack([e, f, t[..., 2], c], -1), np.stack([a, b, c, t[..., 3]], -1))))
    return unit(q)


def to_mat(q):
    x, y, z, w = np.moveaxis(unit(q), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


class Recording:
    """A BVH file: names, parents, offsets, and for each frame the turn of every joint in the world."""

    def __init__(self, text, first=0, last=None):
        head, body = text.split("MOTION", 1); names, parent, off, chan, stack, skip = [], [], [], [], [], False
        for l in head.splitlines():
            w = l.split()
            if not w:
                continue
            if w[0] in ("ROOT", "JOINT"):
                parent.append(stack[-1] if stack else -1); names.append(w[1]); off.append([0, 0, 0]); chan.append([]); cur = len(names) - 1
            elif w[0] == "End":
                cur = None
            elif w[0] == "{":
                stack.append(cur)
            elif w[0] == "}":
                stack.pop(); cur = stack[-1] if stack else None
            elif w[0] == "OFFSET" and cur is not None:
                off[cur] = [float(x) for x in w[1:4]]
            elif w[0] == "CHANNELS" and cur is not None:
                chan[cur] = w[2:]
        lines = body.strip().splitlines(); self.rate = 1 / float(lines[1].split(":")[1]); rows = lines[2 + first:None if last is None else 2 + last]
        v = np.array([np.fromstring(r, sep=" ") for r in rows]); self.names, self.parent, self.off = names, parent, np.array(off); self.at = {n: k for k, n in enumerate(names)}; n = len(v); k = 0
        self.G = np.zeros((n, len(names), 3, 3)); self.root = np.zeros((n, 3))
        for j, c in enumerate(chan):
            R = np.broadcast_to(np.eye(3), (n, 3, 3))
            for x in c:
                if x.endswith("position"):
                    if j == 0:
                        self.root[:, "XYZ".index(x[0])] = v[:, k]
                else:
                    R = R @ about(x[0], np.radians(v[:, k]))
                k += 1
            self.G[:, j] = R if parent[j] < 0 else self.G[:, parent[j]] @ R
        self.rest = np.zeros((len(names), 3))
        for j in range(len(names)):
            self.rest[j] = self.off[j] + (self.rest[parent[j]] if parent[j] >= 0 else -self.off[j])
        self.P = np.zeros((n, len(names), 3))
        for j in range(len(names)):
            self.P[:, j] = self.root if parent[j] < 0 else self.P[:, parent[j]] + (self.G[:, parent[j]] @ self.off[j])


@__import__("functools").lru_cache(None)
def joints(ref):
    return pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % ref))[1]["joints"].astype(float)


def places(R, J, pelvis):
    """World places of the joints from the world turns."""
    P = np.zeros(R.shape[:2] + (3,))
    for b in ORDER:
        P[:, b] = J[b] if PARENTS[b] < 0 else pelvis if NAMES[b] == "pelvis" else P[:, PARENTS[b]] + (R[:, PARENTS[b]] @ (J[b] - J[PARENTS[b]]))
    return P


def smooth(x, sigma):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest") if sigma > 0 else x


def carry(rec, table, ref, turn=None):
    """World turns (frames, 53, 3, 3) and places of the pelvis on body `ref`; the first person seen faces +Z on average."""
    J = joints(ref); S = lambda n: rec.rest[rec.at[table[n]]]; left = unit((S("thigh_l") - S("thigh_r")) * [1, 0, 1]); up = np.array([0, 1.0, 0]); F = np.stack([left, up, np.cross(left, up)]); s = lambda a, b: F @ (S(b) - S(a)); o = lambda a, b: J[I[b]] - J[I[a]]
    Q = {n: np.eye(3) for n in NAMES}
    for c in "lr":
        for a, b in (("upperarm_", "forearm_"), ("thigh_", "calf_"), ("calf_", "foot_")):
            Q[a + c] = least(o(a + c, b + c), s(a + c, b + c))
        flat = np.array([1, 0, 1.0]); Q["foot_" + c] = Q["toe_" + c] = least(o("foot_" + c, "toe_" + c) * flat, s("foot_" + c, "toe_" + c) * flat)
        if "middle_01_" + c in table:
            def frame(f):
                a = unit(f("hand_" + c, "middle_01_" + c)); b = unit(np.cross(a, f("pinky_01_" + c, "index_01_" + c))); return np.stack([a, b, np.cross(a, b)], 1)
            H = frame(s) @ frame(o).T; Q["hand_" + c] = H; Q["forearm_" + c] = least(H @ o("forearm_" + c, "hand_" + c), s("forearm_" + c, "hand_" + c)) @ H
            for f in FINGERS:
                for k in (1, 2, 3):
                    n = f"{f}_0{k}_{c}"; a, b = (n, f"{f}_0{k + 1}_{c}") if k < 3 else (f"{f}_02_{c}", n); Q[n] = least(H @ o(a, b), s(a, b)) @ H
        else:  # palms to the ground with the arms out, as in every studio's first pose
            d = unit(s("upperarm_" + c, "hand_" + c)); a = unit(o("hand_" + c, "middle_01_" + c)); b = unit(np.cross(a, o("pinky_01_" + c, "index_01_" + c))); A = np.stack([a, b, np.cross(a, b)], 1); t = np.array([0, 0, 1.0]); b2 = unit(np.cross(d, t)); B = np.stack([d, b2, np.cross(d, b2)], 1)
            H = B @ A.T; Q["hand_" + c] = H; Q["forearm_" + c] = least(H @ o("forearm_" + c, "hand_" + c), d) @ H
            for f in FINGERS:
                for k in (1, 2, 3):
                    Q[f"{f}_0{k}_{c}"] = H
    n = len(rec.G); front = rec.G[:, rec.at[table["pelvis"]]] @ F.T @ np.array([0, 0, 1.0]); d = front.mean(0) if turn is None else turn; y = np.arctan2(d[0], d[2]); H = about("Y", np.array(-y)); R = np.broadcast_to(np.eye(3), (n, 53, 3, 3)).copy()
    for name in NAMES:
        src = table.get(name)
        if src is None and name.split("_")[0] in FINGERS:
            src = table["hand" + name[-2:]]
        if src is not None:
            R[:, I[name]] = H @ rec.G[:, rec.at[src]] @ F.T @ Q[name]
    leg = lambda f: np.linalg.norm(f("thigh_l", "calf_l")) + np.linalg.norm(f("calf_l", "foot_l")); k = leg(o) / leg(s); hip = (rec.P[:, rec.at[table["pelvis"]]] @ H.T) * k; hip[:, [0, 2]] -= hip[0, [0, 2]]
    return R, hip, k


def reach(l1, l2, bend):
    """How far a limb of two bones reaches that stays bent by so many degrees."""
    return np.sqrt(l1 ** 2 + l2 ** 2 + 2 * l1 * l2 * np.cos(np.radians(bend)))


def legs(R, J, pelvis, feet, turns, toes, knees):
    """Bends both legs so that the ankles come to `feet` (frames, 2, 3). A knee that is well bent keeps its way (`knees`: from the middle of the leg to the knee as it was); one that is almost straight, or was
    bent backwards by the recording, points where the foot does."""
    R = R.copy(); face = unit(R[:, I["pelvis"]] @ np.array([0, 0, 1.0]) * [1, 0, 1])
    for e, c in enumerate("lr"):
        a, b, f = I["thigh_" + c], I["calf_" + c], I["foot_" + c]; P = places(R, J, pelvis); out = unit(P[:, a] - feet[:, e]); go = unit(unit(turns[:, e, :, 2] * [1, 0, 1]) * .7 + face * .3); k = knees[:, e] - out * (knees[:, e] * out).sum(1, keepdims=True); far = np.linalg.norm(k, axis=1); own = np.clip((far - .02) / .05, 0, 1) * np.clip(((k * go).sum(1) / np.maximum(far, 1e-6) - .1) / .4, 0, 1)
        own = smooth(own * own * (3 - 2 * own), 1.5)[:, None]; pole = (P[:, a] + feet[:, e]) / 2 + unit(unit(k) * own + go * (1 - own)) * .3; R = two_bones(R, J, pelvis, a, b, f, feet[:, e], pole, 3.0); R[:, f] = turns[:, e]; R[:, I["toe_" + c]] = toes[:, e]
    return R


def two_bones(R, J, pelvis, a, b, f, want, pole=None, bend=8.0):
    """World turns of bones a and b so that the joint f reaches `want`, by the shortest way; the middle joint leans to `pole` if given and stays bent by `bend` degrees at least."""
    P = places(R, J, pelvis); A, B, C = P[:, a], P[:, b], P[:, f]; l1, l2 = np.linalg.norm(J[b] - J[a]), np.linalg.norm(J[f] - J[b]); d = want - A; L = np.clip(np.linalg.norm(d, axis=1), abs(l1 - l2) * 1.02 + 1e-4, reach(l1, l2, bend)); u = unit(d)
    m = (B if pole is None else pole) - A; m = m - u * (m * u).sum(1, keepdims=True); weak = np.linalg.norm(m, axis=1) < 1e-3; m[weak] = [0, 0, 1.0]; m = unit(m - u * (m * u).sum(1, keepdims=True))
    x = (l1 ** 2 + L ** 2 - l2 ** 2) / (2 * L); h = np.sqrt(np.maximum(l1 ** 2 - x ** 2, 0)); B2 = A + u * x[:, None] + m * h[:, None]; C2 = A + u * L[:, None]
    out = R.copy(); out[:, a] = turning(B - A, B2 - A) @ R[:, a]; out[:, b] = turning(C - B, C2 - B2) @ R[:, b]; return out


def turning(a, b):
    """Row by row the smallest turn from a to b."""
    a, b = unit(a), unit(b); v = np.cross(a, b); c = np.clip((a * b).sum(1), -.9999, 1); o = np.zeros(len(a)); K = np.stack([o, -v[:, 2], v[:, 1], v[:, 2], o, -v[:, 0], -v[:, 1], v[:, 0], o], 1).reshape(-1, 3, 3); return np.eye(3) + K + K @ K / (1 + c)[:, None, None]


def locals_(R):
    """Turns against the parent, as quaternions."""
    L = R.copy()
    for b in range(53):
        if PARENTS[b] >= 0:
            L[:, b] = np.swapaxes(R[:, PARENTS[b]], 1, 2) @ R[:, b]
    q = to_quat(L)
    for t in range(1, len(q)):
        q[t] *= np.where((q[t] * q[t - 1]).sum(1, keepdims=True) < 0, -1, 1)
    return q


def globals_(q):
    M = to_mat(q); R = np.empty_like(M)
    for b in ORDER:
        R[:, b] = M[:, b] if PARENTS[b] < 0 else R[:, PARENTS[b]] @ M[:, b]
    return R
