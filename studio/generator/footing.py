"""Feet that carry: where a foot rests it stands still on the ground, knees bend forwards, and the body stays over its feet.

A recorded foot slides, floats, sinks and jumps a little. Here every stretch in which it carries is held to one place of the ground (which goes by under
who walks on the spot); between two such places it goes from one to the next with the recorded step."""
import functools
import os

import numpy as np
from scipy.ndimage import binary_closing, binary_opening, distance_transform_edt, gaussian_filter1d, label, maximum_filter1d

import pack
import paths
import retarget as r

I = r.I; UP = np.array([0, 1.0, 0]); FEET, TOES, KNEES, HIPS = ([I[n + c] for c in "lr"] for n in ("foot_", "toe_", "calf_", "thigh_"))


@functools.lru_cache(None)
def sole(ref):
    """Points under each shoe at rest (heel, both sides of the ball, tip), the ankle and the joint of the toes."""
    B = pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % ref))[1]["points"].astype(float); J = r.joints(ref); out = []
    for c, sg in (("l", 1), ("r", -1)):
        f = B[(B[:, 1] < .03) & (B[:, 0] * sg > 0)]; a, b = f[:, 2].min(), f[:, 2].max(); ball = a + (b - a) * .72; x = f[np.abs(f[:, 2] - ball) < .012, 0]; m = np.median(f[f[:, 2] < a + .03, 0])
        out.append((np.array([[m, 0, a + .008], [x.min() + .006, 0, ball], [x.max() - .006, 0, ball], [x.mean(), .006, b + .003]]), J[I["foot_" + c]], J[I["toe_" + c]]))
    return out


def under(F, T, A, ref):
    """Places of those points (frames, 2 feet, 4, 3) from the turns of feet and toes and the places of the ankles."""
    out = np.zeros((len(F), 2, 4, 3))
    for e, (S, a, t) in enumerate(sole(ref)):
        out[:, e, 0] = A[:, e] + F[:, e] @ (S[0] - a); out[:, e, 1:] = (A[:, e] + F[:, e] @ (t - a))[:, None] + np.einsum("tij,pj->tpi", T[:, e], S[1:] - t)
    return out


def ramp(x, a, b):
    k = np.clip((x - a) / (b - a), 0, 1); return k * k * (3 - 2 * k)


def bridge(x, on):
    """Values known where `on` holds, carried over the gaps from one end to the next; before the first and after the last they stay."""
    i = np.flatnonzero(on); out = x.copy()
    if not len(i):
        return x * 0
    out[:i[0]], out[i[-1] + 1:] = x[i[0]], x[i[-1]]
    for a, b in zip(i[:-1], i[1:]):
        if b - a > 1:
            k = ramp(np.arange(1, b - a), 0, b - a).reshape((-1,) + (1,) * (x.ndim - 1)); out[a + 1:b] = x[a] * (1 - k) + x[b] * k
    return out


def between(a, b, k):
    """Turns a share k (frames) of the way from a to b."""
    p, q = r.to_quat(a), r.to_quat(b); q = q * np.where((p * q).sum(-1, keepdims=True) < 0, -1, 1); return r.to_mat(p * (1 - k[:, None]) + q * k[:, None])


def ground_speed(U, step):
    """How the ground goes by under who walks on the spot, metres a second: feet that carry all go one way at one pace, feet in the air each go their own."""
    v = np.gradient(gaussian_filter1d(U, .7, axis=0), axis=0) / step; h = U[..., 1].min(2); near = h < np.percentile(h.min(1), 30) + .012; low = U[..., 1].argmin(2); t, e = np.nonzero(near); w = v[t, e, low[t, e]] * [1, 0, 1]; many = (np.linalg.norm(w[:, None] - w[None], axis=2) < .13).sum(1) * (.4 + np.minimum(np.linalg.norm(w, axis=1), .4)); return np.median(w[np.linalg.norm(w - w[many.argmax()], axis=1) < .13], 0)


def holds(W, h, yaw, step, V, walk, gap, low=None):
    """The stretches in which a foot carries. low: how near the ground it is by then."""
    v = np.linalg.norm(np.gradient(gaussian_filter1d(W, 1.0, axis=0), axis=0)[..., [0, 2]], axis=2) / step; still = .30 * np.linalg.norm(V) + .10 if walk else .16; on = ((h < (low or (.014 if walk else .035))) & (v < still)).any(1)
    on = binary_opening(binary_closing(on, iterations=1), iterations=1) if walk else binary_opening(binary_closing(on, iterations=4), iterations=2); lab, n = label(on); out = [np.flatnonzero(lab == k) for k in range(1, n + 1)]; k = 0; mid = lambda s: (np.median(W[s].mean(1), 0)[[0, 2]], np.median(yaw[s]))
    while not walk and k + 1 < len(out):  # a foot that hardly went anywhere never left
        (a, ya), (b, yb) = mid(out[k]), mid(out[k + 1])
        if np.linalg.norm(a - b) < gap and abs(ya - yb) < .22 and h[out[k][-1]:out[k + 1][0] + 1].min(1).max() < .03:
            out[k:k + 2] = [np.arange(out[k][0], out[k + 1][-1] + 1)]
        else:
            k += 1
    return out


def planted(R, hip, ref, step, loop, walk=False, flat=False, apart=None, turnout=None, inwards=0.0, stride=1.0, over=None, seat=False, pin=True, gap=.05, least=6.0, straight=3.2, lift=.016, low=None):
    """World turns and hips with feet that carry. step: seconds a frame. walk: the ground goes by. flat: soles lie flat where they carry. apart: feet no wider than this at a stand.
    turnout: degrees feet turn out at most. inwards: both feet nearer to the middle, metres. stride: length of the steps against the recorded ones. over: how far the hips stand before
    the ankles. seat: the hips stay where they are. pin: no, where the body turns round over its feet: then the lower one just touches the ground. least: degrees a knee stays bent at a stand; straight: in walking. lift: how far a foot that goes by clears the ground. low: see holds; some feet never quite get down in the recording, here they do."""
    J = r.joints(ref); n = len(R) - 1
    if loop:  # thrice round; the middle one counts
        R, hip = np.concatenate([R[:-1]] * 3), np.concatenate([hip[:-1]] * 3)
    R, hip = R.copy(), hip.copy(); N = len(R); P = r.places(R, J, hip); ahead = r.unit(np.median(R[:, I["pelvis"]] @ np.array([0, 0, 1.0]), 0) * [1, 0, 1]); left = np.cross(UP, ahead); A0, A, F, T, K, H = P[:, FEET], P[:, FEET].copy(), R[:, FEET].copy(), R[:, TOES].copy(), P[:, KNEES], P[:, HIPS]
    floor = np.percentile(under(F, T, A, ref)[..., 1].min((1, 2)), 30); A[..., 1] -= floor; hip[:, 1] -= 0 if seat else floor
    if stride != 1:
        A += ((stride - 1) * ((A - np.median(hip, 0)) @ ahead))[..., None] * ahead; A[..., 1] -= (A[..., 1] - A[..., 1].min(0)) * (1 - stride) * .8
    A[:, 0] -= left * inwards; A[:, 1] += left * inwards; U = under(F, T, A, ref); V = ground_speed(U, step) if walk else np.zeros(3); drift = (np.arange(N) * step)[:, None] * V; off, carry = np.zeros((N, 2, 3)), np.zeros((N, 2), bool)
    for e, sg in enumerate((1, -1)):
        way = F[:, e, :, 2]; yaw = np.unwrap(np.arctan2(way[:, 0], way[:, 2])); segs = holds(U[:, e] - drift[:, None], U[:, e, :, 1], yaw, step, V, walk, gap, low) if pin else []; tilt = np.degrees(np.arccos(np.clip(F[:, e, 1, 1], -1, 1))); turn, lie = np.zeros(N), np.zeros(N)
        for s in segs:
            carry[s, e] = True; lie[s] = 1 if flat else 0 if walk else 1 - ramp(np.median(tilt[s]), 9, 16); turn[s] = 0 if walk else np.median(yaw[s]) - yaw[s]
        on = carry[:, e]; turn = bridge(turn, on); on = on if pin else np.ones(N, bool); lie = np.stack([np.roll(lie, k) * (1 - abs(k) / 6) for k in range(-5, 6)]).max(0); lie = ramp(lie, 0, 1)
        if turnout is not None and on.any():
            turn = turn - np.radians(np.clip(np.degrees(np.median(yaw[on]) - np.arctan2(ahead[0], ahead[2])) * sg - turnout, 0, 25)) * sg
        Y, L = r.about("Y", turn), r.about("Y", yaw + turn); F[:, e], T[:, e] = between(Y @ F[:, e], L, lie), between(Y @ T[:, e], L, lie); U[:, e] = under(F, T, A, ref)[:, e]; W, h = U[:, e] - drift[:, None], U[:, e, :, 1]
        for s in segs:  # the points that touch stay where they are
            touch = h[s] - h[s].min(1, keepdims=True) < .012; rest = [np.median(W[s][touch[:, j], j], 0) if touch[:, j].sum() > 2 else None for j in range(4)]; o = np.full((len(s), 3), np.nan)
            for i, t in enumerate(s):
                q = [rest[j] - W[t, j] for j in range(4) if touch[i, j] and rest[j] is not None]
                if q:
                    o[i] = np.mean(q, 0)
            ok = ~np.isnan(o[:, 0]); o[~ok] = 0; o = bridge(o, ok); o = gaussian_filter1d(o, .8, axis=0, mode="nearest") if walk else o; o[:, 1] = -h[s].min(1); off[s, e] = o
        off[:, e] = bridge(off[:, e], carry[:, e])
    B = A + off
    if not pin:
        low = gaussian_filter1d(under(F, T, B, ref)[..., 1].min((1, 2)), 1.0, mode="nearest"); B[..., 1] -= low[:, None]; hip[:, 1] -= low
    if apart is not None:  # at a stand the feet come together
        s = max(0.0, np.median(np.abs((B[:, 0] - B[:, 1]) @ left)) - apart) / 2; B[:, 0] -= left * s; B[:, 1] += left * s
    for e in range(2):  # a foot that goes somewhere is lifted; none sinks
        i = np.flatnonzero(carry[:, e])
        for a, b in zip(i[:-1], i[1:]):
            if not walk and b - a > 2:
                k = np.arange(a, b + 1); want = min(.030, .3 * np.linalg.norm((B[b, e] - B[a, e])[[0, 2]])) * np.sin(np.pi * (k - a) / (b - a)); B[k, e, 1] += np.maximum(0, want - np.maximum(under(F, T, B, ref)[k, e, :, 1].min(1), 0))
        near = distance_transform_edt(~carry[:, e]) if carry[:, e].any() else np.full(N, 9.0); fast = np.linalg.norm(np.gradient(gaussian_filter1d(B[:, e] - drift, 1.0, axis=0, mode="nearest"), axis=0)[:, [0, 2]], axis=1) / step; free = lift * ramp(near, 0, 3.5) * ramp(fast, .08, .40) if pin else 0; more = np.maximum(free - under(F, T, B, ref)[:, e, :, 1].min(1), 0)
        B[:, e, 1] += np.maximum(gaussian_filter1d(more, 1.0, mode="nearest") * ~carry[:, e], np.maximum(more - free, 0))
    if not walk and pin:  # up on the ball of a foot a shoe bends before the toes, not at their joint: the ball lies on the ground and so does the tip
        for e, (S, a, t) in enumerate(sole(ref)):
            sunk = np.maximum(0, -(B[:, e] + F[:, e] @ ((S[1] + S[2]) / 2 - [0, 0, .012] - a))[:, 1]); B[:, e, 1] += sunk; T[:, e] = T[:, e] @ r.about("X", np.arcsin(np.minimum(sunk / (S[3] - t)[2], .5)))
    if not walk:  # the body goes with its feet; who sits only as far as he has risen
        up = ramp(hip[:, 1], .72 * J[I["pelvis"]][1], .95 * J[I["pelvis"]][1])[:, None] if seat else 1.0; hip += gaussian_filter1d(off.mean(1) * [1, 0, 1], 6, axis=0, mode="nearest") * up
    if over is not None:
        hip -= ahead * (np.median((hip - B.mean(1)) @ ahead) - over); side = (hip - B.mean(1)) @ left; most = np.abs((B[:, 0] - B[:, 1]) @ left) / 2 - .01; hip -= left * gaussian_filter1d(side - np.clip(side, -most, most), 5, mode="nearest")[:, None]
    bones = [(np.linalg.norm(J[b] - J[a]), np.linalg.norm(J[c] - J[b])) for a, b, c in zip(HIPS, KNEES, FEET)]; bent, full = (np.array([r.reach(a, b, d) for a, b in bones]) for d in (least, straight))
    def higher(L):  # how much the hips may rise until a leg is as long as L
        h = r.places(R, J, hip)[:, HIPS]; return B[..., 1] + np.sqrt(np.maximum(L ** 2 - ((h - B)[..., [0, 2]] ** 2).sum(-1), .01)) - h[..., 1]
    if not seat:
        if not walk:  # legs as straight as they were
            on = carry | ~carry.any(1, keepdims=True); hip[:, 1] += np.median(np.where(on, higher(np.minimum(np.linalg.norm(H - A0, axis=2), bent)), 9).min(1))
    if not seat or hip[:, 1].max() > .9 * J[I["pelvis"]][1]:
        need = np.maximum(-higher(full if walk or seat else bent), 0).max(1); hip[:, 1] -= gaussian_filter1d(maximum_filter1d(need, 5), 1.5, mode="nearest")
    R = r.legs(R, J, hip, B, F, T, K - (H + A0) / 2)
    return (np.concatenate([R[n:2 * n], R[n:n + 1]]), np.concatenate([hip[n:2 * n], hip[n:n + 1]])) if loop else (R, hip)


def slides(U, v, rate):
    """The farthest a point of the soles goes over the ground while it carries, metres, where the ground goes by at `v` (x, z; metres a second). U: see under. Touching is not enough: a foot dragged forward touches too."""
    W = U + (np.arange(len(U)) / rate)[:, None, None, None] * np.array([v[0], 0, v[1]]); low = U[..., 1] - np.percentile(U[..., 1].min((1, 2)), 20); fast = np.linalg.norm(np.gradient(W[..., [0, 2]], axis=0), axis=-1) * rate; most = 0.0
    for e in range(2):
        for k in range(4):
            on = np.r_[False, (low[:, e, k] < .006) & (fast[:, e, k] < .5 * max(np.hypot(*v), .5)), False]
            for i, j in zip(np.flatnonzero(~on[:-1] & on[1:]), np.flatnonzero(on[:-1] & ~on[1:])):
                if j - i > 4:
                    q = W[i + 1:j - 1, e, k][:, [0, 2]]; most = max(most, np.linalg.norm(q - np.median(q, 0), axis=1).max())
    return most


def pace(U, first, rate):
    """How fast the ground goes by (x, z) for the feet that carry to stand still upon it: the way of the points that touch, begun at a first guess; of all guesses the one with which they slide least. From the ankles, which rise and fall
    while the sole still stands, it came out 5 to 19 per cent too slow."""
    w = -np.gradient(U[..., [0, 2]], axis=0) * rate; on = U[..., 1] - np.percentile(U[..., 1].min((1, 2)), 20) < .004; v = np.array(first, float); tried = [v]
    for _ in range(4):
        near = on & (np.linalg.norm(w - v, axis=-1) < .35 * max(np.hypot(*v), .5))
        if near.sum() < 12:
            break
        v = np.median(w[near], 0); tried += [v, (v + tried[0]) / 2]
    return min(tried, key=lambda v: slides(U, v, rate))
