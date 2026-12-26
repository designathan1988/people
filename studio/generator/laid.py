"""A hand that lies on a thigh: the palm rests on the cloth, every finger follows the round of the leg. Found on the standing body, where leg, cloth and hand are still; whoever sits carries it along with the leg."""
import functools
import os

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

import cloth
import hands
import pack
import paths
import retarget as r
import touch

I = r.I; EASY = (5, 12, 7)  # degrees the three joints of a finger bend when nothing else asks for more
LEAN = dict(index=-2, middle=-1, ring=4, pinky=8)


@functools.lru_cache(None)
def pads(ref, c):
    """The side of the palm of a hand (points at rest, shares of its bones, bones), and all of the hand."""
    B = pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % ref))[1]["points"].astype(float); C = pack.read(os.path.join(paths.PEOPLE, "library", "core.people"))[1]; J = r.joints(ref); a, n, _ = hands.palm(J, c)
    q = C["body_quads"].astype(int); N = r.unit(cloth.normals(B, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))); W = np.zeros((len(B), 53)); np.add.at(W, (np.arange(len(C["bones"]))[:, None], C["bones"].astype(int)), C["shares"] / 65535.0)
    own = [I["hand_" + c]] + hands.fingers_of(c); mine = np.flatnonzero((W[:, own].sum(1) > .9) & (np.abs(N).sum(1) > .5) & ((B - J[own[0]]) @ a > .012)); w = W[mine][:, own]; w /= w.sum(1, keepdims=True); thumb = np.array([r.NAMES[k].startswith("thumb") for k in own]); return B[mine], w, own, (N[mine] @ n > .45) & (w[:, thumb].sum(1) < .3)


@functools.lru_cache(None)
def leg(ref, c, knee):
    """The trousers of a leg whose knee is bent by so many degrees, seen from the thigh: points, outward, tree. Straight, it is the skin touch.py knows."""
    if not knee:
        return touch.dressed(ref, True)[1]["thigh_" + c]
    J = r.joints(ref); B = pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % ref))[1]["points"].astype(float); fit = touch.WEAR[ref][2]; h, d = pack.read(os.path.join(paths.PEOPLE, "outfits", touch.WEAR[ref][1] + ".people")); th, kn = I["thigh_" + c], I["calf_" + c]
    p = next(d[k] for k in ("fit_" + fit, "fit_" + dict(g="f", b="m").get(fit, fit), "fit_m", "fit_f") if k in d) * h["step"] + (B[d["tie"].astype(int)] * (d["tie_share"] / 65535.0)[..., None]).sum(1); w = np.zeros((len(p), 53)); np.add.at(w, (np.arange(len(p))[:, None], d["bones"].astype(int)), d["shares"] / 255.0)
    low = w[:, kn:kn + 1] / np.maximum(w.sum(1, keepdims=True), 1e-9); p = p * (1 - low) + ((p - J[kn]) @ r.about("X", np.radians([float(knee)]))[0].T + J[kn]) * low; f = d["index"].astype(int).reshape(-1, 3); n = r.unit(cloth.normals(p, f)); f = f[((w[:, th] + w[:, kn])[f] > .6).all(1)]
    V, N = np.concatenate([p[f].mean(1), p[np.unique(f)]]), r.unit(np.concatenate([n[f].sum(1), n[np.unique(f)]])); a, b = J[th], J[kn]; s = np.clip((V - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)[:, None]; ok = ((N * r.unit(V - a - (b - a) * s)).sum(1) > .15) | (s[:, 0] >= 1); return V[ok], N[ok], cKDTree(V[ok])


def height(p, V, N, tree):
    """How far points are over the cloth (metres, below nought inside)."""
    d, i = tree.query(p, k=4); w = 1 / (d + .004); return (((p[:, None] - V[i]) * N[i]).sum(2) * w).sum(1) / w.sum(1)


@functools.lru_cache(None)
def laid(ref, c, f, inward, off=.012, dip=.06, knee=0):
    """The hand at the share f of the way from hip to knee, turned `inward` of straight ahead (radians), on a knee bent by `knee` degrees. Gives its turn and place against the leg, and the turns of the fingers against the hand."""
    J = r.joints(ref); sg = 1 if c == "l" else -1; V, N, tree = leg(ref, c, knee); a0, n0, _ = hands.palm(J, c); B, w, own, pad = pads(ref, c); th, kn = J[I["thigh_" + c]], J[I["calf_" + c]]; at = th + (kn - th) * f; h = I["hand_" + c]
    near = (np.abs((V - at) @ r.unit(kn - th)) < .018) & (np.abs(V[:, 0] - at[0]) < .02); top = V[near][:, 2].max(); along = r.unit(r.unit(kn - th) - np.array([sg * inward, 0, dip])); base = np.stack([a0, n0, np.cross(a0, n0)], 1).T
    def pose(x):
        z, pitch, roll = x[:3]; y = np.array([0, 0, -1.0]); y = r.unit(y - along * (y @ along)); F = np.stack([along, y, np.cross(along, y)], 1); s = F[:, 2]; F = hands.around(s[None], np.array([pitch]))[0] @ hands.around(along[None], np.array([roll]))[0] @ F
        turn = F @ base; bends = {g: tuple(np.cumsum(x[3 + 3 * k:6 + 3 * k])) + (LEAN[g],) for k, g in enumerate(hands.FOUR)}; rest = hands.resting(J, c, bends); return turn, np.array([at[0] - sg * off, at[1], top + z]), rest
    def shown(turn, wrist, rest):
        R, P = {h: turn}, {h: wrist}
        for g in r.FINGERS:
            for k in (1, 2, 3):
                b, up = I[f"{g}_0{k}_{c}"], h if k == 1 else I[f"{g}_0{k - 1}_{c}"]; R[b] = turn @ rest[r.NAMES[b]] if r.NAMES[b] in rest else R[up]; P[b] = P[up] + R[up] @ (J[b] - J[up])
        return sum(w[:, k:k + 1] * ((B - J[b]) @ R[b].T + P[b]) for k, b in enumerate(own))
    def cost(x):
        g = height(shown(*pose(x)), V, N, tree) * 100; m = np.maximum(-g - .25, 0); return np.concatenate([np.where(g > 0, g, 0)[pad] * .5, m * 7, (x[3:] - np.tile(EASY, 4)) * .035, [x[1] * 1.5, x[2] * 1.5]])
    low = [-.03, -.5, -.5] + [2, 5, 2] * 4; high = [.08, .5, .5] + [45, 45, 35] * 4; s = least_squares(cost, [.03, 0, 0] + list(EASY) * 4, bounds=(low, high), x_scale=[.01, .1, .1] + [8] * 12, diff_step=1e-3, max_nfev=60); turn, wrist, rest = pose(s.x); g = height(shown(turn, wrist, rest), V, N, tree) * 100
    return turn, wrist, rest, (float(-g.min()), float(np.median(g[pad])), float(np.percentile(g[pad], 85)), s.x)


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    for ref in (8, 0, 6, 14):
        for c in "lr":
            *_, (deep, mid, most, x) = laid(ref, c, .60, .22); print(ref, c, "deepest %.1f cm, palm side over the cloth: half within %.1f, nearly all within %.1f" % (deep, mid, most), x)
