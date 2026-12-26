"""Do limbs go through the body, its clothes or each other? Measures it on dressed people, frame by frame, and moves arms out of the way.

The dressed trunk, legs and head stand as skins on their bones; arms, hands and fingers are points that must stay outside of them."""
import functools
import os

import numpy as np
from scipy.spatial import cKDTree

import cloth
import headfit
import mh
import pack
import paths
import retarget as r

I = r.I
WEAR = {0: ("tee_fitted", "jeans_slim", "f"), 8: ("tee", "jeans", "m"), 6: ("tee", "jeans", "g"), 14: ("tee", "jeans", "b")}
VEHICLES = ("carDrive", "carRide", "carRearRide", "cabDrive", "cabRide", "motoRide", "motoStop", "bikePedal", "bikeStop")
FREE = .006  # metres that may overlap: flesh and cloth give way
SOFT = .032  # so far a hanging arm presses in the loose shirt it lies against


def seated(R):
    return bool((R[:, I["thigh_l"], 1, 1] < .6).mean() > .4)


def give(part, who):
    """How deep a part may lie in what it touches."""
    return np.where([part in ("upper", "fore") and ("spine" in str(k) or "pelvis" in str(k)) for k in who], SOFT if part == "upper" else SOFT * .7, FREE * .5)


@functools.lru_cache(None)
def dressed(ref, sits=False):
    """For each bone of trunk, head and legs: its skin at rest (points, outward), and the points of both arms by bone. sits: the hem of a top lies flat on the lap by then."""
    B = pack.read(os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % ref))[1]["points"].astype(float); C = pack.read(os.path.join(paths.PEOPLE, "library", "core.people"))[1]; J = r.joints(ref)
    q = C["body_quads"].astype(int); t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); N = cloth.normals(B, t); W = np.zeros((len(B), 53)); np.add.at(W, (np.arange(len(C["bones"]))[:, None], C["bones"].astype(int)), C["shares"] / 65535.0); top = W.argmax(1); used = np.zeros(len(B), bool); used[np.unique(t)] = True
    s = C["skin_triangles"].astype(int); Ns = cloth.normals(B, s); face = np.zeros(len(B), bool); face[np.unique(s)] = True
    P, M, K = [], [], []
    for g in WEAR[ref][:2]:
        h, d = pack.read(os.path.join(os.environ.get("DRESS", os.path.join(paths.PEOPLE, "outfits")), g + ".people")); fit = WEAR[ref][2]; p = next(d[k] for k in ("fit_" + fit, "fit_" + dict(g="f", b="m").get(fit, fit), "fit_m", "fit_f") if k in d) * h["step"] + (B[d["tie"].astype(int)] * (d["tie_share"] / 65535.0)[..., None]).sum(1); f = d["index"].astype(int).reshape(-1, 3); n = cloth.normals(p, f); w = np.zeros((len(p), 53)); np.add.at(w, (np.arange(len(p))[:, None], d["bones"].astype(int)), d["shares"] / 255.0)
        # points between the corners too, or thin people slip between them
        e = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1), axis=0); p2 = np.concatenate([p, p[e].mean(1), p[f].mean(1)]); n2 = r.unit(np.concatenate([n, n[e].sum(1), n[f].sum(1)])); w2 = np.concatenate([w, w[e].mean(1), w[f].mean(1)]); keep = p2[:, 1] > (J[I["thigh_l"]][1] + .03 if sits and h.get("slot") == "top" else -1); P.append(p2[keep]); M.append(n2[keep]); K.append(w2.argmax(1)[keep])
    hd = face & np.isin(top, [I["head"], I["neck"]]); P.append(B[hd]); M.append(Ns[hd]); K.append(top[hd]); lg = used & np.isin(top, [I[x + s] for x in ("calf", "foot") for s in ("_l", "_r")]); P.append(B[lg]); M.append(N[lg]); K.append(top[lg])
    P, M, K = np.concatenate(P), np.concatenate(M), np.concatenate(K); ok = np.linalg.norm(M, axis=1) > .5
    # linings and turned hems look inwards: only what looks away from the middle of its limb is a skin
    ends = {"pelvis": "spine_01", "spine_01": "spine_02", "spine_02": "spine_03", "spine_03": "neck", "neck": "head", "thigh_l": "calf_l", "thigh_r": "calf_r", "calf_l": "foot_l", "calf_r": "foot_r"}
    for n, e in ends.items():
        k = K == I[n]; a, b = J[I[n]], J[I[e]]; f = np.clip(((P[k] - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)[:, None]; out = r.unit(P[k] - a - (b - a) * f); ok[k] &= (M[k] * out).sum(1) > .15
    P, M, K = P[ok], M[ok], K[ok]; skins = {}
    for n in ("pelvis", "spine_01", "spine_02", "spine_03", "neck", "head", "thigh_l", "thigh_r", "calf_l", "calf_r"):
        k = K == I[n]; near = np.zeros(len(P), bool)
        if k.any():
            near = (cKDTree(P[k]).query(P)[0] < .05) & np.isin(K, [I[x] for x in ("pelvis", "spine_01", "spine_02", "spine_03", "neck", "head", n)])  # a margin of the neighbours, so that no gap opens
            skins[n] = (P[near | k], M[near | k], cKDTree(P[near | k]))
    low = J[I["upperarm_l"]][1] - .13 * J[I["neck"]][1] / 1.367
    for n in ("spine_01", "spine_02", "spine_03", "pelvis"):
        k = (K == I[n]) & (P[:, 1] < low)
        if k.sum() > 20:
            near = (cKDTree(P[k]).query(P)[0] < .04) & np.isin(K, [I[x] for x in ("pelvis", "spine_01", "spine_02", "spine_03")]) & (P[:, 1] < low); skins["side_" + n] = (P[near], M[near], cKDTree(P[near]))
    arms = {}; rng = np.random.default_rng(2)
    for c in "lr":
        for part, names, many in (("upper", ["upperarm_" + c], 26), ("fore", ["forearm_" + c], 44), ("hand", ["hand_" + c] + [f"{f}_0{k}_{c}" for f in r.FINGERS for k in (1, 2, 3)], 90)):
            i = np.flatnonzero(used & np.isin(top, [I[x] for x in names]))
            if part == "upper":  # only its lower half: at the shoulder arm and trunk are one
                a, b = J[I["upperarm_" + c]], J[I["forearm_" + c]]; f = ((B[i] - a) @ (b - a)) / ((b - a) @ (b - a)); i = i[f > .55]
            i = rng.choice(i, min(many, len(i)), replace=False); arms[part + "_" + c] = (B[i], top[i])
        for part in ("fore", "upper", "hand"):  # an arm is a skin too, for the other arm
            names = {"fore": "forearm_", "upper": "upperarm_", "hand": "hand_"}[part] + c; k = used & (top == I[names]); skins[names] = (B[k], N[k], cKDTree(B[k]))
    return J, skins, arms


def posed(R, P, J, pts, bone):
    return np.einsum("tpij,pj->tpi", R[:, bone], pts - J[bone]) + P[:, bone]


def push(R, P, J, skins, x, names, reach=.055, side=.030):
    """For points x (frames, n, 3): how deep the deepest is under one of the skins, and the way out."""
    n, m = x.shape[:2]; deep = np.zeros(n); way = np.zeros((n, 3)); who = np.full(n, "", object); hit = np.zeros((n, 3))
    for name in names:
        if name not in skins:
            continue
        V, N, tree = skins[name]; b = I[name.replace("side_", "")]; y = np.einsum("tij,tpi->tpj", R[:, b], x - P[:, b][:, None]) + J[b]; d, i = tree.query(y.reshape(-1, 3), distance_upper_bound=reach); ok = np.isfinite(d); i = np.where(ok, i, 0); v = y.reshape(-1, 3) - V[i]; h = (v * N[i]).sum(1); off = np.linalg.norm(v - N[i] * h[:, None], axis=1); s = np.where(ok & (h < 0) & (off < side), -h, 0).reshape(n, m); k = s.argmax(1); best = s[np.arange(n), k]; new = best > deep
        if new.any():
            deep[new] = best[new]; nn = N[i].reshape(n, m, 3)[np.arange(n), k]; way[new] = np.einsum("tij,tj->ti", R[new][:, b], nn[new]); who[new] = name; hit[new] = x[np.arange(n), k][new]
    return deep, way, who, hit


SIDE = ["side_pelvis", "side_spine_01", "side_spine_02", "side_spine_03"]
TRUNK = ["pelvis", "spine_01", "spine_02", "spine_03", "neck", "head", "thigh_l", "thigh_r", "calf_l", "calf_r"]


def measure(R, pelvis, ref):
    """Depth in metres for each frame: hands, forearms and elbows in the body, arm in arm, leg in leg."""
    J, skins, arms = dressed(ref, seated(R)); P = r.places(R, J, pelvis); out = {}
    for c, o in (("l", "r"), ("r", "l")):
        for part in ("hand", "fore", "upper"):
            x = posed(R, P, J, *arms[part + "_" + c]); d, _, who, _ = push(R, P, J, skins, x, TRUNK if part != "upper" else SIDE); out[part + "_" + c] = np.maximum(d - give(part, who) + FREE * .5, 0)
            if part != "upper" and c == "l":
                out["arms_" + part] = push(R, P, J, skins, x, ["hand_" + o, "forearm_" + o, "upperarm_" + o], .04, .02)[0]
    out["legs"] = leg_in_leg(R, pelvis, ref); return out


def leg_in_leg(R, pelvis, ref, way=False):
    """How deep one leg is in the other, below the middle of the thigh; and which way the left one gets out."""
    J, skins, _ = dressed(ref, seated(R)); P = r.places(R, J, pelvis); best = np.zeros(len(R)); go = np.zeros((len(R), 3))
    for bone in ("calf_l", "thigh_l"):
        V = skins[bone][0]; low = np.flatnonzero(V[:, 1] < J[I["thigh_l"]][1] - .20 * J[I["pelvis"]][1] / .95); pick = low[np.linspace(0, len(low) - 1, 140).astype(int)]; x = posed(R, P, J, V[pick], np.full(len(pick), I[bone])); d, w, _, _ = push(R, P, J, skins, x, ["calf_r", "thigh_r"], .05, .025); new = d > best; best[new] = d[new]; go[new] = w[new]
    return (best, go) if way else best


def freed(R, pelvis, ref, rounds=14, keep_hands=False, margin=.004, lift=False):
    """Moves elbows and hands out of the body and out of each other by the shortest way, evenly over time; hands keep the way they point."""
    J, skins, arms = dressed(ref, seated(R)); R0 = R; P0 = r.places(R0, J, pelvis); n = len(R); W = {c: np.zeros((n, 3)) for c in "lr"}; E = {c: np.zeros((n, 3)) for c in "lr"}
    for turn in range(rounds):
        P = r.places(R, J, pelvis); worst = 0; soft = (6 if lift else 2.2) if turn < rounds - 4 else (3 if lift else 1.2)
        for c, o in (("l", "r"), ("r", "l")):
            dh = np.zeros((n, 3)); de = np.zeros((n, 3))
            for part, names in (("hand", TRUNK + ["hand_" + o, "forearm_" + o]), ("fore", TRUNK + ["forearm_" + o, "upperarm_" + o]), ("upper", SIDE)):
                x = posed(R, P, J, *arms[part + "_" + c]); d, w, who, hit = push(R, P, J, skins, x, names); d = np.maximum(d - give(part, who), 0); worst = max(worst, d.max())
                if lift:  # over bent knees an arm lies on top: it goes up and a little inwards, never round the other side
                    up = r.unit(np.array([-.35 if c == "l" else .35, 1.0, .15])); on = np.array([str(k)[:4] in ("thig", "calf") for k in who]); bent = -np.minimum(R[:, I["thigh_l"], 1, 1], R[:, I["thigh_r"], 1, 1]); on = on * np.clip((bent + .75) / .25, 0, 1); mixed = r.unit(w * (1 - on[:, None]) + up * on[:, None]); d = d / np.where(on > 0, np.clip((w * mixed).sum(1), .45, 1), 1); w = mixed
                half = np.where([str(k)[:4] in ("hand", "fore", "uppe") for k in who], .5, 1.0); v = w * ((d + margin * (d > 0)) * half)[:, None]
                if part == "hand":
                    dh += v
                elif part == "fore":  # what lies nearer the wrist moves the wrist
                    a, b = P[:, I["forearm_" + c]], P[:, I["hand_" + c]]; f = np.clip(((hit - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1), 0, 1)[:, None]; dh += v * np.maximum(f, .55); de += v * (1 - f) * .6  # an almost straight arm goes as a whole, or its elbow swings out
                else:
                    de += v; dh += v * .5
            if keep_hands:
                dh[:] = 0
            W[c] += .8 * dh; E[c] += .8 * de; W[c], E[c] = [x * 0 + widen(x, soft) for x in (W[c], E[c])]
        if worst < FREE * .5:
            break
        R = R0.copy()
        for c in "lr":
            hand = R0[:, [I["hand_" + c]] + [I[f"{f}_0{k}_{c}"] for f in r.FINGERS for k in (1, 2, 3)]]; R = r.two_bones(R, J, pelvis, I["upperarm_" + c], I["forearm_" + c], I["hand_" + c], keep_bend(P0[:, I["upperarm_" + c]], P0[:, I["hand_" + c]], P0[:, I["hand_" + c]] + W[c]), P0[:, I["forearm_" + c]] + E[c] + .25 * W[c]); R[:, [I["hand_" + c]] + [I[f"{f}_0{k}_{c}"] for f in r.FINGERS for k in (1, 2, 3)]] = hand
    return R


def keep_bend(shoulder, hand, want):
    """A hand that gives way swings round the shoulder: it never goes farther from it than it was, or the elbow would lock straight."""
    v = want - shoulder; far = np.linalg.norm(v, axis=1, keepdims=True); was = np.linalg.norm(hand - shoulder, axis=1, keepdims=True); return shoulder + v * np.minimum(1, was / far)


def widen(x, sigma):
    """Smooth over time without losing the top of a push."""
    from scipy.ndimage import maximum_filter1d
    a = np.linalg.norm(x, axis=1); s = r.smooth(x, sigma); b = np.linalg.norm(s, axis=1); top = r.smooth(maximum_filter1d(a, 5), sigma); return s * (np.maximum(top, b) / np.maximum(b, 1e-6))[:, None] * (b > 1e-5)[:, None]


def report(clips, ref, limit=.012):
    """clips: name -> (R, pelvis). Prints what goes in deeper than the limit."""
    bad = 0
    for name, (R, hip) in clips.items():
        d = measure(R, hip, ref); m = {k: v for k, v in ((k, float(v.max())) for k, v in d.items()) if v > limit}
        if m:
            bad += 1; print("%-15s" % name, "  ".join("%s %.1f cm (%d%% of the time)" % (k, v * 100, 100 * (d[k] > limit).mean()) for k, v in sorted(m.items(), key=lambda q: -q[1])[:4]))
    print("clips with a limb inside:", bad, "of", len(clips)); return bad


def library(who):
    h, m = pack.read(os.path.join(paths.PEOPLE, "library", f"motion_{who}.people")); out = {}
    for c in h["clips"]:
        s = slice(c["start"], c["start"] + c["frames"]); out[c["name"]] = (r.globals_(m["rotation"][s] / 32767.0), m["pelvis"][s].astype(float))
    return out, h["pelvis_rest"]


if __name__ == "__main__":
    import sys
    for who, ref in (("man", 8), ("woman", 0), ("boy", 14), ("girl", 6)):
        L, rest = library(who); print("==", who); report({n: v for n, v in L.items() if len(sys.argv) < 2 or n in sys.argv[1:]}, ref)
