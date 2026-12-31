"""Fewer faces for greater distances: index lists over the very same points, for the body and for every garment.
Usage: python3 build_levels.py [garment ...]   (without names: the body and every garment)"""
import glob
import os
import sys

import ctypes

import numpy as np
from meshoptimizer._loader import lib

import coarse
import compose
import fastened
import pack
import paths
import tidy
import within

BODY = {  # faces wanted at close, near, medium, far
    "skin_face": (13000, 4600, 1180, 415), "skin_body": (99999, 6400, 800, 395), "mouth": (3600, 500, 0, 0), "teeth": (3600, 640, 0, 0), "eye": (2200, 420, 100, 24), "cornea": (1500, 320, 0, 0), "tear": (800, 160, 0, 0), "lash": (3720, 560, 0, 0), "brow": (99999, 1900, 0, 0)}  # a face draws a third to a half of the brows: those its picture shows
HANDS = 700  # both hands at the medium level
CLOTH = {"top": (0, 5600, 1150, 292), "bottom": (0, 3600, 850, 210), "full": (0, 7000, 1700, 460), "shoes": (0, 2200, 760, 110), "accessory": (0, 900, 200, 40)}


def simplify(p, a, w, t, want, error, sloppy=False, hold=None):
    I, S, F, N, P = ctypes.POINTER(ctypes.c_uint), ctypes.c_size_t, ctypes.c_float, ctypes.c_uint, lambda x, k: x.ctypes.data_as(ctypes.POINTER(k))
    out = np.zeros(t.size, "u4"); i = np.ascontiguousarray(t.reshape(-1), "u4"); f = lib.meshopt_simplifySloppy if sloppy else lib.meshopt_simplifyWithAttributes; f.restype = S
    if sloppy:
        f.argtypes = [I, I, S, ctypes.POINTER(F), S, S, S, F, ctypes.c_void_p]; k = f(P(out, ctypes.c_uint), P(i, ctypes.c_uint), i.size, P(p, F), len(p), 12, want * 3, error, None)
    else:
        f.argtypes = [I, I, S, ctypes.POINTER(F), S, S, ctypes.POINTER(F), S, ctypes.POINTER(F), S, ctypes.c_void_p, S, F, N, ctypes.c_void_p]
        k = f(P(out, ctypes.c_uint), P(i, ctypes.c_uint), i.size, P(p, F), len(p), 12, P(a, F), a.shape[1] * 4, P(w, F), a.shape[1], None if hold is None else hold.ctypes.data, want * 3, error, 0, None)
    return out[:k].reshape(-1, 3)


def fewer(p, n, uv, t, want, error=1.0, keep=False, hold=None):
    if want <= 0:
        return np.zeros((0, 3), "u4")
    if want >= len(t):
        return t
    a = np.ascontiguousarray(np.concatenate([n, uv], 1), "f4"); P = np.ascontiguousarray(p, "f4"); w = np.array([.45, .45, .45, .12, .12], "f4")
    f = simplify(P, a, w, t, want, error, hold=hold)
    if len(f) > want * 1.15 and not keep:  # the borders of the picture hold it back: let them go
        g = simplify(P, a, w * 0, weld(p, t), want, error, hold=hold); f = g if len(g) < len(f) else f
    if len(f) > want * 1.3 and want < 1000:
        f = simplify(P, a, w, t, want, 1.0, True)
    return f


def weld(p, t):
    _, i, r = np.unique(np.round(p, 6), axis=0, return_index=True, return_inverse=True)
    q = i[r.reshape(-1)][t]
    return q[(q[:, 0] != q[:, 1]) & (q[:, 1] != q[:, 2]) & (q[:, 0] != q[:, 2])].astype("u4")


def body():
    b = compose.Body(dict(body=0)); h, c = b.ch, b.c; at = c["point"].astype(int); p, n, uv = b.p[at], b.n[at], c["uv"]; arrays = {}
    from scipy.spatial import cKDTree
    parts = [np.unique(np.round(p[c["index"].reshape(-1)[q["start"]:q["start"] + q["count"]]], 5), axis=0) for q in h["pieces"] if q["name"].startswith("skin")]
    both, k = np.unique(np.concatenate(parts), axis=0, return_counts=True)
    hold = (cKDTree(both[k > 1]).query(p)[0] < 2e-5).astype("u1"); print("points where the face meets the body:", (k > 1).sum())  # they never move, or the neck would show gaps
    marks = features(p, uv.astype(float))
    for q in h["pieces"]:
        t = c["index"][q["start"] // 3:(q["start"] + q["count"]) // 3].astype("u4")
        if q["name"] == "skin_body":  # hands keep their fingers at a distance: they get faces of their own
            hand = np.array([any(x in n_ for x in ("hand", "thumb", "index", "middle", "ring", "pinky")) for n_ in h["bone_names"]]); mine = ((c["shares"] / 65535.0) * hand[c["bones"].astype(int)]).sum(1)[np.minimum(at, len(c["bones"]) - 1)] > .45; mine = mine[t].all(1); shared = np.intersect1d(at[t[mine]], at[t[~mine]]); keep = np.maximum(hold, np.isin(at, shared).astype("u1"))
        for l, want in enumerate(BODY[q["name"]]):
            if q["name"] in ("lash", "brow"):  # whole hairs go, two faces a segment
                parts = pieces_of(t); r = np.random.default_rng(3).permutation(len(parts)); s, k = [], 0
                for i in r:
                    if k >= want:
                        break
                    s.append(parts[i]); k += len(parts[i])
                f = t[np.sort(np.concatenate(s))] if s else t[:0]
            elif q["name"] == "skin_body" and l == 2:
                f = np.concatenate([coarse.fewer(p, n, uv.astype(float), t[mine], HANDS, True, keep), coarse.fewer(p, n, uv.astype(float), t[~mine], want, True, keep)])
            else:
                f = coarse.fewer(p, n, uv.astype(float), t, want, True, hold) if q["name"] == "skin_body" and l >= 2 or q["name"] == "skin_face" and l == 3 else fewer(p, n, uv, t, want, hold=(hold | marks if q["name"] == "skin_face" and l == 2 else hold) if q["name"].startswith("skin") else None)
            arrays["%s_%d" % (q["name"], l)] = f; print(q["name"], l, len(f), end="; ")
        print()
    more, told = acting(b, arrays); arrays.update(more)
    pack.write(os.path.join(compose.LIB, "levels.people"), arrays, kind="levels", names=[q["name"] for q in h["pieces"]], corners=len(at), **told)


def acting(b, arrays):
    """The modes of acting.people as moves of the scan's points and turns of their light, ready to be added up: a game need not sum 52 moves for every person.
    Each mode is as strong as its curve ever gets, so the weights a game sets lie between -1 and 1."""
    f = os.path.join(compose.LIB, "acting.people")
    if not os.path.exists(f):
        return {}, dict(act_reach=[])
    h, d = pack.read(f); c = b.c; names = b.ch["expressions"]; scan = b.count - b.b; M = np.zeros((len(h["names"]), scan, 3))
    for k, n in enumerate(h["names"]):
        i = names.index(n); s = slice(c["expression_at"][i], c["expression_at"][i + 1]); M[k][c["expression_point"][s]] = c["expression_move"][s] * b.ch["expression_step"]
    reach = np.maximum(np.abs(d["curves"].astype(float)).max(0) * h["curve_step"], 1e-6); W = d["basis"] * h["basis_step"] * reach[:, None]; move = np.tensordot(W, M, 1); q, step = pack.squeeze(move); turn = []
    for m in move:
        p = b.p.copy(); p[b.b:b.count] += m * b.sh["head_scale"]; turn.append((b.normals(p) - b.n)[b.b:b.count])
    # how many modes who stands at `near`, three metres off and more, needs: a millimetre is half a point of the picture there
    seen = np.unique(np.concatenate([c["point"][np.unique(arrays[k + "_1"])] for k in ("skin_face", "mouth", "teeth", "eye")])).astype(int); seen = seen[(seen >= b.b) & (seen < b.count)] - b.b; w = (d["curves"] * h["curve_step"] / reach)[::9]; near = len(reach)
    while near > 8 and np.percentile(np.linalg.norm(np.tensordot(w[:, near - 1:], move[near - 1:][:, seen], 1), axis=2).max(1), 95) < .0011:
        near -= 1
    print("acting:", len(reach), "modes,", near, "at near, longest move %.1f mm" % (np.linalg.norm(move, axis=2).max() * 1000))
    return dict(act_moves=q, act_turns=np.round(np.clip(np.stack(turn), -1, 1) * 127).astype("i1")), dict(act_step=step, act_near=near, act_reach=[float(x) for x in reach], act_of=int(np.abs(d["basis"].astype(int)).sum()))


def features(p, uv, apart=.0105):
    """Points of mouth, eyes and brows that stay from afar: between them the painted face would be drawn out of shape, and look sad."""
    x, y = np.abs(uv[:, 0] / .8 - .5), (uv[:, 1] - .2) / .8; zone = (x < .15) & (y > .33) & (y < .55) | (x > .07) & (x < .24) & (y > .69) & (y < .84); at = np.flatnonzero(zone); at = at[np.lexsort((x[at], -y[at]))]; out = np.zeros(len(p), "u1"); kept = np.zeros((0, 3))
    for i in at:
        if not len(kept) or np.linalg.norm(kept - p[i], axis=1).min() > apart:
            kept = np.concatenate([kept, p[i:i + 1]])
    from scipy.spatial import cKDTree
    out[at[cKDTree(kept).query(p[at])[0] < 1e-6]] = 1; print("features:", len(kept), "points stay"); return out


def pieces_of(t):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = t.max() + 1; g = coo_matrix((np.ones(len(t) * 2), (t[:, [0, 1]].reshape(-1), t[:, [1, 2]].reshape(-1))), (n, n)); _, l = connected_components(g, False); k = l[t[:, 0]]; o = np.argsort(k, kind="stable")
    return np.split(o, np.flatnonzero(np.diff(k[o])) + 1)


def garment(name):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, d = pack.read(f); d = {k: v for k, v in d.items() if not k.startswith("index_")}
    fit = next(k for k in "fmgb" if "fit_" + k in d); b = compose.Body(dict(body=dict(f=0, m=8, g=6, b=14)[fit])); P = compose.garment_points(d, h, fit, b); t = d["index"].astype("u4")
    n = compose.gather(P, t.astype(int), len(P), compose.twins(d, d["fit_" + fit].astype(int)))
    if h["slot"] in ("top", "full"):  # what nobody sees would come through the few faces that are left
        t = t[~within.lost(P, t, b.p, compose.read("library/core")[1]["body_quads"].astype(int))]
    out = []; hold = tidy.doubled(P, t).astype("u1")
    for l in (1, 2, 3):
        want = CLOTH[h["slot"]][l]; d["index_%d" % l] = (fewer(P, n, d["uv"] / 65535 * h["metres"], t, want, hold=hold if l == 1 and h["slot"] != "shoes" else None) if l == 1 or l == 2 and h["slot"] == "shoes" else coarse.fewer(P, n, d["uv"] / 65535, t, want)).astype("u2"); out.append(len(d["index_%d" % l]))
    d.pop("sewn", None); on = fastened.rows(P, t.astype(int), d["index_1"], d.get("layer")) if h["slot"] in ("top", "full", "bottom") else []
    if len(on):
        d["sewn"] = on
    h.pop("arrays"); pack.write(f, d, **h); print(name, len(t), out, "held %d %%" % (100 * hold.mean()), "sewn on", len(on))


if __name__ == "__main__":
    names = sys.argv[1:]
    if not names or "body" in names:
        body()
    for n in [n for n in names if n != "body"] or ([] if names else sorted(os.path.basename(f)[:-7] for f in glob.glob(os.path.join(paths.PEOPLE, "outfits", "*.people")))):
        garment(n)
