"""outside.py [garment ...] : no point of a garment lies in the body of anyone who may wear it. Cloth over a solid body (studio/src/cloth.js) starts on the standing person, and has to start outside. The body is closed for this, also where skin is never
drawn, and inside is what it winds round (libigl). Each point that lies in it, or nearer than ROOM, goes out; what lies beside it goes along, evenly. All wearers of a cut at once. May run again: what is right does not move.
outside.py look [garment ...] only counts."""
import hashlib
import os
import sys

import igl
import numpy as np
import scipy.sparse as sp

import compose
import pack
import paths

ROOM = .0022; TURNS = 14; WEARERS = dict(f=(0, 1, 2, 3, 4, 5), m=(8, 9, 10, 11, 12, 13), g=(6, 7), b=(14, 15)); BODIES = {}


def body(w):
    if w not in BODIES:
        b = compose.Body(compose.cast()[w]["appearance"]); Q = b.c["body_quads"].astype(np.int64); T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]); T = np.ascontiguousarray(T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]); V = np.ascontiguousarray(b.p[:b.b], float); tree = igl.AABB(); tree.init(V, T); BODIES[w] = b, V, T, tree
    return BODIES[w]


def off(P, w):
    """How far each place is outside of the body (inside: less than nothing) and the way out. By what the body winds round: the face that is nearest looks the wrong way between thighs and under arms."""
    _, V, T, tree = body(w); P = np.ascontiguousarray(P); q, I, C = tree.squared_distance(V, T, P); d = np.sqrt(q); inside = igl.fast_winding_number(V, T, P) > .5; s = np.where(inside, -1., 1.); return d * s, (P - C) / np.maximum(d, 1e-9)[:, None] * s[:, None]


def stamp(a):
    """What a garment was fitted to, and how it came out: the same again needs nothing done. Between thighs nothing can be far enough from both, and would be moved again and again."""
    s = hashlib.sha1(f"{ROOM} {TURNS}".encode())
    for w in range(16):
        s.update(open(os.path.join(paths.PEOPLE, "library", "shapes", f"shape_{w:02d}.people"), "rb").read())
    for k in sorted(k for k in a if k.startswith("fit_")):
        s.update(a[k].tobytes())
    return s.hexdigest()


def main(name, look):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a); T = a["index"].astype(int); told = []
    if not look and h.get("outside") == stamp(a):
        print(f"{name:14} is the same", flush=True); return
    used = np.unique(T); used = used[a["layer"][used] == 0] if "layer" in a else used  # shirt and tie of a jacket have their place already, between skin and jacket (front.py)
    for fit, who in WEARERS.items():
        if "fit_" + fit not in a:
            continue
        P = [np.asarray(compose.garment_points(a, h, fit, body(w)[0]), float) for w in who]; one = np.unique(np.round(P[0], 5), axis=0, return_inverse=True)[1].reshape(-1); n = one.max() + 1; first = np.zeros(n, int); first[one[used]] = used; live = np.unique(one[used]); held = np.ones(n, bool); held[live] = False; e = one[np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])]; A = sp.coo_matrix((np.ones(len(e)), e.T), (n, n)).tocsr(); A = ((A + A.T) > 0).astype(float); A = sp.diags(1 / np.maximum(A.sum(1).A1 if hasattr(A.sum(1), "A1") else np.asarray(A.sum(1)).ravel(), 1)) @ A; go = np.zeros((n, 3)); before = after = 0
        def need(live, more):  # how far each of these points still has to go, for whom it is worst
            out = np.zeros((len(live), 3)); much = np.zeros(len(live)); bad = 0
            for w, p in zip(who, P):
                s, way = off(p[first[live]] + go[live], w); bad += (s < -.0005).sum(); v = np.maximum(ROOM + more - s, 0); m = v > much; much[m] = v[m]; out[m] = way[m] * v[m, None]
            return out, much, bad
        near = np.min([off(p[first[live]], w)[0] for w, p in zip(who, P)], 0) < .025; live = live[near]; out, much, before = need(live, 0); after = before
        if len(much) and much.max() > .0004 and not look:  # the smallest way out that changes evenly from thread to thread: made smooth and brought back out, over and over
            for turn in range(TURNS):
                out, much, after = need(live, .0002); go[live] += out
                for _ in range(6):
                    go = .5 * go + .5 * (A @ go); go[held] = 0
                go *= .985
            for turn in range(12):
                out, much, after = need(live, .0002 if turn < 11 else 0); go[live] += out
                if much.max() < .0003:
                    break
        told.append(f"{fit} {before} -> {after} ({np.linalg.norm(go, axis=1).max() * 1000:.0f} mm)")
        go[np.linalg.norm(go, axis=1) < h["step"] / 2] = 0
        if not look and go.any():
            a["fit_" + fit] = np.round((a["fit_" + fit] * h["step"] + go[one]) / h["step"]).astype(a["fit_" + fit].dtype)
    print(f"{name:14}", *told, sep="  ", flush=True)
    if not look:
        h.pop("arrays"); h["outside"] = stamp(a); pack.write(f, a, **h)


if __name__ == "__main__":
    look = "look" in sys.argv
    for name in [x for x in sys.argv[1:] if x != "look"] or [n[:-7] for n in sorted(os.listdir(os.path.join(paths.PEOPLE, "outfits"))) if n.endswith(".people")]:
        if pack.read(os.path.join(paths.PEOPLE, "outfits", name + ".people"))[0]["slot"] in ("top", "bottom", "full"):
            main(name, look)
