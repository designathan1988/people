"""finer.py [garment ...] [count] : no face of cloth cuts a curve by more than CUT metres. The meshes have small faces at hems and collars and long ones over the trunk, up to 17 cm; where the body is round such a face is seen as a polygon, and no
cloth can be laid smoothly with it. Every edge whose middle lies further than that from the curve its two ends tell (their places and ways out) is halved, its middle put on that curve; again until none is left. The same edge of two pieces that
meet is halved alike. Between two rounds the diagonal of every two faces is laid the shorter way round (Delaunay): long thin faces shade as creases. New points are tied to the skin and to the bones as the mean of the two ends, and set right for every fit. Once a file (`finer`). After it: outside.py, veil.py, and doit for the levels."""
import os
import sys

import numpy as np

import compose
import outside
import pack
import paths

CUT, LEAST, ROUNDS = .0012, .020, 6  # metres; no edge shorter than LEAST is halved


def ways(P, T, one):
    n = one.max() + 1; c = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); N = np.zeros((n, 3)); e = [P[T[:, (k + 1) % 3]] - P[T[:, k]] for k in range(3)]; l = [np.maximum(np.linalg.norm(x, axis=1), 1e-9) for x in e]
    for k in range(3):  # by the angle a face has at the point: many small faces on one side count no more than one large one on the other
        a = np.arccos(np.clip(-(e[k] * e[k - 1]).sum(1) / l[k] / l[k - 1], -1, 1)); np.add.at(N, one[T[:, k]], c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12) * a[:, None])
    return (N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12))[one]


def middle(P, N, a, b):
    """The middle of a curve that starts and ends along the cloth."""
    d = P[b] - P[a]; u = d - N[a] * (d * N[a]).sum(1, keepdims=True); v = d - N[b] * (d * N[b]).sum(1, keepdims=True); return (P[a] + P[b]) / 2 + (u - v) / 8


def two(A, S, a, b, top, dtype, many=4):
    """Two rows of what a point hangs on, and by how much, into one: the four that count most."""
    I = np.concatenate([A[a], A[b]], 1).astype(int); W = np.concatenate([S[a], S[b]], 1).astype(float); o = np.argsort(I, 1, kind="stable"); I, W = np.take_along_axis(I, o, 1), np.take_along_axis(W, o, 1)
    for k in range(I.shape[1] - 1, 0, -1):
        same = I[:, k] == I[:, k - 1]; W[same, k - 1] += W[same, k]; W[same, k] = 0
    o = np.argsort(-W, 1, kind="stable")[:, :many]; I, W = np.take_along_axis(I, o, 1), np.take_along_axis(W, o, 1); W = np.round(W / W.sum(1, keepdims=True) * top).astype(int); W[:, 0] += top - W.sum(1); return I.astype(A.dtype), W.astype(dtype)


def laid(T, P):
    """Diagonals turned until no two faces that share one look at it under more than 180 degrees together; none over a fold. P: the places on every kind of body."""
    T = [list(t) for t in T]
    for turn in range(30):
        of = {}
        for i, t in enumerate(T):
            for k in range(3):
                of.setdefault((min(t[k], t[k - 1]), max(t[k], t[k - 1])), []).append(i)
        A = np.array(T); touched, many = set(), 0
        E = np.array([(a, b, *f) for (a, b), f in of.items() if len(f) == 2]); c = np.array([[next(x for x in T[i] if x != a and x != b) for i in (f, g)] for a, b, f, g in E]); worst = np.full(len(E), 9.0); bad = np.zeros(len(E)); a, b = E[:, 0], E[:, 1]
        for Q in P:
            angle = lambda o: np.arccos(np.clip(((Q[a] - Q[o]) * (Q[b] - Q[o])).sum(1) / np.maximum(np.linalg.norm(Q[a] - Q[o], axis=1) * np.linalg.norm(Q[b] - Q[o], axis=1), 1e-12), -1, 1)); bad = np.maximum(bad, angle(c[:, 0]) + angle(c[:, 1])); n = np.cross(Q[A[:, 1]] - Q[A[:, 0]], Q[A[:, 2]] - Q[A[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); worst = np.minimum(worst, (n[E[:, 2]] * n[E[:, 3]]).sum(1))
        for i in np.argsort(-bad):
            a_, b_, f, g = E[i]; u, v = c[i]
            if bad[i] < np.pi + .02:
                break
            if worst[i] < .75 or f in touched or g in touched or (min(u, v), max(u, v)) in of:
                continue
            t = T[f]; k = t.index(a_); a_, b_ = (a_, b_) if t[(k + 1) % 3] == b_ else (b_, a_); T[f], T[g] = [a_, v, u], [v, b_, u]; touched |= {f, g}; many += 1
        if not many:
            break
    return np.array(T)


def main(name, only_count=False):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = {k: v for k, v in a.items() if not k.startswith("index_") and k != "sewn"}
    if h.get("finer") or h["slot"] not in ("top", "bottom", "full"):
        return
    fits = [k for k in "mfgb" if "fit_" + k in a]; body = {k: outside.body(outside.WEARERS[k][len(outside.WEARERS[k]) // 2])[0] for k in fits}; T = a["index"].astype(int); P = {k: np.asarray(compose.garment_points(a, h, k, body[k]), float) for k in fits}; first = len(T); one = np.unique(np.round(P[fits[0]], 5), axis=0, return_inverse=True)[1].reshape(-1); told = []
    for turn in range(ROUNDS):
        E = np.sort(one[np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])], 1); C = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); n = one.max() + 1; key, at, back = np.unique(E[:, 0] * n + E[:, 1], return_index=True, return_inverse=True); back = back.reshape(-1); x, y = C[at].T; cut = np.zeros(len(key)); N = {k: ways(P[k], T, one) for k in fits}
        for k in fits:
            l = np.linalg.norm(P[k][x] - P[k][y], axis=1); bow = np.linalg.norm(middle(P[k], N[k], x, y) - (P[k][x] + P[k][y]) / 2, axis=1); sharp = (N[k][x] * N[k][y]).sum(1) < .35; cut = np.maximum(cut, np.where((l > LEAST) & ~sharp, bow, 0))  # a fold is no curve
        halve = cut > CUT; told.append(int(halve.sum()))
        if only_count or not halve.any():
            break
        # one new point for each edge of each piece (its place in the picture is its own), at one place for all of them
        which = halve[back]; own = np.sort(C, 1); m = len(one); half, pick, to = np.unique(own[:, 0] * m + own[:, 1], return_index=True, return_inverse=True); to = to.reshape(-1); used = which[pick]; new = np.full(len(half), -1); new[used] = m + np.arange(used.sum()); p, q = own[pick[used]].T
        for k in fits:
            P[k] = np.concatenate([P[k], middle(P[k], N[k], p, q)])
        ti, ts = two(a["tie"], a["tie_share"], p, q, 65535, "u2"); bi, bs = two(a["bones"], a["shares"], p, q, 255, "u1"); a["tie"], a["tie_share"] = np.concatenate([a["tie"], ti]), np.concatenate([a["tie_share"], ts]); a["bones"], a["shares"] = np.concatenate([a["bones"], bi]), np.concatenate([a["shares"], bs]); a["uv"] = np.concatenate([a["uv"], np.round((a["uv"][p].astype(float) + a["uv"][q]) / 2).astype("u2")])
        if "layer" in a:
            a["layer"] = np.concatenate([a["layer"], np.minimum(a["layer"][p], a["layer"][q])])
        for k, v in list(a.items()):
            if k not in ("tie", "tie_share", "bones", "shares", "uv", "layer", "index") and not k.startswith("fit_") and len(v) == m:
                raise SystemExit("what is %s for a new point?" % k)
        one = np.concatenate([one, one.max() + 1 + np.unique(back[pick[used]], return_inverse=True)[1].reshape(-1)]); M = new[to].reshape(3, -1).T; out = []
        for t, w in zip(T, M):  # by how many of its edges are halved
            i, j, l = t; u, v, z = w; s = (u >= 0) + (v >= 0) * 2 + (z >= 0) * 4
            if s in (2, 6): i, j, l, u, v, z = j, l, i, v, z, u; s = (u >= 0) + (v >= 0) * 2 + (z >= 0) * 4
            if s in (4, 5): i, j, l, u, v, z = l, i, j, z, u, v; s = (u >= 0) + (v >= 0) * 2 + (z >= 0) * 4
            if s == 0: out.append((i, j, l))
            elif s == 1: out += [(i, u, l), (u, j, l)]
            elif s == 3: out += [(u, j, v)] + ([(i, u, v), (i, v, l)] if np.linalg.norm(P[fits[0]][i] - P[fits[0]][v]) < np.linalg.norm(P[fits[0]][u] - P[fits[0]][l]) else [(i, u, l), (u, v, l)])
            else: out += [(i, u, z), (u, j, v), (z, v, l), (u, v, z)]
        T = laid(out, list(P.values()))
    if only_count:
        print(f"{name:14} {first:6d} faces, edges that cut a curve by more than {CUT * 1000:.1f} mm: {told[0]:4d}, the worst {cut.max() * 1000:.0f} mm", flush=True); return
    old = len(a["fit_" + fits[0]]); few = dict(a, index=T)
    for k in fits:
        few["fit_" + k] = np.zeros((len(one), 3), "f8"); base = np.asarray(compose.garment_points(dict(few), h, k, body[k]), float); q = np.round((P[k] - base) / h["step"]); q[:old] = a["fit_" + k]; print(end="" if np.abs(q).max() < 32767 else f"{name} {k}: a point lies too far from the skin\n"); a["fit_" + k] = np.clip(q, -32767, 32767).astype(a["fit_" + k].dtype)
    a["index"] = T.astype("u2" if len(one) < 65536 else "u4"); h.pop("arrays"); h["finer"] = 1; pack.write(f, a, **h); print(f"{name:14} faces {first} -> {len(T)}, points {old} -> {len(one)}; edges halved {told}", flush=True)


if __name__ == "__main__":
    count = "count" in sys.argv; names = [n for n in sys.argv[1:] if n != "count"]
    for name in names or [n[:-7] for n in sorted(os.listdir(os.path.join(paths.PEOPLE, "outfits"))) if n.endswith(".people")]:
        main(name, count)
