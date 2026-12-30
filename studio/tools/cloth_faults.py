"""cloth_faults.py folder [show] : what is wrong with the garments in the frames cloth_frames.cjs wrote, measured with libigl (exact predicates, Embree), so that nobody has to find it in a picture.
skin   cm2 of drawn skin that lies in front of the cloth worn over it and can be seen, and how far it stands out
under  cm2 of a garment that lies in front of the one worn over it, trousers through a shirt, and can be seen, but not from beneath, where a seat is
crease cm of sharp folds (over 50 degrees) that the garment does not have where nobody moves: puckers and dents
cut    cm2 of drawn skin and of trousers beneath a top whose faces the garment goes through, wherever that is, seen or not
cross  pairs of faces of a garment that go through one another, over those it has at rest
Each with the place where it is worst: height on the upright person, left (+) or right (-) of the middle, front (+) or back (-), in cm. Ends with the worst of each garment."""
import glob
import json
import os
import sys

import igl
import igl.embree
import igl.predicates
import numpy as np
from scipy.spatial import cKDTree

SKIN, UNDER, CREASE, CROSS = 1., 1.5, 150., 700  # cm2, cm2, cm, pairs: more than that is seen; folds only where nobody sits, crouches or lies: there cloth has to fold
UPRIGHT = ("random", "idle", "walk", "run", "phone", "talk", "wave", "dance")


def normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); a = np.linalg.norm(n, axis=1); return n / np.maximum(a, 1e-12)[:, None], a / 2


def pairs(F):
    """Edges between two faces, and those faces; the edges of one face alone."""
    e = np.stack([F, np.roll(F, -1, 1)], 2).reshape(-1, 2); of = np.repeat(np.arange(len(F)), 3); k = np.sort(e, 1); u, inv, c = np.unique(k, axis=0, return_inverse=True, return_counts=True); inv = inv.reshape(-1); o = np.argsort(inv, kind="stable"); at = np.r_[0, np.cumsum(c)][:-1]; two = c == 2
    return u[two], of[o[at[two]]], of[o[at[two] + 1]], u[c == 1]


def where(p):
    return f"y {p[1] * 100:4.0f} x {p[0] * 100:+4.0f} z {p[2] * 100:+4.0f}"


def read(f):
    h = json.load(open(f)); b = open(f[:-5] + ".bin", "rb").read(); at = 0

    def take(n, kind):
        nonlocal at
        a = np.frombuffer(b, kind, n, at); at += n * 4; return a
    h["skin"] = take(h["skin"], "<u4").reshape(-1, 3).astype(np.int64); h["drawn"] = take(h["drawn"], "<u4").astype(bool); h["bare"] = take(h["bare"], "<f4").reshape(-1, 3).astype(float)
    for g in h["garments"]:
        F = take(g["index"], "<u4").reshape(-1, 3).astype(np.int64); g["rest"] = take(g["rest"], "<f4").reshape(-1, 3).astype(float); g["limb"] = take(g["limb"], "<f4").astype(int); g["F"] = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    h["at"] = [(t, take(h["points"] * 3, "<f4").reshape(-1, 3).astype(float), [take(g["points"] * 3, "<f4").reshape(-1, 3).astype(float) for g in h["garments"]]) for t in h["frames"]]; return h


def crossed(V, F):
    return len(igl.predicates.find_self_intersections(np.ascontiguousarray(V), np.ascontiguousarray(F))[1])


def cut(S, h, at, k):
    """The plainest question: cm2 of the skin, drawn or not, and of what is worn beneath, whose faces this garment's own faces go through (exact predicates)."""
    g = h["garments"][k]; F = np.ascontiguousarray(g["F"]); V = np.ascontiguousarray(at[k]); under = [(S, h["skin"][h["drawn"]])] + [(at[j], u["F"]) for j, u in enumerate(h["garments"]) if g["slot"] == "top" and u["slot"] == "bottom"]; out = 0.
    for W, T in under:
        W, T = np.ascontiguousarray(W), np.ascontiguousarray(T.astype(np.int64)); i = np.unique(igl.predicates.find_intersections(W, T, V, F)[1][:, 0]); out += normals(W, T[i])[1].sum() * 1e4 if len(i) else 0
    return out


def look(h):
    out = []
    for g in h["garments"]:
        g["edges"] = pairs(g["F"]); g["n0"] = normals(g["rest"], g["F"])[0]; g["cross0"] = crossed(g["rest"], g["F"])
    for t, S, at in h["at"]:
        start = np.cumsum([0] + [len(x) for x in at]); V = np.concatenate(at); F = np.concatenate([g["F"] + o for g, o in zip(h["garments"], start)]); whose = np.repeat(np.arange(len(at)), [len(g["F"]) for g in h["garments"]]); rest = np.concatenate([g["rest"] for g in h["garments"]]); n, _ = normals(V, F)
        rim = np.concatenate([V[g["edges"][3] + o] for g, o in zip(h["garments"], start)]); rim = (rim[:, :1] * (1 - np.linspace(0, 1, 5)[:, None]) + rim[:, 1:] * np.linspace(0, 1, 5)[:, None]).reshape(-1, 3)
        T = h["skin"][h["drawn"]]; m, area = normals(S, T); c = S[T].mean(1); d2, I, C = igl.point_mesh_squared_distance(c, V, F); over = ((c - C) * n[I]).sum(1); ok = (over > .0012) & (d2 < .015 ** 2) & (np.linalg.norm(h["bare"][T].mean(1) - rest[F[I]].mean(1), axis=1) < .06) & ((m * n[I]).sum(1) > .3) & (over > .7 * np.sqrt(d2)); ok[ok] = cKDTree(rim).query(C[ok])[0] > .004
        E = igl.embree.EmbreeIntersector(); E.init(V.astype(np.float32), F.astype(np.int32)); seen = np.flatnonzero(ok); seen = np.array([i for i in seen if not E.intersectRay((c[i] + m[i] * 5e-4).astype(np.float32), m[i].astype(np.float32), 0., .12)[0]], int)
        order = [dict(top=2, full=2, bottom=1).get(g["slot"], 0) for g in h["garments"]]
        for k, g in enumerate(h["garments"]):
            deep = 0., 0., ""  # what is worn beneath this one
            for j, u in enumerate(h["garments"]):
                if order[j] < order[k]:
                    U = u["F"]; m2, a2 = normals(at[j], U); c2 = at[j][U].mean(1); mine = np.flatnonzero(whose == k); e2, I2, C2 = igl.point_mesh_squared_distance(c2, V, F[mine]); I2 = mine[I2]; o2 = ((c2 - C2) * n[I2]).sum(1); q = (o2 > .0012) & (m2[:, 1] > -.5) & (e2 < .015 ** 2) & ((m2 * n[I2]).sum(1) > .3) & (o2 > .7 * np.sqrt(e2)) & (np.linalg.norm(u["rest"][U].mean(1) - rest[F[I2]].mean(1), axis=1) < .06); q[q] = cKDTree(rim).query(C2[q])[0] > .005
                    q = np.array([x for x in np.flatnonzero(q) if E.intersectRay_first((c2[x] + m2[x] * 5e-4).astype(np.float32), m2[x].astype(np.float32), 0., .12)[0] < 0], int)
                    if len(q):
                        deep = max(deep, (a2[q].sum() * 1e4, o2[q].max() * 1000, where(u["rest"][U[q[o2[q].argmax()]]].mean(0))))
            i = seen[whose[I[seen]] == k]; far = over[i].max() * 1000 if len(i) else 0.; r = dict(name=g["name"], who=h["who"], clip=h["clip"], t=t, skin=area[i].sum() * 1e4, far=far, skin_at=where(rest[F[I[i[over[i].argmax()]]]].mean(0)) if len(i) else ""); r["spot"] = None
            if len(i):  # the middle of the largest patch, for a picture straight at it
                q = cKDTree(c[i]).query_ball_point(c[i], .02); b = i[q[np.argmax([area[i[j]].sum() for j in q])]]; r["spot"] = c[b].mean(0).tolist(), m[b].mean(0).tolist()
            u, a, b, _ = g["edges"]; trunk = (g["limb"][g["F"]] < 0).any(1); N = normals(at[k], g["F"])[0]; now = (N[a] * N[b]).sum(1); then = (g["n0"][a] * g["n0"][b]).sum(1); s = (now < np.cos(np.radians(50))) & (then > np.cos(np.radians(30))) & trunk[a] & trunk[b]; l = np.linalg.norm(at[k][u[s, 0]] - at[k][u[s, 1]], axis=1); mid = g["rest"][u[s]].mean(1); r["under"], r["under_far"], r["under_at"] = deep; r["crease"] = l.sum() * 100 * h["clip"].startswith(UPRIGHT); r["crease_at"] = ""
            if len(l):
                q = cKDTree(mid).query_ball_point(mid, .05); r["crease_at"] = where(mid[np.argmax([l[j].sum() for j in q])])
            r["cut"] = cut(S, h, at, k)
            r["cross"] = crossed(at[k], g["F"]) - g["cross0"]; r["cross0"] = g["cross0"]; out.append(r)
    return out


def main():
    from concurrent.futures import ProcessPoolExecutor
    files = sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))); show = "show" in sys.argv[2:]
    with ProcessPoolExecutor(int(os.environ.get("N", 3))) as pool:
        all_ = [r for l in pool.map(one, files) for r in l]
    bad = 0
    for name in sorted({r["name"] for r in all_}):
        mine = [r for r in all_ if r["name"] == name]; line = []
        for k, most, unit, at in (("skin", SKIN, "cm2", "skin_at"), ("under", UNDER, "cm2", "under_at"), ("crease", CREASE, "cm", "crease_at"), ("cross", CROSS, "pairs", None)):
            w = max(mine, key=lambda r: r[k]); f = w[k] > most; bad += f; line.append(f"{'FAULT ' if f else ''}{k} {w[k]:.1f} {unit}" + (f" ({w[dict(skin='far', under='under_far')[k]]:.1f} mm)" if k in ("skin", "under") and w[k] else "") + (f" [{w['who']} {w['clip']} {w['t']}{' ' + w[at] if at else ''}]" if w[k] > 0 else ""))
        print(f"{name:14}", " | ".join(line), f"| crossed at rest {max(r['cross0'] for r in mine)}")
        if show:
            for r in mine:
                print("     ", r["who"], f"{r['clip']:10} {r['t']:4} skin {r['skin']:5.1f} ({r['far']:4.1f}) {r['skin_at']:24} under {r['under']:5.1f} {r['under_at']:24} crease {r['crease']:5.1f} {r['crease_at']:24} cut {r['cut']:5.1f} cross {r['cross']}")
    print("faults", bad); sys.exit(bad > 0)


def one(f):
    return look(read(f))


if __name__ == "__main__":
    main()
