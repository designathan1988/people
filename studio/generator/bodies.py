"""One person's bare geometry: the MakeHuman body moved onto the joints of a reference body, the scanned face on top, one neck."""
import functools
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import sparse
from scipy.interpolate import RBFInterpolator
from scipy.optimize import minimize
from scipy.spatial import cKDTree

import headfit
import ict
import mh
import paths
from meshes import Surface, adjacency, boundary_loops, normals, smooth, triangles

AGE = dict(adult=0.5, young=0.34, elder=0.88, child=0.21)
NEXT = dict(pelvis="spine_01", spine_01="spine_02", spine_02="spine_03", spine_03="neck", neck="head", clavicle="upperarm", upperarm="forearm", forearm="hand",
            hand="middle_01", thigh="calf", calf="foot", thumb_01="thumb_02", thumb_02="thumb_03", index_01="index_02", index_02="index_03", middle_01="middle_02",
            middle_02="middle_03", ring_01="ring_02", ring_02="ring_03", pinky_01="pinky_02", pinky_02="pinky_03")
MAIN = [n for n in mh.bone_names() if not any(k in n for k in ("thumb", "index", "middle", "ring", "pinky", "root", "toe"))]


def child_of(name):
    side = name[-2:] if name[-2:] in ("_l", "_r") else ""
    n = NEXT.get(name[:-2] if side else name)
    return n and n + side


def _proportions(i):
    """Height and proportions of the MakeHuman body whose bones are as long as those of reference body i."""
    b = mh.skeleton()["bodies"][i]
    J = b["joints_m"]
    base = dict(gender=0.0 if b["sex"] == "f" else 1.0, muscle=0.5, weight=0.5, african=1, asian=1, caucasian=1)
    pairs = [("thigh_l", "calf_l", 1), ("calf_l", "foot_l", 1), ("upperarm_l", "forearm_l", 1), ("forearm_l", "hand_l", 1), ("thigh_l", "neck", 1), ("neck", "head", 1), ("thigh_l", "thigh_r", .6), ("upperarm_l", "upperarm_r", 1)]
    want = np.array([np.linalg.norm(np.subtract(J[a], J[c])) for a, c, _ in pairs])
    k = np.array([w for *_, w in pairs])
    age0 = AGE[b["age"]]

    def miss(x):
        j = mh.joints(mh.shape(height=float(np.clip(x[0], 0, 1)), proportions=float(np.clip(x[1], 0, 1)), age=float(np.clip(x[2], .15, 1)), **base))
        have = np.array([np.linalg.norm(j[a] - j[c]) for a, c, _ in pairs])
        return (((have - want) * k) ** 2).sum() + 2e-3 * (x[2] - age0) ** 2 + 1e-3 * ((np.abs(x[:2] - .5) > .5) * (np.abs(x[:2] - .5) - .5)).sum()
    r = minimize(miss, [.5, .5, age0], method="Nelder-Mead", options=dict(maxiter=90, xatol=1e-3))
    return [float(np.clip(r.x[0], 0, 1)), float(np.clip(r.x[1], 0, 1)), float(np.clip(r.x[2], .15, 1))]


@functools.lru_cache(None)
def proportions():
    kept = os.path.join(paths.CACHE, "proportions.json")
    if not os.path.exists(kept):
        with ProcessPoolExecutor(4) as pool:
            json.dump(list(pool.map(_proportions, range(16))), open(kept, "w"))
    return json.load(open(kept))


def turn(a, b):
    """The smallest rotation that takes direction a to direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), a @ b
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def seat(v, J):
    """Affine move of each bone that takes the joints of v to the places J. Returns (53, 3, 4)."""
    j = mh.joints(v)
    names, parents = mh.bone_names(), mh.bone_parents()
    out = {}
    hips = (np.add(J["thigh_l"], J["thigh_r"]) - j["thigh_l"] - j["thigh_r"]) / 2
    for n in names:
        want, have = np.array(J[n], float), j[n]
        c = child_of(n)
        r = np.eye(3)
        if n == "pelvis":
            out[n] = (r, hips); continue
        if n in ("head", "root") or n.startswith("foot"):
            out[n] = (r, want - have if n != "root" else np.zeros(3)); continue
        if n.startswith("toe"):
            out[n] = out.get("foot" + n[-2:]) or (r, np.array(J["foot" + n[-2:]]) - j["foot" + n[-2:]]); continue
        if c:
            a, b = j[c] - have, np.array(J[c]) - want
            if n == "hand_l" or n == "hand_r":  # the hand keeps its shape: turned by its whole fan of knuckles
                k = [f + n[-2:] for f in ("index_01", "middle_01", "ring_01", "pinky_01")]
                A, B = np.array([j[x] - have for x in k]), np.array([np.array(J[x]) - want for x in k])
                u, _, vt = np.linalg.svd(A.T @ B)
                r = (vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T) * np.sqrt((B ** 2).sum() / (A ** 2).sum())
            else:
                d = a / np.linalg.norm(a)
                stretch = np.linalg.norm(b) / np.linalg.norm(a)
                if any(k in n for k in ("index", "middle", "ring", "pinky", "thumb")):
                    stretch = np.clip(stretch, .8, 1.25)
                side = 1.0 if "spine" in n else stretch ** .35
                r = turn(a, b) @ (np.eye(3) * side + (stretch - side) * np.outer(d, d)) if "spine" not in n else np.eye(3)
        elif "_03_" in n:
            r = out[n.replace("_03_", "_02_")][0]
        out[n] = (r, want - r @ have)
    return np.stack([np.concatenate([out[n][0], np.asarray(out[n][1])[:, None]], 1) for n in names])


def move(m, w, p):
    return np.einsum("ib,bij->ij" if False else "ib,bjk->ijk", w, m) @ np.concatenate([p, np.ones((len(p), 1))], 1)[:, :, None]


@functools.lru_cache(None)
def soft_weights():
    """The rig's weights, a little softer, at most four a point."""
    w = mh.weights().copy()
    q, _ = headfit.body_quads()
    a = adjacency(q, len(w))
    body = np.zeros(len(w), bool); body[np.unique(q)] = True
    w = smooth(w, a, 3, 0.5, body)
    return four(w)


def four(w):
    k = np.argsort(-w, 1)[:, 4:]
    w = w.copy(); np.put_along_axis(w, k, 0, 1)
    return w / w.sum(1, keepdims=True)


def raw_body(ref, extra=(), weight=0.5, muscle=0.5, african=1, asian=1, caucasian=1, age=None, gender=None):
    b = mh.skeleton()["bodies"][ref]
    h, p, a = proportions()[ref]
    g = (0.0 if b["sex"] == "f" else 1.0) if gender is None else gender
    return mh.shape(extra=extra, gender=g, age=a if age is None else age, muscle=muscle, weight=weight, height=h, proportions=p, african=african, asian=asian, caucasian=caucasian)


def seated(ref, v):
    """v moved onto reference body ref, and the per-bone moves used."""
    J = mh.skeleton()["bodies"][ref]["joints_m"]
    m = seat(v, J)
    out = move(m, soft_weights(), v)[:, :, 0]
    return out, m


@functools.lru_cache(None)
def neck_tie():
    """What joins the two meshes: which scanned faces stay, how far each scanned point yields to the body's neck, and the strip between."""
    d, f = ict.load(), headfit.fit()
    v = headfit.neutral()
    loop, above = headfit.neck_loop()
    q, tq = headfit.body_quads()
    p = f["off"].copy()  # the scan laid on the neutral body
    p[f["skin"]] = np.einsum("ic,icd->id", f["parts"], v[f["tri"]])
    # height above the neck loop, measured along the neck: the loop is a tilted ring
    ring = v[loop]
    c = ring.mean(0)
    _, _, vt = np.linalg.svd(ring - c)
    up = vt[2] * np.sign(vt[2, 1])
    angle = np.arctan2(ring[:, 0], ring[:, 2])
    order = np.argsort(angle)
    lift = np.interp(np.arctan2(p[:, 0] - c[0], p[:, 2] - c[2]), np.r_[angle[order] - 2 * np.pi, angle[order], angle[order] + 2 * np.pi], np.tile((ring[order] - c) @ up, 3))
    h = (p - c) @ up - lift
    skin = np.zeros(len(p), bool); skin[f["skin"]] = True
    # the scan is cut along a level ring just above the loop: crossed faces are clipped, new points lie on their edges
    fs, ts = d["fv"][:headfit.FACES], d["ft"][:headfit.FACES]
    n, nt = len(p), len(d["vt"])
    level = 0.007
    cuts, tcuts, faces, tfaces = {}, {}, [], []
    side = h - level
    side[~skin] = 1
    crossed = (side[fs] < 0).any(1) & (side[fs] > 0).any(1)
    whole = (side[fs] >= 0).all(1)
    for f4, t4 in zip(fs[crossed], ts[crossed]):
        k = 3 if f4[2] == f4[3] else 4
        poly, tpoly = [], []
        for i in range(k):
            a, b, ta, tb = int(f4[i]), int(f4[(i + 1) % k]), int(t4[i]), int(t4[(i + 1) % k])
            if side[a] >= 0:
                poly.append(a); tpoly.append(ta)
            if (side[a] >= 0) != (side[b] >= 0):
                e = (min(a, b), max(a, b))
                w = side[e[0]] / (side[e[0]] - side[e[1]])
                poly.append(cuts.setdefault(e, (n + len(cuts), w))[0])
                te = (ta, tb) if a < b else (tb, ta)
                tpoly.append(tcuts.setdefault(te, (nt + len(tcuts), w))[0])
        for i in range(1, len(poly) - 1):
            faces.append([poly[0], poly[i], poly[i + 1], poly[i + 1]]); tfaces.append([tpoly[0], tpoly[i], tpoly[i + 1], tpoly[i + 1]])

    def grown(c, size):
        r = np.arange(size + len(c)); m = sparse.lil_matrix((size + len(c), size))
        m[np.arange(size), np.arange(size)] = 1
        for (a, b), (i, w) in c.items():
            m[i, a] = 1 - w; m[i, b] = w
        return m.tocsr()
    G, Gt = grown(cuts, n), grown(tcuts, nt)
    fv = np.concatenate([fs[whole], np.array(faces, int)]); ft = np.concatenate([ts[whole], np.array(tfaces, int)])
    low = max((l for l in boundary_loops(fv) if min(l) >= n), key=len)
    # the scan yields to the body along the neck: fully at the cut, not at all under the jaw
    jaw = np.interp(np.degrees(np.abs(np.arctan2(p[:, 0] - c[0], p[:, 2] - c[2]))), [0, 40, 80, 120, 180], [0.045, 0.052, 0.07, 0.08, 0.085])
    t = np.clip((h - level) / (jaw - level), 0, 1)
    give = np.where(skin, 1 - t * t * (3 - 2 * t), 0.0)
    return dict(grow=G, grow_uv=Gt, fv=fv, ft=ft, low=np.array(low), give=give, height=h, loop=loop, above=above, up=up, center=c)


def zipper(a, b, pa, pb):
    """Triangles between two closed rings, whatever their sense of turn; they face away from the rings' axis."""
    def sense(p):
        q = p - p.mean(0)
        return np.cross(q, np.roll(q, -1, 0)).sum(0)
    if sense(pa) @ sense(pb) < 0:
        b, pb = b[::-1], pb[::-1]
    k = int(np.linalg.norm(pb - pa[0], axis=1).argmin())
    b, pb = np.roll(b, -k), np.roll(pb, -k, 0)
    n, m, i, j, out, place = len(a), len(b), 0, 0, [], []
    while i < n or j < m:
        i1, j1 = (i + 1) % n, (j + 1) % m
        da = np.linalg.norm(pa[i1] - pb[j % m]) if i < n else 1e9
        db = np.linalg.norm(pb[j1] - pa[i % n]) if j < m else 1e9
        if da < db:
            out.append((a[i1], a[i % n], b[j % m])); place.append((pa[i1], pa[i % n], pb[j % m])); i += 1
        else:
            out.append((a[i % n], b[j % m], b[j1])); place.append((pa[i % n], pb[j % m], pb[j1])); j += 1
    out, place = np.array(out), np.array(place)
    nor = np.cross(place[:, 1] - place[:, 0], place[:, 2] - place[:, 0])
    if (nor * (place.mean(1) - pa.mean(0))).sum() < 0:
        out = out[:, ::-1]
    return out


@functools.lru_cache(None)
def _skin_net():
    return adjacency(headfit.body_quads()[0], mh.BODY_VERTS)


def dressed(v):
    """The body as it is under a lining, for everybody: the chest is one smooth form without tips. It is never seen bare, and cloth must not show more than cloth."""
    A, n = _skin_net(), mh.BODY_VERTS; p = v[:n].copy(); q = p.copy(); size = p[:, 1].max() / 1.60; quads = headfit.body_quads()[0]; tip = p[8441:8466].mean(0); skin = np.zeros(n, bool); skin[np.unique(quads)] = True
    for side in (1, -1):
        c = tip * [side, 1, 1]; far = np.linalg.norm(p - c, axis=1) / size; ring = np.flatnonzero(skin & (far > 0.032) & (far < 0.066) & (p[:, 2] > c[2] - .055 * size)); x = p[ring] - c
        # looking at it straight on: heights over a plane, measured around the place and carried on across it
        w = np.linalg.svd(x - x.mean(0), full_matrices=False)[2][2]; w = w * np.sign(w[2]); a = np.cross([0, 1.0, 0], w); a /= np.linalg.norm(a); b = np.cross(w, a)
        form = RBFInterpolator(np.stack([x @ a, x @ b], 1) / size, x @ w / size, kernel="thin_plate_spline", smoothing=1e-9); k = np.flatnonzero(skin & (far < .060)); y = p[k] - c; u = np.stack([y @ a, y @ b], 1)
        # the net itself has rings of tiny faces there; cloth is cut after it and would pucker: its points are spread evenly
        on = (p - c) @ np.stack([a, b], 1); inner = np.flatnonzero(skin & (far < 0.036)); r = np.linalg.norm(on[inner], axis=1); order = np.sort(r); m = len(inner); knots = np.unique(np.r_[0, np.linspace(0, m - 1, 9).astype(int)]); at = order[knots]; at[0] = 0; wide = r.max() * np.sqrt((knots + 1) / m); wide[0] = 0
        on[inner] *= (np.interp(r, at, wide) / np.maximum(r, 1e-9))[:, None]; u = on[k]; h = form(u / size) * size
        t = (far[k] < 0.036) * 1.0;  # it runs exactly through the points around, so nothing has to be blended
        q[k] = c + u @ np.stack([a, b]) + w[None] * ((y @ w) * (1 - t) + h * t)[:, None]
        near = (np.clip((.056 - far) / .02, 0, 1) * skin)[:, None]
        for _ in range(8):
            q = q + .5 * near * (A @ q - q)
    out = v.copy(); out[:n] = q; return out


HEAD_BACK = .008  # metres the ear may stand before the shoulder's joint, at rest


@functools.lru_cache(None)
def carriage(ref):
    """How far the head slides back upon the neck, so that it is carried above the shoulders and does not hang before them."""
    raw = raw_body(ref); v, m = seated(ref, raw); d, f = ict.load(), headfit.fit(); p = d["p"].astype(float); ear = (np.abs(p[:, 0]) > 7.6) & (np.abs(p[:, 1] - 1) < 1.5)
    x = p * f["scale"] + f["shift"] + headfit.carry(raw); h = m[mh.bone_names().index("head")]; x = x @ h[:, :3].T + h[:, 3]
    return min(mh.skeleton()["bodies"][ref]["joints_m"]["upperarm_l"][2] + HEAD_BACK - x[ear, 2].mean(), 0.0)


def face_on(ref, v_raw, v_seated, m, identity=None, extra=None):
    """The 26,719 scanned points on this body: the scan's own shape (identity, in its unit) carried by the body's sex, age and origin."""
    d, f = ict.load(), headfit.fit()
    p = d["p"].astype(float)
    if identity is not None:
        p = p + np.tensordot(identity, d["identity"], 1)
    x = p * f["scale"] + f["shift"] + headfit.carry(v_raw)
    if extra is not None:
        x = x + extra
    h = m[mh.bone_names().index("head")]
    x = x @ h[:, :3].T + h[:, 3]; x[:, 2] += carriage(ref)
    tie = neck_tie()
    g = tie["give"][f["skin"]][:, None]
    on = np.einsum("ic,icd->id", f["parts"], v_seated[f["tri"]])
    x[f["skin"]] = x[f["skin"]] * (1 - g) + on * g
    return tie["grow"] @ x


def face_weights():
    """Weights of the scanned points: those of the neck where it yields, the head bone elsewhere."""
    f, tie = headfit.fit(), neck_tie()
    w = np.zeros((len(ict.load()["p"]), 53))
    head = mh.bone_names().index("head")
    w[:, head] = 1
    on = np.einsum("ic,icb->ib", f["parts"], soft_weights()[f["tri"]])
    w[f["skin"]] = on
    face = tie["height"] > 0.10
    w[face] = 0; w[face, head] = 1
    return four(tie["grow"] @ w)
