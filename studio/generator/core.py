"""What every person shares: the points of body and scan in one row, the pieces drawn from them, their weights, their expressions."""
import functools
import os

import numpy as np

import bodies
import fuzz
import headfit
import ict
import mh
import pack
import paths
from meshes import barycentric, triangles

BODY = mh.BODY_VERTS
FACE_BOX, HEAD_BOX = (0.0, 0.2, 0.8, 0.8), (0.72, 0.0, 0.28, 0.28)
CUT = 0.0  # below this share a triangle of the body is always clothed and is never written out

ARKIT = ("eyeBlinkLeft eyeLookDownLeft eyeLookInLeft eyeLookOutLeft eyeLookUpLeft eyeSquintLeft eyeWideLeft eyeBlinkRight eyeLookDownRight eyeLookInRight "
         "eyeLookOutRight eyeLookUpRight eyeSquintRight eyeWideRight jawForward jawLeft jawRight jawOpen mouthClose mouthFunnel mouthPucker mouthLeft mouthRight "
         "mouthSmileLeft mouthSmileRight mouthFrownLeft mouthFrownRight mouthDimpleLeft mouthDimpleRight mouthStretchLeft mouthStretchRight mouthRollLower "
         "mouthRollUpper mouthShrugLower mouthShrugUpper mouthPressLeft mouthPressRight mouthLowerDownLeft mouthLowerDownRight mouthUpperUpLeft mouthUpperUpRight "
         "browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft cheekSquintRight noseSneerLeft noseSneerRight tongueOut").split()
GAME = ["blink", "joy", "sadness", "anger", "surprise", "brow_raise", "open", "round", "puckered", "spread", "shut", "look_left", "look_right"]


def both(name, w):
    return {name + "_L": w, name + "_R": w}


MIX = dict(
    blink=both("eyeBlink", 1),
    # the four feelings follow the action units of FACS (Friesen & Ekman): joy 6+12, sadness 1+4+15+17, anger 4+5+7+23, surprise 1+2+5+26
    joy={**both("mouthSmile", .78), **both("cheekRaiser", .70), **both("cheekSquint", .45), **both("eyeSquint", .22), **both("mouthUpperUp", .20), **both("mouthDimple", .15), **both("mouthLowerDown", .10), **both("browOuterUp", .06), "jawOpen": .04},
    sadness={**both("browInnerUp", .90), **both("browDown", .38), **both("mouthFrown", .60), "mouthShrugLower": .45, **both("mouthPress", .10), **both("eyeLookDown", .18), **both("eyeBlink", .10), **both("eyeSquint", .12)},
    anger={**both("browDown", 1.0), **both("eyeWide", .38), **both("eyeSquint", .55), **both("noseSneer", .22), **both("mouthPress", .50), "mouthRollLower": .22, "mouthRollUpper": .14, "mouthShrugLower": .22},
    surprise={**both("browInnerUp", .80), **both("browOuterUp", .82), **both("eyeWide", .46), "jawOpen": .30, "mouthFunnel": .10},
    brow_raise={**both("browInnerUp", .60), **both("browOuterUp", .75)},
    open={"jawOpen": .55, **both("mouthLowerDown", .15)},
    round={"mouthFunnel": .85, "jawOpen": .22},
    puckered={"mouthPucker": .9},
    spread={**both("mouthStretch", .55), **both("mouthSmile", .2), "jawOpen": .08, **both("mouthLowerDown", .25)},
    shut={**both("mouthPress", .45), "mouthRollLower": .25, "mouthRollUpper": .2},
    look_left={"eyeLookOut_L": .8, "eyeLookIn_R": .8},
    look_right={"eyeLookOut_R": .8, "eyeLookIn_L": .8},
)


def even_lids(raw):
    """The blink of the scans moves neighbouring points of a lid unevenly, and the closed edge would be ragged: each point goes as its neighbours go. The corners of the eye stay where they are."""
    q = ict.load()["fv"][ict.load()["material"] == "M_Face"]; q = q[(q < headfit.FACES).all(1)]; a, b = q.reshape(-1), np.roll(q, -1, 1).reshape(-1)
    from scipy import sparse
    m = sparse.coo_matrix((np.ones(len(a)), (a, b)), (headfit.FACES,) * 2).tocsr(); m = ((m + m.T) > 0).astype(float); m = sparse.diags(1 / np.maximum(np.asarray(m.sum(1)).ravel(), 1)) @ m
    p = ict.load()["p"].astype(float); near = lambda r: np.linalg.norm(p[r][:, None] - p[None, :headfit.FACES], axis=2).argmin(1)
    for n in ("eyeBlink_L", "eyeBlink_R"):
        x = raw[n][:headfit.FACES]; on = np.clip(np.linalg.norm(x, axis=1) / .022, 0, 1)[:, None]
        for _ in range(12):
            x = x + .6 * on * (m @ x - x)
        more = x - raw[n][:headfit.FACES]; raw[n] = np.concatenate([x, raw[n][headfit.FACES:]])
        for upper, _, g in fuzz.lash_plates():  # the lashes go with the edge they stand on
            raw[n][g] += more[near(g[0])]


def grow(x):
    """A move given for the scan's own points, continued on the points of the neck's cut."""
    return bodies.neck_tie()["grow"] @ x


@functools.lru_cache(None)
def expressions():
    """Named moves in metres of the neutral head, for the scan's points and the cut's: 13 of the game, then 52 of ARKit."""
    d, f = ict.load(), headfit.fit()
    raw = {str(n): d["expression"][i].astype(float) for i, n in enumerate(d["names"])}
    even_lids(raw); p = d["p"].astype(float)
    ark = {}
    for n in ARKIT:
        side = n.replace("Left", "_L").replace("Right", "_R") if n not in ("jawLeft", "jawRight", "mouthLeft", "mouthRight") else n
        if side in raw:
            ark[n] = raw[side]
        elif side + "_L" in raw:
            ark[n] = raw[side + "_L"] + raw[side + "_R"]
        elif n == "tongueOut":
            ark[n] = tongue_out(p, raw)
        else:
            raise KeyError(n)
    game = {k: sum(raw[n] * w for n, w in mix.items()) for k, mix in MIX.items()}
    out = {**game, **ark}
    give = 1 - bodies.neck_tie()["give"][:, None]
    return list(out), np.stack([grow(x * f["scale"] * give) for x in out.values()])


def tongue_out(p, raw):
    """The scan set has no tongue move: the jaw opens a little and the front of the tongue slides out and down."""
    m = raw["jawOpen"] * .30
    from_back = np.clip((p[:, 2] - 5.5) / 4.5, 0, 1) ** 1.5
    tongue = is_tongue()
    m = m.copy()
    m[tongue] += np.stack([0 * from_back, -.25 * from_back, 2.6 * from_back], 1)[tongue]
    return m


@functools.lru_cache(None)
def is_tongue():
    """The tongue is the two narrow islands of the drawing of gums and tongue that reach the front teeth."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    d = ict.load()
    fv, ft = d["fv"][14034:17006], d["ft"][14034:17006]
    n = len(d["vt"])
    a, b = ft.reshape(-1), np.roll(ft, -1, 1).reshape(-1)
    _, label = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)
    out = np.zeros(len(d["p"]), bool)
    for l in np.unique(label[ft[:, 0]]):
        rows = np.unique(fv[label[ft[:, 0]] == l])
        s = d["p"][rows]
        if np.abs(s[:, 0]).max() < 2.1 and s[:, 2].max() > 9:
            out[rows] = True
    return out


def always_clothed():
    """Triangles of the bare trunk and upper legs: every outfit covers them, so they never leave the generator."""
    v = headfit.neutral()
    q, _ = headfit.body_quads()
    j = mh.joints(v)
    w = mh.weights()
    names = mh.bone_names()
    arm = w[:, [i for i, n in enumerate(names) if any(k in n for k in ("arm", "hand", "thumb", "index", "middle", "ring", "pinky"))]].sum(1) > .5
    top = j["clavicle_l"][1] - .075
    low = j["thigh_l"][1] - .55 * (j["thigh_l"][1] - j["calf_l"][1])
    c = v[q].mean(1)
    top = top - .060 * (np.abs(c[:, 0]) > .105) - .060 * ((np.abs(c[:, 0]) > .100) & (c[:, 2] < j["upperarm_l"][2] + .015))  # an armhole may show the side below the arm, never the front
    return (c[:, 1] < top) & (c[:, 1] > low) & ~arm[q].all(1)


@functools.lru_cache(None)
def topology():
    """Pieces: name -> (triangles over render corners); corners: point and uv. Points: body, then scan with the cut."""
    d, tie = ict.load(), bodies.neck_tie()
    q, tq = headfit.body_quads()
    base = mh.base()
    vt = tie["grow_uv"] @ d["vt"].astype(float)
    corners, table, pieces = [], {}, {}

    def add(name, fv, uv):
        """fv (n,3) points, uv (n,3,2)"""
        rows = np.empty((len(fv), 3), int)
        for i in range(len(fv)):
            for k in range(3):
                key = (int(fv[i, k]), round(float(uv[i, k, 0]), 5), round(float(uv[i, k, 1]), 5), name)
                if key not in table:
                    table[key] = len(corners); corners.append(key)
                rows[i, k] = table[key]
        pieces.setdefault(name, []).append(rows)

    def scan(name, faces, tfaces, change):
        t, _ = triangles(faces)
        u, _ = triangles(tfaces)
        add(name, t + BODY, change(vt[u]))

    def boxed(uv):
        head = uv[:, :, 0].mean(1) > 1
        out = np.empty_like(uv)
        for m, off, (x, y, w, h) in ((~head, 0, FACE_BOX), (head, 1, HEAD_BOX)):
            out[m] = np.stack([(uv[m][..., 0] - off) * w + x, uv[m][..., 1] * h + y], -1)
        return out
    tile = lambda uv: uv - np.floor(uv[:, :1, :] * .9999 + 1e-6)
    scan("skin_face", tie["fv"], tie["ft"], boxed)
    m = d["material"]
    fv, ft = d["fv"], d["ft"]
    scan("mouth", fv[11144:13226], ft[11144:13226], lambda u: tile(u) * [.5, 1] + [.5, 0])
    scan("mouth", fv[14034:17006], ft[14034:17006], lambda u: tile(u) * [.5, 1])
    scan("teeth", fv[m == "M_Teeth"], ft[m == "M_Teeth"], tile)
    for side in ("Left", "Right"):
        # the eye is drawn as seen from the front: 3.2 cm of it across the picture
        for name, mat in (("eye", "M_Iris"), ("cornea", "M_Sclera")):
            t, _ = triangles(fv[m == mat + side])
            e = d["p"][t][..., :2] - [3.156 if side == "Left" else -3.156, 3.613]
            add(name, t + BODY, e / 3.2 + .5)
    scan("tear", fv[m == "M_LacrimalFluid"], ft[m == "M_LacrimalFluid"], lambda u: tile(u) * [.5, 1])
    scan("tear", fv[m == "M_EyeOcclusion"], ft[m == "M_EyeOcclusion"], lambda u: tile(u) * [.5, 1] + [.5, 0])
    # body: what clothes may leave bare, and the strip that closes the neck
    keep = ~tie["above"] & ~always_clothed()
    t, owner = triangles(q[keep])
    u, _ = triangles(tq[keep])
    add("skin_body", t, base["vt"][u])
    v = headfit.neutral()
    x = grow_neutral()
    low = tie["low"]
    strip = bodies.zipper(low + BODY, tie["loop"], x[low], v[tie["loop"]])
    allp = np.concatenate([v[:BODY], x])
    near = np.isin(q, tie["loop"]).any(1) & ~tie["above"]
    nt, _ = triangles(q[near]); nu, _ = triangles(tq[near])
    mid = v[nt].mean(1)
    uv = np.empty((len(strip), 3, 2))
    for i, s in enumerate(strip):
        c = allp[s]
        shared = [(np.isin(nt[k], s).sum() * -1.0 + np.linalg.norm(mid[k] - c.mean(0))) for k in range(len(nt))]
        k = int(np.argmin(shared))
        a, b, g = v[nt[k]]
        B = np.stack([b - a, g - a, np.cross(b - a, g - a) * 100], 1)
        w = np.linalg.solve(B, (c - a).T).T
        ua, ub, ug = base["vt"][nu[k]]
        uv[i] = ua + w[:, :1] * (ub - ua) + w[:, 1:2] * (ug - ua)
    add("skin_body", strip, uv)
    # hairs of brows and lashes: two corners a point, u the side, v the way from root to tip
    hairs = fuzz.ribbons()
    first = BODY + tie["grow"].shape[0]
    count = len(hairs["along"])
    at = len(corners)
    corners += [(first + i, s, float(hairs["along"][i])) for i in range(count) for s in (0.0, 1.0)]
    for k in ("brow", "lash"):
        pieces[k] = [hairs["pieces"][k] + at]
    point = np.array([c[0] for c in corners]); uv = np.array([[c[1], c[2]] for c in corners])
    kept_faces = np.flatnonzero(keep)
    # which face of the body each bare triangle comes from, so that clothes can hide it; the strip is never hidden
    face_of = np.concatenate([kept_faces[owner], np.full(len(strip), -1)])
    return dict(point=point, uv=uv, pieces={k: np.concatenate(v) for k, v in pieces.items()}, face_of=face_of)


@functools.lru_cache(None)
def grow_neutral():
    """The scan and its cut, laid on the neutral body."""
    f = headfit.fit()
    x = f["off"].copy()
    x[f["skin"]] = np.einsum("ic,icd->id", f["parts"], headfit.neutral()[f["tri"]])
    return grow(x)


@functools.lru_cache(None)
def point_weights():
    """(points, 4) bones and shares for body and scan."""
    w = np.concatenate([bodies.soft_weights()[:BODY], bodies.face_weights()])
    k = np.argsort(-w, 1, kind="stable")[:, :4]
    s = np.take_along_axis(w, k, 1)
    k = np.where(s > 0, k, 0)
    return k.astype("u1"), s / s.sum(1, keepdims=True)


def settle(points, tri, rounds=8):
    """Evens out the seam of the neck on a finished person."""
    tie = bodies.neck_tie()
    band = np.zeros(len(points))
    h = tie["grow"] @ tie["height"]
    ok = np.zeros(len(h), bool); ok[np.unique(tie["fv"])] = True
    band[BODY:][ok] = np.clip(1 - np.abs(h[ok] - .012) / .028, 0, 1)
    v = headfit.neutral()
    d = np.linalg.norm(v[:BODY, None] - v[tie["loop"]][None, ::2], axis=2).min(1)
    band[:BODY] = np.clip(1 - d / .03, 0, 1)
    from scipy import sparse
    n = len(points)
    a = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2]]); b = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0]])
    m = sparse.coo_matrix((np.ones(len(a)), (a, b)), (n, n)).tocsr(); m = ((m + m.T) > 0).astype(float)
    m = sparse.diags(1 / np.maximum(np.asarray(m.sum(1)).ravel(), 1)) @ m
    out = points.copy()
    for _ in range(rounds):
        out += band[:, None] * .6 * (m @ out - out)
    return out


def seam_triangles():
    """All outer skin as triangles over points, for smoothing and normals across the neck."""
    t = topology()
    q, _ = headfit.body_quads()
    body, _ = triangles(q[~bodies.neck_tie()["above"]])
    strip = t["point"][t["pieces"]["skin_body"][t["face_of"] < 0]]
    return np.concatenate([body, strip, t["point"][t["pieces"]["skin_face"]]])


def with_hairs(points, scale):
    """Adds the points of brows and lashes to finished points of body and scan; scale is metres a centimetre of the scan on this person."""
    h = fuzz.ribbons()
    x = np.einsum("ic,icd->id", h["share"], points[BODY:][h["idx"]]) + h["offset"] * scale
    return np.concatenate([points, x])
