"""Writes what all people share: the drawn pieces, weights, expressions, movements, and the shape of the 16 bodies."""
import json
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import bodies
import core
import fuzz
import headfit
import ict
import mh
import pack
import paths
import real

LIB = os.path.join(paths.PEOPLE, "library")
RACE = dict(african=1, asian=1, caucasian=1)


def points_of(ref, **kw):
    """Body and scan of a shape, on the joints of the reference body, in metres."""
    race = {k: kw.pop(k) for k in ("african", "asian", "caucasian") if k in kw} or RACE
    raw = bodies.raw_body(ref, **race, **kw)
    seated, m = bodies.seated(ref, raw); seated = bodies.dressed(seated)
    face = real.head(ref, bodies.face_on(ref, raw, seated, m)); p = core.settle(np.concatenate([seated[:core.BODY], face]), core.seam_triangles())
    if ref not in real._base:
        real.begin(ref, p)  # the resting shape is asked for first
    return real.measured(ref, p), raw


def moves_of(ref):
    """The live controls of a body: name -> keyword arguments, the other side from the resting value."""
    age = bodies.proportions()[ref][2]
    kind = mh.skeleton()["bodies"][ref]["age"]
    out = dict(thin=dict(weight=.12), heavy=dict(weight=.95), african=dict(african=1, asian=.0, caucasian=.0), asian=dict(african=0, asian=1, caucasian=0),
               caucasian=dict(african=0, asian=0, caucasian=1))
    if kind == "child":
        out["heavy"] = dict(weight=.8)
    else:
        out.update(soft=dict(muscle=.12), strong=dict(muscle=.95))
        if kind != "young":
            out["younger"] = dict(age=max(.34, age - .3))
        out["older"] = dict(age=min(1.0, age + .4))
    return out


def one_body(ref):
    b = mh.skeleton()["bodies"][ref]
    base, raw = points_of(ref)
    moves = moves_of(ref)
    deltas = np.stack([points_of(ref, **k)[0] - base for k in moves.values()])
    # clothes follow the body point by point: under them a change of build is a change of girth, not every muscle's edge
    J = b["joints_m"]; W = mh.weights()[:core.BODY]; arm = W[:, [i for i, n in enumerate(mh.bone_names()) if any(x in n for x in ("upperarm", "forearm", "hand", "thumb", "index", "middle", "ring", "pinky"))]].sum(1); y = base[:core.BODY, 1]; st = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
    k = (st(J["neck"][1] - .01, J["neck"][1] - .09, y) * (1 - st(.15, .6, arm)) * st(J["calf_l"][1], J["thigh_l"][1] - .10, y))[None, :, None]; A = bodies._skin_net()[:core.BODY, :core.BODY]; D = deltas[:, :core.BODY]
    for _ in range(60):
        D = D + .55 * k * (np.stack([A @ d for d in D]) - D)
    deltas[:, :core.BODY] = D
    # the neck's loop and the clothed trunk are needed by the clothes, so all points are kept; joints never move
    q, step = pack.squeeze(deltas, 4e-6 if np.abs(deltas).max() < .13 else None)
    names = mh.bone_names()
    f = headfit.fit()
    skin = f["skin"]
    s = base[core.BODY:][skin]
    n = core.grow_neutral()[skin]
    size = float(np.sqrt(((s - s.mean(0)) ** 2).sum() / ((n - n.mean(0)) ** 2).sum()))
    os.makedirs(os.path.join(LIB, "shapes"), exist_ok=True)
    pack.write(os.path.join(LIB, "shapes", "shape_%02d.people" % ref),
               dict(points=base.astype("f4"), moves=q, joints=np.array([b["joints_m"][n] for n in names], "f4")),
               kind="shape", reference_body=ref, sex=b["sex"], age=b["age"], moves_step=step, move_names=list(moves), head_scale=size)
    return ref, size, float(np.abs(deltas).max()), step


def shared():
    t = core.topology()
    names, ex = core.expressions()
    q, step = pack.squeeze(ex)
    live = [np.flatnonzero(np.abs(e).max(1) > 0) for e in q]  # only the points that move
    at = np.cumsum([0] + [len(x) for x in live])
    bones, share = core.point_weights()
    tie = bodies.neck_tie()
    order = ["skin_face", "skin_body", "mouth", "teeth", "eye", "cornea", "tear", "lash", "brow"]
    h = fuzz.ribbons()
    pieces, rows, start = [], [], 0
    for k in order:
        r = t["pieces"][k]
        pieces.append(dict(name=k, start=start, count=len(r) * 3)); rows.append(r); start += len(r) * 3
    scan_skin = np.zeros(len(tie["grow"].indptr) - 1, "u1"); scan_skin[np.unique(tie["fv"])] = 1
    neutral = np.concatenate([headfit.neutral()[:core.BODY], core.grow_neutral()])
    f = headfit.fit()
    scan_own = core.grow(ict.load()["p"].astype(float))  # the scan's own unit, for painting: always the same place on every face
    body_own = (headfit.neutral()[:core.BODY] - f["shift"]) / f["scale"]
    ring = np.arange(core.BODY + 26719, core.BODY + 26719 + len(tie["low"]))
    # near the cut both meshes must speak of the same places: the body's own places are the reference, the scan yields to them
    g = core.grow(tie["give"][:, None])
    laid = (core.grow_neutral() - f["shift"]) / f["scale"]
    own = np.concatenate([body_own, scan_own * (1 - g) + laid * g])
    give = np.concatenate([np.ones(core.BODY), g[:, 0]])
    seam = np.concatenate([np.zeros(core.BODY), core.grow(tie["height"][:, None])[:, 0]])
    ref = headfit.neutral()
    loop = ref[tie["loop"]]
    c, up = tie["center"], tie["up"]
    ang = np.arctan2(loop[:, 0], loop[:, 2]); o = np.argsort(ang)
    lift = np.interp(np.arctan2(ref[:core.BODY, 0] - c[0], ref[:core.BODY, 2] - c[2]), np.r_[ang[o] - 2 * np.pi, ang[o], ang[o] + 2 * np.pi], np.tile((loop[o] - c) @ up, 3))
    seam[:core.BODY] = (ref[:core.BODY] - c) @ up - lift
    size = pack.write(os.path.join(LIB, "core.people"), dict(
        point=t["point"].astype("u4"), uv=t["uv"].astype("f4"), index=np.concatenate(rows).astype("u4"), face_of=t["face_of"].astype("i4"),
        bones=bones, shares=np.round(share * 65535).astype("u2"), expression_at=at.astype("u4"), expression_point=np.concatenate(live).astype("u4"),
        expression_move=np.concatenate([q[i][x] for i, x in enumerate(live)]), own=own.astype("f4"), seam=seam.astype("f4"), give=give.astype("f4"),
        hair_point=(h["idx"] + core.BODY).astype("u4"), hair_share=h["share"].astype("f4"), hair_offset=h["offset"].astype("f4"), hair_width=h["width"].astype("f4"), hair_seed=h["seed"].astype("f4"),
        skin_triangles=core.seam_triangles().astype("u4"), scan_skin=scan_skin, body_quads=headfit.body_quads()[0].astype("u2")),
        kind="core", pieces=pieces, body_points=core.BODY, expressions=names, expression_step=step, scan_scale=float(f["scale"]), bone_names=mh.bone_names(), parents=mh.bone_parents(),
        eye_points=[[21451 + core.BODY, 23021 + core.BODY], [23021 + core.BODY, 24591 + core.BODY]])
    return size


def movements():
    """The 61 movements for man and woman, from the book of recordings in build_motion.py."""
    import build_motion
    build_motion.main()


if __name__ == "__main__":
    os.makedirs(LIB, exist_ok=True)
    if "core" in sys.argv:
        shared(); sys.exit()
    if "bodies" in sys.argv:
        bodies.proportions()
        with ProcessPoolExecutor(3) as pool:
            for r in pool.map(one_body, range(16)):
                print(r)
        sys.exit()
    if "movements" in sys.argv:
        movements(); sys.exit()
    print("core", shared())
    movements()
    bodies.proportions()
    with ProcessPoolExecutor(4) as pool:
        for r in pool.map(one_body, range(16)):
            print(r)
