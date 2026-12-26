"""The eyes: they turn, they look at one place, and they are open as far as eyes are. The scan's own movements lower the lids for a look but leave the ball as it is. Here the balls get their turn (as far as the lids
give way for it, 30 degrees sideways), and the core learns which points tell where an eye looks and how far it is open: Person.eyes (person.js), Body.eyes (compose.py) and _eyes (people_composer.gd) set them right.
It also closes the pupil, which is a hole in the scan's ball, and learns the edges of the lids, so that a blink closes every eye (Person.closeEyes in person.js); lashes get the width of lashes without mascara.
Runs after build_core.py, once: it marks what it has done."""
import os

import numpy as np

import fuzz
import pack
import paths

SIDE = 30.0  # degrees at the whole of a look to the side
MIXED = {"look_left": {"eyeLookOutLeft": .8, "eyeLookInRight": .8}, "look_right": {"eyeLookOutRight": .8, "eyeLookInLeft": .8}, "sadness": {"eyeLookDownLeft": .18, "eyeLookDownRight": .18}}


# the edges of the lids of the left eye from the nose outwards, points of the scan: the upper one and the lower one, from corner to corner
EDGE = ([3742, 3743, 3744, 3745, 3746, 3747, 3748, 3749, 3750, 3751, 4130, 3752, 4190, 4162, 3754, 3755, 3756, 3757, 3758, 4133, 3759, 3760, 3721],
        [3742, 3741, 3740, 3739, 3738, 3737, 3736, 3735, 3734, 3733, 3732, 3731, 3730, 3729, 3728, 3727, 3726, 3725, 3724, 3723, 3722, 3721])
BACK = .15  # centimetres a ball draws back in a whole blink, as living ones do
CORNER = [3774, 3775, 3776, 3777, 3778, 3779, 4432, 3780, 3781, 3782, 3783, 3784, 3785]  # the inner edge of the lids round the corner of the nose
LID = .85  # centimetres above the edge up to which the lid yields to what its edge has to do


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def put(a, i, points, moves):
    """Another set of points and moves for expression i."""
    f, t = int(a["expression_at"][i]), int(a["expression_at"][i + 1]); a["expression_point"] = np.concatenate([a["expression_point"][:f], points.astype("<u4"), a["expression_point"][t:]]); a["expression_move"] = np.concatenate([a["expression_move"][:f], np.round(moves).astype("i2"), a["expression_move"][t:]]); at = a["expression_at"].astype(int).copy(); at[i + 1:] += len(points) - (t - f); a["expression_at"] = at.astype("<u4")


def pupil(h, a):
    """The iris of the scan has a round hole that shows the inside of the ball, which is white from the side. A flat lid closes it, drawn with the points of its rim, and the ball's lining is left out."""
    index = a["index"].reshape(-1).copy(); point = a["point"].astype(int); own = a["own"].astype(float); p = next(p for p in h["pieces"] if p["name"] == "eye"); t = index[p["start"]:p["start"] + p["count"]].reshape(-1, 3); out = []
    for e, (s, z) in enumerate(h["eye_points"]):
        q = t[(point[t[:, 0]] >= s) & (point[t[:, 0]] < z)]; x = own[point[q]]; f = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]); away = (f * (x.mean(1) - own[h["eye_belt"][e]].mean(0))).sum(1) > 0
        sides = lambda k: {(int(r[i]), int(r[(i + 1) % 3])) for r in q[k] for i in range(3)}; ours, lining = sides(away), sides(~away); rim = {v: u for u, v in ours if (v, u) in lining}; one = next(iter(rim)); loop = [one]
        while rim[loop[-1]] != one:
            loop.append(rim[loop[-1]])
        assert len(loop) == len(rim), (len(loop), len(rim)); lid = []; ends = list(loop)
        while len(ends) > 2:  # ears cut in turn all round: no long thin faces
            keep = ends[::2]; lid += [(ends[i], ends[i + 1], ends[(i + 2) % len(ends)]) for i in range(0, len(ends) - 1, 2)]; ends = keep
        print("pupil", e, "rim", len(loop), "faces", len(q), "->", away.sum() + len(lid)); out += [q[away], np.array(lid, q.dtype)]
    out = np.concatenate(out).reshape(-1); gone = p["count"] - len(out); a["index"] = np.concatenate([index[:p["start"]], out, index[p["start"] + p["count"]:]]).reshape(-1, 3)
    for r in h["pieces"]:
        if r["start"] > p["start"]:
            r["start"] -= gone
    p["count"] = len(out); h["pupil"] = "closed"


def nose_corner(h, a):
    """A band of skin from the inner edge of the lids to the ball, in the corner of the nose: past the ball of a wide eye one looked into the head, and saw the hair behind it."""
    index = a["index"].reshape(-1); b = h["body_points"]; own = a["own"].astype(float); face, eye = (next(p for p in h["pieces"] if p["name"] == n) for n in ("skin_face", "eye")); of = lambda p: {int(a["point"][c]): int(c) for c in index[p["start"]:p["start"] + p["count"]]}; skin, ball = of(face), of(eye); out = []
    for e, side in enumerate((1, -1)):
        near = np.array([k for k in ball if h["eye_points"][e][0] <= k < h["eye_points"][e][1] and own[k, 2] > 8.0]); row = [int(np.linalg.norm(own[b:b + 11144] - own[i + b] * [side, 1, 1], axis=1).argmin()) + b for i in CORNER]; back = [int(near[np.linalg.norm(own[near] - [1.93 * side, own[i, 1], 8.6], axis=1).argmin()]) for i in row]
        for i in range(len(row) - 1):
            for t in ((row[i], row[i + 1], back[i]), (row[i + 1], back[i + 1], back[i])):
                if len(set(t)) == 3:
                    n = np.cross(own[t[1]] - own[t[0]], own[t[2]] - own[t[0]]); t = t if n @ [.5 * side, 0, 1] > 0 else t[::-1]; out.append([skin.get(k, ball.get(k)) for k in t])
    at = face["start"] + face["count"]; new = np.array(out, index.dtype).reshape(-1); a["index"] = np.concatenate([index[:at], new, index[at:]]).reshape(-1, 3); face["count"] += len(new); print("corner", len(out), "faces")
    for p in h["pieces"]:
        if p["start"] >= at:
            p["start"] += len(new)


def edges(h, a):
    """The two edges of each eye's lids, and the points of the upper lid: which place of its edge each belongs to, and how much it goes with it."""
    b = h["body_points"]; own = a["own"][b:].astype(float); skin = own[:11144]; wet = [np.unique(a["point"][a["index"].reshape(-1)[p["start"]:p["start"] + p["count"]]]).astype(int) - b for p in h["pieces"] if p["name"] == "tear"][0]; pts, at, share, count = [], [], [], []; h["lid_edge"] = []
    for e, side in enumerate((1, -1)):
        U, L = [[int(np.linalg.norm(skin - own[i] * [side, 1, 1], axis=1).argmin()) for i in l] for l in EDGE]
        near = np.flatnonzero((np.linalg.norm(own - own[np.array(h["eye_belt"][e]) - b].mean(0), axis=1) < 2.9) & (own[:, 0] * side > 1.3)); near = near[(near < h["eye_points"][0][0] - b) | (near >= h["eye_points"][1][1] - b)]  # the ball stays

        def way(l):
            p = own[l[:-1]]; d = own[l[1:]] - p; t = np.clip(((own[near][:, None] - p) * d).sum(-1) / (d * d).sum(-1), 0, 1); r = np.linalg.norm(own[near][:, None] - p - d * t[..., None], axis=2); k = r.argmin(1); i = np.arange(len(near)); return r[i, k], k + t[i, k]
        (up, place), (low, _) = way(U), way(L); w = np.where(np.isin(near, wet), low / np.maximum(up + low, 1e-6), step(LID, .04, up) * (up <= low + 1e-9)); w[np.isin(near, wet)] *= .85
        for upper, s, g in fuzz.lash_plates():  # a lash goes with its root
            if s == side:
                for r in g.T:
                    k = np.isin(near, r); w[k] = upper; place[k] = place[near == r[0]]
        k = w > .002; h["lid_edge"].append([[i + b for i in U], [i + b for i in L]]); pts.append(near[k] + b); at.append(place[k]); share.append(w[k]); count.append(int(k.sum()))
    h["lid_count"] = count; a["lid_point"], a["lid_at"], a["lid_share"] = np.concatenate(pts).astype("<u4"), np.concatenate(at).astype("<f4"), np.concatenate(share).astype("<f4"); print("lids", count); names = h["expressions"]
    # water and shade between the lids go with the edges they hang on: the scans moved them for their own blink
    for e, side in enumerate(("Left", "Right")):
        for name in ("eyeBlink" + side, "blink"):
            i = names.index(name); f, t = a["expression_at"][i], a["expression_at"][i + 1]; p = a["expression_point"][f:t].astype(int); v = a["expression_move"][f:t].astype(float); m = np.zeros((len(own), 3)); m[p] = v; U, L = (np.array(l) - b for l in h["lid_edge"][e]); o = np.argsort(np.abs(own[L, 0])); q = pts[e] - b; w = np.isin(q, wet); q, s, j = q[w], share[e][w][:, None], at[e][w]; n = np.minimum(j.astype(int), len(U) - 2); g = (j - n)[:, None]
            low = np.stack([np.interp(np.abs(own[q, 0]), np.abs(own[L[o], 0]), m[L[o], c]) for c in range(3)], 1); m[q] = (m[U[n]] * (1 - g) + m[U[n + 1]] * g) * s + low * (1 - s); assert np.isin(q, p).mean() > .9, "tears that do not blink"; ball = np.arange(*h["eye_points"][e]) - b; back = BACK / (h["expression_step"] / h["scan_scale"]); m[q, 2] -= back; m[ball, 2] = -back
            grown = np.union1d(p, ball); put(a, i, grown, m[grown])
    # how far the clear skin of the eye stands out before the ball, as a part of the ball's radius
    c = own[np.array(h["eye_belt"][0]) - b]; mid = c.mean(0); R = np.linalg.norm(c - mid, axis=1).mean(); clear = next(p for p in h["pieces"] if p["name"] == "cornea"); q = own[a["point"][a["index"].reshape(-1)[clear["start"]:clear["start"] + clear["count"]]].astype(int) - b]; q = q[q[:, 0] > 0]; h["cornea"] = float((np.linalg.norm(q - mid, axis=1).max() - R) / R); print("cornea", round(h["cornea"], 3), "of", R.round(3))


def turn(q, yaw, pitch):
    y, p = np.radians(yaw), np.radians(-pitch); A = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]); B = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return q @ (A @ B).T


def poles(f, h, a):
    """The points round the middle of the pupil and those right behind them on the back of the ball: the line through both is where the eye looks. (The rim of the iris does not tell it: its points lie at two depths, and its
    plane leans eight degrees on an eye that looks straight ahead.)"""
    p = next(p for p in h["pieces"] if p["name"] == "eye"); corner = np.unique(a["index"].reshape(-1)[p["start"]:p["start"] + p["count"]]); P, uv = a["point"][corner], a["uv"][corner]; own = a["own"]; out = []
    for s, z in h["eye_points"]:
        m = (P >= s) & (P < z); q = P[m]; r = np.hypot(*(uv[m] - .5).T); deep = own[q][:, 2]; mid = (deep.min() + deep.max()) / 2; front = np.unique(q[(deep > mid) & (r < .06)]); back = np.unique(q[(deep < mid) & (r < .11)])
        d = own[front].mean(0) - own[back].mean(0); d /= np.linalg.norm(d); print("pole", len(front), len(back), "on the neutral head: yaw %.2f pitch %.2f" % (np.degrees(np.arctan2(d[0], d[2])), np.degrees(np.arcsin(d[1])))); out.append([front.tolist(), back.tolist()])
    h.pop("arrays", None); h["eye_pole"] = out; pack.write(f, {k: np.array(v) for k, v in a.items()}, **h)


def main():
    f = os.path.join(paths.PEOPLE, "library", "core.people"); h, a = pack.read(f)
    if "eye_pole" not in h:
        poles(f, h, a); h, a = pack.read(f)
    if "eye_ring" in h:
        print("done before"); return
    a = {k: np.array(v) for k, v in a.items()}; b = h["body_points"]; own = a["own"].astype(float); index = a["index"].reshape(-1); step = h["expression_step"] / h["scan_scale"]  # moves are kept in metres of the scan, `own` in centimetres
    part = {p["name"]: a["point"][np.unique(index[p["start"]:p["start"] + p["count"]])] for p in h["pieces"]}; piece = next(p for p in h["pieces"] if p["name"] == "eye"); corner = np.unique(index[piece["start"]:piece["start"] + piece["count"]]); uv = dict(zip(a["point"][corner].tolist(), a["uv"][corner]))
    names = h["expressions"]; at = a["expression_at"].astype(int); moves = {n: (a["expression_point"][at[i]:at[i + 1]].astype(int), a["expression_move"][at[i]:at[i + 1]].astype(float)) for i, n in enumerate(names)}
    def moved(n, pts):
        out = np.zeros((len(own), 3)); out[moves[n][0] + b] = moves[n][1] * step; return out[pts]
    h["eye_ring"], h["eye_belt"], h["lid_up"], h["lid_low"] = [], [], [], []; extra = {}
    face = np.unique(part["skin_face"])
    for e, (s, z) in enumerate(h["eye_points"]):
        ball = np.array([k for k in uv if s <= k < z]); X = own[ball]; mid = (X[:, 2].min() + X[:, 2].max()) / 2; u = np.array([uv[k] for k in ball]) - .5; r = np.hypot(*u.T)
        white = r > .24; A = np.c_[2 * X[white], np.ones(white.sum())]; c = np.linalg.lstsq(A, (X[white] ** 2).sum(1), rcond=None)[0]; R = np.sqrt(c[3] + c[:3] @ c[:3]); c = c[:3]
        ring = ball[(X[:, 2] > mid) & (abs(r - .19) < .02)]; q = own[ring] - own[ring].mean(0); ring = ring[np.argsort(np.arctan2(q[:, 1], q[:, 0]))]; iris = own[ring].mean(0)
        belt = ball[abs(X[:, 2] - c[2]) < .18]; print("eye", e, "ball", R.round(2), "ring", len(ring), "belt", len(belt), "middle off by", (own[belt].mean(0) - c).round(3))
        p = own[face]; near = face[(np.linalg.norm(p - c, axis=1) < R + .30) & (abs(p[:, 0] - iris[0]) < .24) & (p[:, 2] > c[2] + .5 * R)]; y = own[near][:, 1] - iris[1]
        side = "Left" if iris[0] > 0 else "Right"; m = moved("eyeBlink" + side, near)[:, 1]; up, low = near[y > -.35], near[y < -.35]
        up = up[own[up][:, 1] < own[up][:, 1].min() + .05]; low = low[own[low][:, 1] > own[low][:, 1].max() - .05]; print("   upper edge", len(up), (own[up].mean(0) - iris).round(2), "lower", len(low), (own[low].mean(0) - iris).round(2), "a blink moves", moved("eyeBlink" + side, up)[:, 1].mean().round(2), moved("eyeBlink" + side, low)[:, 1].mean().round(2), "squint", moved("eyeSquint" + side, up)[:, 1].mean().round(2), moved("eyeSquint" + side, low)[:, 1].mean().round(2))
        h["eye_ring"].append(ring.tolist()); h["eye_belt"].append(belt.tolist()); h["lid_up"].append(up.tolist()); h["lid_low"].append(low.tolist())
        # the lid keeps the same part of the iris covered while the eye goes up and down
        reach = np.linalg.norm(iris - c); all_ = np.arange(s, z); q = own[all_] - c; gone = {}
        for n in ("Up", "Down"):
            d = moved("eyeLook" + n + side, up)[:, 1].mean(); gone[n] = np.degrees(np.arcsin(np.clip(d / reach, -.55, .55)))
        out = 1 if side == "Left" else -1; how = {"eyeLookUp": (0, gone["Up"]), "eyeLookDown": (0, gone["Down"]), "eyeLookOut": (SIDE * out, 0), "eyeLookIn": (-SIDE * out, 0)}; print("   turns", {k: (round(v[0]), round(float(v[1]), 1)) for k, v in how.items()})
        for n, (yaw, pitch) in how.items():
            extra[n + side] = (all_ - b, (turn(q, yaw, pitch) - q) / step)
    for n, parts in MIXED.items():
        pts = {}
        for k, v in parts.items():
            pts[k] = (extra[k][0], extra[k][1] * v)
        extra[n] = (np.concatenate([v[0] for v in pts.values()]), np.concatenate([v[1] for v in pts.values()]))
    P, V, A = [], [], [0]
    for n in names:
        p, v = moves[n]
        if n in extra:
            clear = ~np.isin(p, extra[n][0]); assert clear.all(), n; p, v = np.concatenate([p, extra[n][0]]), np.concatenate([v, extra[n][1]]); o = np.argsort(p, kind="stable"); p, v = p[o], v[o]
        P.append(p); V.append(v); A.append(A[-1] + len(p))
    V = np.concatenate(V); top = np.abs(V).max(); k = max(1.0, top / 32700); a["expression_move"] = np.round(V / k).astype("i2"); h["expression_step"] *= k; print("step grows by", round(k, 2), "points", a["expression_point"].shape, "->", A[-1])
    a["expression_point"] = np.concatenate(P).astype("<u4"); a["expression_at"] = np.array(A, "<u4"); pupil(h, a); nose_corner(h, a); edges(h, a); lash = next(p for p in h["pieces"] if p["name"] == "lash"); thin = np.unique(a["point"][a["index"].reshape(-1)[lash["start"]:lash["start"] + lash["count"]]]).astype(int) - len(own); a["hair_width"][thin] *= .78; h.pop("arrays", None); pack.write(f, a, **h)


if __name__ == "__main__":
    main()
