"""The eyes: they turn, they look at one place, and they are open as far as eyes are. The scan's own movements lower the lids for a look but leave the ball as it is. Here the balls get their turn (as far as the lids
give way for it, 30 degrees sideways), and the core learns which points tell where an eye looks and how far it is open: Person.eyes (person.js), Body.eyes (compose.py) and _eyes (people_composer.gd) set them right.
Runs after build_core.py, once: it marks what it has done."""
import os

import numpy as np

import pack
import paths

SIDE = 30.0  # degrees at the whole of a look to the side
MIXED = {"look_left": {"eyeLookOutLeft": .8, "eyeLookInRight": .8}, "look_right": {"eyeLookOutRight": .8, "eyeLookInLeft": .8}, "sadness": {"eyeLookDownLeft": .18, "eyeLookDownRight": .18}}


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
    a["expression_point"] = np.concatenate(P).astype("<u4"); a["expression_at"] = np.array(A, "<u4"); h.pop("arrays", None); pack.write(f, a, **h)


if __name__ == "__main__":
    main()
