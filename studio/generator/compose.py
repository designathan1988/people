"""One person's meshes from the library, worked out exactly as studio/src/person.js and outfit.js do and as the game's people_composer.gd does."""
import copy
import functools
import json
import os

import numpy as np

import pack
import paths

LIB = os.path.join(paths.PEOPLE, "library")
SLOTS = ["bottom", "top", "full", "shoes", "accessory"]
read = functools.lru_cache(None)(lambda name: pack.read(os.path.join(paths.PEOPLE, name + ".people")))
variety = functools.lru_cache(None)(lambda: json.load(open(os.path.join(LIB, "variety.json"))))
cast = functools.lru_cache(None)(lambda: json.load(open(os.path.join(LIB, "cast.json")))["cast"])
BLANK = dict(id="person", seed=1, body=0, stature=1, shape=dict(weight=0, muscle=0, age=0, origin=dict(african=0, asian=0, caucasian=0)), face=dict(base="face_00", traits={}),
             skin=dict(melanin=.55, blood=.85, freckles=0, age=.1, pores=.8, oil=.35), makeup=dict(lips=0, lip_color="#8a2f35", gloss=0, blush=0, eyes=0, eye_color="#4a332c", mascara=0),
             eyes=dict(dark="#1c0e07", light="#5a3a22", pupil=.36, veins=.5), brows=dict(density=.8), beard=dict(style="none", length=1, shadow=0),
             hair=dict(style="none", color="#1a110c", tip_color="", grey=0, length=1, volume=1, wave=0, curl=0, fringe=0, part="", shine=1, streaks=0, streak_color="#a5763f"),
             outfit=dict(top=None, bottom=None, full=None, shoes=None, accessory=None))


def merged(a, b):
    a = copy.deepcopy(a)
    for k, v in b.items():
        a[k] = merged(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else copy.deepcopy(v)
    return a


def linear(h):
    v = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def gather(p, t, n, same=None):
    """Smooth normals; `same` sends a point to the one whose place it shares."""
    q = p[t]; f = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); i = (same[t] if same is not None else t).reshape(-1)
    out = np.stack([np.bincount(i, np.repeat(f[:, e], 3), n) for e in range(3)], 1)
    return unit(out[same] if same is not None else out)


class Body:
    def __init__(self, a):
        self.a = a = merged(BLANK, a)
        self.ch, self.c = read("library/core"); self.sh, s = read("library/shapes/shape_%02d" % a["body"]); fh, F = read("faces/faces")
        c = self.c; self.count = len(c["bones"]); self.b = b = self.ch["body_points"]; self.joints = s["joints"].astype(float)
        w = {}; two = lambda v, lo, hi: w.update({lo: -v} if v < 0 else {hi: v} if v > 0 else {})
        two(a["shape"]["weight"], "thin", "heavy"); two(a["shape"]["muscle"], "soft", "strong"); two(a["shape"]["age"], "younger", "older")
        o = a["shape"]["origin"]; total = max(1, sum(o.values())); w.update({k: v / total for k, v in o.items()})
        p = s["points"].astype(float).copy()
        for k, v in w.items():
            if v:
                p += s["moves"][self.sh["move_names"].index(k)] * (v * self.sh["moves_step"])
        self.scale = k = self.ch["scan_scale"] * self.sh["head_scale"]; give = 1 - c["give"][b:, None]
        p[b:] += F["faces"][fh["face_names"].index(a["face"]["base"])] * (fh["face_step"] * k) * give
        for n, v in a["face"]["traits"].items():
            if v:
                p[b:] += F["traits"][fh["trait_names"].index(n)] * (fh["trait_step"] * k * v) * give
        self.p = self.uneven(p, a["seed"]); f = np.sin(a["seed"] * 12.9898 + np.arange(8) * 78.233) * 43758.5453; self.habit = (f - np.floor(f)) * 2 - 1
        self.old, self.asian = max(0.0, a["shape"]["age"]), w["asian"]; self.base = self.straighten(self.p); self.lids = self.shuts = None; self.p = self.express({}); self.lids = self.open_eyes(); self.p = self.express({}); self.shuts = self.close_eyes(); self.n = self.normals(self.p)

    def worn(self, hang):
        kept = self.__dict__.setdefault("kept", {}); kept.setdefault(hang, None)
        if kept[hang] is None:
            kept[hang] = worn(self, hang)
        return kept[hang]

    def uneven(self, p, seed):
        o = self.c["own"][self.b:].astype(float); x, y = o[:, 0], o[:, 1]; k = (1 - self.c["give"][self.b:]) * .0013 * np.minimum(1, np.abs(x) / 3)
        s = np.sin(y * .31 + seed * 1.7) * np.sign(x) * k; e = np.exp(-(((np.abs(x) - 3.1) / 2.6) ** 2 + ((y - 3.6) / 2.4) ** 2))
        p[self.b:, 1] += s * (1 - e); p[self.b:, 0] += np.cos(y * .27 + seed * 2.3) * k * .8 * (1 - e)
        return p

    def iris(self, p, e):
        q = p[self.ch["eye_ring"][e]]; c = q.mean(0); n = np.cross(q - c, np.roll(q, -1, 0) - c).sum(0)
        return c, n / np.linalg.norm(n), np.linalg.norm(q - c, axis=1).mean()

    def axis(self, p, e):
        f, b = self.ch["eye_pole"][e]; d = p[f].mean(0) - p[b].mean(0); return d / np.linalg.norm(d)

    def straighten(self, p):
        """Both eyes look straight ahead (Person.straighten in person.js)."""
        for e, (s, z) in enumerate(self.ch["eye_points"]):
            n, o = self.axis(p, e), self.axis(self.c["own"].astype(float), e); x, y, c = np.cross(n, o); w = n @ o; X = np.array([[0, -c, y], [c, 0, -x], [-y, x, 0]]); T = np.eye(3) + X + X @ X / (1 + w); m = p[self.ch["eye_belt"][e]].mean(0); p[s:z] = (p[s:z] - m) @ T.T + m
        return p

    def open_eyes(self):
        """How far the lids are closed and tightened at rest, so that the eyes are as far open as people's (Person.openEyes in person.js)."""
        c = self.c; k = self.sh["head_scale"]; step = self.ch["expression_step"] * k; child, woman = self.sh["age"] == "child", self.sh["sex"] == "f"; out = []

        def rise(name, l):
            i = self.ch["expressions"].index(name); f, t = c["expression_at"][i], c["expression_at"][i + 1]; return c["expression_move"][f:t, 1][np.isin(c["expression_point"][f:t].astype(int) + self.b, l)].sum() * step / len(l)
        for e, S in enumerate(("Left", "Right")):
            m, _, r = self.iris(self.p, e); self.iris_wide = float(np.clip(.0061 / r, 1, 1.25)); r = max(r, .0058); U, L = self.ch["lid_up"][e], self.ch["lid_low"][e]
            over = (.9 if child else 1.4 if woman else 1.5) + .8 * self.old + .6 * self.asian + .15 * self.habit[0] * (-1 if e else 1); under = (0 if child else .3 if woman else .5) + .3 * self.old + .3 * self.asian
            up = (m[1] + r - over * .001 * k - self.p[U, 1].mean()) * .9; low = (m[1] - r + under * .001 * k - self.p[L, 1].mean()) * .9
            b, s = np.linalg.solve([[rise("eyeBlink" + S, U), rise("eyeSquint" + S, U)], [rise("eyeBlink" + S, L), rise("eyeSquint" + S, L)]], [up, low]); out.append((float(np.clip(b, -.55, .25)), float(np.clip(s, -.45, .25))))
        return out

    def close_eyes(self):
        """What a whole blink does to this person's points: the scan's own move as far as this eye needs it, and each place of the upper edge brought to the lower one (Person.closeEyes in person.js)."""
        c, h, p = self.c, self.ch, self.p; out = []; from_ = 0; step = h["expression_step"] * self.sh["head_scale"]
        for e, S in enumerate(("Left", "Right")):
            i = h["expressions"].index("eyeBlink" + S); f, t = c["expression_at"][i], c["expression_at"][i + 1]; m = np.zeros((self.count, 3)); m[c["expression_point"][f:t] + self.b] = c["expression_move"][f:t] * step; U, L = (np.array(l) for l in h["lid_edge"][e]); s = -1 if e else 1
            n = np.arange(len(U)); over = .0003 + .0007 * np.minimum(1, np.minimum(n, n[::-1]) / 4); o = np.argsort(p[L, 0] * s, kind="stable"); low = lambda v: np.interp(p[U, 0] * s, p[L[o], 0] * s, v[o]); need = low(p[L, 1]) - p[U, 1] - over; does = m[U, 1] - low(m[L, 1]); far = float(np.clip((need @ does) / (does @ does), .7, 1.8)); R = np.stack([need - far * does, low(p[L, 2] + far * m[L, 2]) + .0004 - p[U, 2] - far * m[U, 2]], 1); R[[0, -1]] = 0
            for _ in range(2):
                q = R.copy(); q[1:-1] = (R[:-2] + 2 * R[1:-1] + R[2:]) / 4; q[:, 0] = np.minimum(q[:, 0], R[:, 0]); R = q
            n = h["lid_count"][e]; k = slice(from_, from_ + n); from_ += n; at = c["lid_at"][k]; i = np.minimum(at.astype(int), len(U) - 2); g = (at - i)[:, None]; m *= far; m[c["lid_point"][k].astype(int), 1:] += (R[i] * (1 - g) + R[i + 1] * g) * c["lid_share"][k][:, None]
            # the lid lies over the ball and over the clear skin that stands out before it
            belt = h["eye_belt"][e]; mid = p[belt].mean(0); R = np.linalg.norm(p[belt] - mid, axis=1).mean(); mid = mid + m[belt].mean(0); q = c["lid_point"][k].astype(int); q = q[c["scan_skin"][q - self.b] > 0]; v = p[q] + m[q] - mid; r = np.linalg.norm(v, axis=1); t = np.clip((v[:, 2] / r - .84) / .16, 0, 1); lack = R * (1 + h["cornea"] * t * t * (3 - 2 * t)) + .0007 - r; m[q] += v * ((lack + np.sqrt(lack * lack + 2.5e-7)) / 2 / r * (v[:, 2] > 0) * (lack > -.003))[:, None]; out.append(m)
        return out

    def express(self, w):
        """The points with an expression; the upper lids rest a little closed and a blink closes what is left (Person.relaxed in person.js)."""
        c = self.c; wide = max([w.get(k, 0) for k in ("surprise", "eyeWideLeft", "eyeWideRight")] + [0]); w = dict(w); blink = w.pop("blink", 0); shut = []
        for s in ("Left", "Right"):
            rest, tight = self.lids[s == "Right"] if self.lids else (0, 0); r = rest; r = r * (1 - min(1, wide)) if r > 0 else r; q = min(1, max(0, blink + w.get("eyeBlink" + s, 0))); w["eyeBlink" + s] = r + (rest - r) * q; shut.append(q); w["eyeSquint" + s] = w.get("eyeSquint" + s, 0) + tight
            w["eyeWide" + s] = w.get("eyeWide" + s, 0) * (1 - q); w["eyeLookUp" + s] = w.get("eyeLookUp" + s, 0) + .25 * (1 - min(1, w.get("eyeLookDown" + s, 0) * 2))  # the head nods a little, the eyes look ahead
        # nobody is even: lids, brows and mouth differ from one side to the other, always the same for the same person
        h = self.habit; up = lambda x: max(0.0, float(x)); own = {"browOuterUpLeft": up(h[2]) * .07, "browOuterUpRight": up(-h[2]) * .07, "browDownLeft": .05 + up(-h[2]) * .04, "browDownRight": .05 + up(h[2]) * .04, "cheekSquintLeft": .12, "cheekSquintRight": .12, "mouthDimpleLeft": .06, "mouthDimpleRight": .06,
            "mouthSmileLeft": .11 + up(h[3]) * .05, "mouthSmileRight": .11 + up(-h[3]) * .05, "mouthPressLeft": up(h[4]) * .12, "mouthPressRight": up(-h[4]) * .12, "mouthLeft" if h[5] > 0 else "mouthRight": abs(h[5]) * .06}
        for k, v in own.items():
            w[k] = w.get(k, 0) + v
        p = self.base.copy(); step = self.ch["expression_step"] * self.sh["head_scale"]
        for n, v in w.items():
            i = self.ch["expressions"].index(n); f, t = c["expression_at"][i], c["expression_at"][i + 1]
            p[c["expression_point"][f:t] + self.b] += c["expression_move"][f:t] * (v * step)
        for q, m in zip(shut, self.shuts or ()):
            if q:
                p += m * q
        return np.concatenate([p, self.hairs(p)])

    def hairs(self, p):
        c = self.c
        return (p[c["hair_point"]] * c["hair_share"][..., None]).sum(1) + c["hair_offset"] * self.scale

    def normals(self, p):
        c = self.c; n = gather(p, c["skin_triangles"].astype(int), len(p)); point = c["point"].astype(int); index = c["index"].reshape(-1)
        t = np.concatenate([point[index[q["start"]:q["start"] + q["count"]]] for q in self.ch["pieces"] if q["name"] not in ("skin_face", "skin_body", "brow", "lash")]).reshape(-1, 3)
        inner = np.unique(t); inner = inner[(inner < self.b) | (c["scan_skin"][np.clip(inner - self.b, 0, None)] == 0)]
        n[inner] = gather(p, t, len(p))[inner]; n[self.count:] = n[c["hair_point"][:, 0]]
        return n


ARMS = (9, 10, *range(12, 26), *range(28, 40), *range(45, 53))  # arms, hands, fingers


def heights(y, J, S):
    """From the neutral body's own measure to this person's: mid thigh, hip, the top of the spine, shoulder, neck."""
    a, h = (-90.0, -65.5, -43.6, -22.0, -11.0), (J[43, 1] - .18 * S, J[43, 1], J[42, 1], J[51, 1], J[26, 1]); i = np.clip(np.searchsorted(a, y) - 1, 0, 3); a, h = np.array(a), np.array(h); return h[i] + (y - a[i]) * (h[i + 1] - h[i]) / (a[i + 1] - a[i])


def outline(b, hang):
    """(radius by height and direction, lowest height, its step, the axis' depth) of the form worn() describes."""
    return worn(b, hang, True)


def worn(b, hang, only=False):
    """The trunk as cloth feels it, one smooth form: a tape round it at every height, which spans from breast to breast and over the hollow of the back; below what stands out cloth comes in no steeper than
    `hang` (metres in for a metre down). Tops and dresses are tied to this and not to the skin, so each person's own bust, waist and hips show in what she wears. A point's height and direction in it are those of the neutral body, set to this person's joints: under a breast skin lies on skin, and cloth tied to that
    would crease. The same as worn in outfit.js and in people_composer.gd."""
    n = b.b; J = b.joints; S = J[43, 1] / .84; P = b.p.copy(); Q = b.p[:n]; W = b.c["shares"][:n] / 65535; arm = np.where(np.isin(b.c["bones"][:n], ARMS), W, 0).sum(1); N, A = 56, 72; y0, y1 = J[43, 1] - .18 * S, J[51, 1] + .02 * S; dy = (y1 - y0) / (N - 1); z0 = J[27, 2] + .010
    x, y, z = Q[:, 0], Q[:, 1], Q[:, 2] - z0; t = np.arctan2(x, z); own = np.floor((t / np.pi + 1) * A / 2).astype(int) % A; phi = ((np.arange(A) + .5) / A * 2 - 1) * np.pi; sup = np.full((N, A), -9.0); ok = (arm < .30) & (y > y0 - .02) & (y < y1 + .02); i = np.flatnonzero(ok)
    for k in range(-12, 13):
        a = (own[i] + k) % A; v = x[i] * np.sin(phi[a]) + z[i] * np.cos(phi[a])
        for d in (-1, 0, 1):
            r = np.round((y[i] - y0) / dy).astype(int) + d; m = (r >= 0) & (r < N) & (np.abs(y[i] - y0 - r * dy) < .014 * S); np.maximum.at(sup, (r[m], a[m]), v[m])
    R = np.full((N, A), 9.0)
    for k in range(-12, 13):
        s = np.roll(sup, -k, 1); R = np.where(s > 0, np.minimum(R, s / np.cos(k * 2 * np.pi / A)), R)
    for r in range(1, N):
        R[r] = np.where(R[r] > 1, R[r - 1], R[r])
    R = (R + R[:, ::-1]) / 2; top = int((J[51, 1] - .055 * S - y0) / dy)
    for r in range(top - 1, -1, -1):
        R[r] = np.maximum(R[r], R[r + 1] - (hang if y0 + r * dy > J[43, 1] + .02 * S else min(hang, .05)) * dy)  # from the widest place of the seat it falls straight
    for r in range(1, top):
        R[r] = np.maximum(R[r], R[r - 1] - dy)
    for _ in range(3):
        R[1:-1] = (R[:-2] + 2 * R[1:-1] + R[2:]) / 4
    for _ in range(2):
        R = (np.roll(R, 1, 1) + 2 * R + np.roll(R, -1, 1)) / 4
    if only:
        return R, y0, dy, z0
    o = b.c["own"][:n].astype(float); t = np.arctan2(o[:, 0], o[:, 2] + 2.8); y = heights(o[:, 1], J, S)
    on = ((1 - step(.15, .50, arm)) * step(J[51, 1] + .015 * S, J[51, 1] - .070 * S, y) * step(y0 + .02 * S, y0 + .09 * S, y))[:, None]; f = (t / np.pi + 1) * A / 2 - .5; a = np.floor(f).astype(int); k = f - a; a %= A; h = np.clip((y - y0) / dy, 0, N - 1.001); g = h.astype(int); u = h - g; c = (a + 1) % A
    m = (R[g, a] * (1 - k) + R[g, c] * k) * (1 - u) + (R[g + 1, a] * (1 - k) + R[g + 1, c] * k) * u; P[:n] += (np.stack([m * np.sin(t), y, z0 + m * np.cos(t)], 1) - Q) * on; return P


def garment_points(d, h, fit, p):
    """p: the body's points, or the body itself: what a garment with `hang` in its head is tied to is worked out from that."""
    if isinstance(p, Body):
        p = p.worn(h["hang"]) if "hang" in h else p.p
    F = d.get("fit_" + fit); F = d["fit_" + {"g": "f", "b": "m", "f": "m", "m": "f"}[fit]] if F is None else F
    return F * h["step"] + (p[d["tie"]] * (d["tie_share"] / 65535)[..., None]).sum(1)


def garment_offsets(d, h, fit):
    F = d.get("fit_" + fit); return (d["fit_" + {"g": "f", "b": "m", "f": "m", "m": "f"}[fit]] if F is None else F) * h["step"]


def twins(d, fit_any, fine=False):
    """The first point at each point's place. fine: many points are tied to one face of the skin, and only their shares tell them apart."""
    _, i, r = np.unique(np.concatenate([fit_any, d["tie"][:, :1].astype(int), d["tie_share"].astype(int) * fine], 1), axis=0, return_index=True, return_inverse=True)
    return i[r.reshape(-1)]


def drum(P, joints, tri, most=False):
    """The top as a drum round the hips, measured along the edges of its faces too (see outfit.js)."""
    e = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1), axis=0); P = np.concatenate([P] + [P[e[:, 0]] + (P[e[:, 1]] - P[e[:, 0]]) * t for t in (.25, .5, .75)])
    H, A = 48, 96; y0, y1 = joints[27, 1] - .75, joints[27, 1] + .16; x0, z0 = joints[27, 0], joints[27, 2] + .01
    d = P[:, [0, 2]] - [x0, z0]; r = np.linalg.norm(d, axis=1); ok = (P[:, 1] <= y1) & (P[:, 1] >= y0) & (r <= .45)
    a = np.floor((np.arctan2(d[ok, 0], d[ok, 1]) / np.pi + 1) * A / 2).astype(int) % A; y = P[ok, 1]; h = np.minimum(H - 1, np.floor((y - y0) / (y1 - y0) * H).astype(int))
    R = np.full((H, A), -9.0 if most else 9.0); (np.maximum if most else np.minimum).at(R, (h, a), r[ok]); R[(R > 1) | (R < 0)] = 0; hem = np.full(A, 9.0)
    for k in range(-3, 4):  # wider than the gaps between the points of a hem
        np.minimum.at(hem, (a + k) % A, y)
    for _ in range(40):
        Q = R.copy(); has = Q > 0; up = lambda m, s: np.pad(m, ((1, 1), (0, 0)))[1 + s:1 + s + H]
        s = up(Q, -1) + up(Q, 1) + np.roll(Q, -1, 1) + np.roll(Q, 1, 1); k = up(has * 1, -1) + up(has * 1, 1) + np.roll(has, -1, 1) * 1 + np.roll(has, 1, 1) * 1
        m = ~has & (k > 0); R[m] = s[m] / k[m]
        if not (~has & (k == 0)).any():
            break
    return R, hem, H, A, y0, y1, x0, z0


def beneath(P, c, room, off, skirt):
    """Pushes a bottom under the top that covers it; returns the points and which of them nobody can see."""
    R, hem, H, A, y0, y1, x0, z0 = c; P = P.copy(); y = P[:, 1]; dx, dz = P[:, 0] - x0, P[:, 2] - z0; r = np.hypot(dx, dz)
    f = (np.arctan2(dx, dz) / np.pi + 1) * A / 2 - .5; a = (np.floor(f).astype(int) + A) % A; b = (a + 1) % A; k = f - np.floor(f); low = hem[a] * (1 - k) + hem[b] * k
    gone = y > low + (.045 if skirt else .035); way = .42 if skirt else .30 if room > .012 else .16; e = np.clip((y - low + way + .005) / way, 0, 1)
    h = np.clip((np.maximum(y, low) - y0) / (y1 - y0) * H - .5, 0, H - 1.001); h0 = np.floor(h).astype(int); t = h - h0
    m = (R[h0, a] * (1 - k) + R[h0, b] * k) * (1 - t) + (R[h0 + 1, a] * (1 - k) + R[h0 + 1, b] * k) * t - room
    on = (e > 0) & (y <= y1) & (r > m); q = np.where(on, 1 + (m / np.maximum(r, 1e-9) - 1) * e * e * (3 - 2 * e), 1)
    q = np.maximum(q, 1 - np.maximum(0, np.hypot(off[:, 0], off[:, 2]) - .003) / np.maximum(r, 1e-9))  # it gives up its room, never the body's
    P[:, 0] = x0 + dx * q; P[:, 2] = z0 + dz * q
    return P, gone, low


def let_out(g, c, cover, joints):
    """A top is let out over the skirt beneath it (c: its drum, measured outside), from a hand above its hem down."""
    R, _, H, A, y0, y1, x0, z0 = c; hem = cover[1]; P = g["P"] = g["P"].copy(); arm = np.where(np.isin(g["bones"], [51, 52, 18, 19, 9, 10]), g["shares"], 0).sum(1); y = P[:, 1]; dx, dz = P[:, 0] - x0, P[:, 2] - z0; r = np.hypot(dx, dz); f = (np.arctan2(dx, dz) / np.pi + 1) * A / 2 - .5; a = (np.floor(f).astype(int) + A) % A; k = f - np.floor(f); e = np.clip((hem[a] * (1 - k) + hem[(a + 1) % A] * k + .15 - y) / .11, 0, 1)
    h = np.floor(np.clip((y - y0) / (y1 - y0) * H - .5, 0, H - 1.001)).astype(int); m = np.max([np.maximum(R[h, (a + o) % A], R[h + 1, (a + o) % A]) for o in (-1, 0, 1, 2)], 0) + .006; on = (arm <= .3) & (y <= y1) & (e > 0) & (r < m); q = np.where(on, 1 + (m / np.maximum(r, 1e-9) - 1) * e * e * (3 - 2 * e), 1); P[:, 0] = x0 + dx * q; P[:, 2] = z0 + dz * q; g["far"] = P; g["N"] = gather(P, g["index"], len(P), g["same"])


def tucked(P, c, low):
    """For the coarse levels: what lies under the hem is folded down to it, well inside, so big flat faces cannot cut through the top."""
    R, hem, H, A, y0, y1, x0, z0 = c; P = P.copy(); dx, dz = P[:, 0] - x0, P[:, 2] - z0; r = np.hypot(dx, dz); f = (np.arctan2(dx, dz) / np.pi + 1) * A / 2 - .5; a = (np.floor(f).astype(int) + A) % A; k = f - np.floor(f)
    h = np.clip((low - y0) / (y1 - y0) * H, 0, H - 1).astype(int); m = R[h, a] * (1 - k) + R[h, (a + 1) % A] * k - .030; e = np.clip((P[:, 1] - low + .05) / .05, 0, 1); q = np.where(r > m, 1 + (m / np.maximum(r, 1e-9) - 1) * e, 1)
    P[:, 0] = x0 + dx * q; P[:, 2] = z0 + dz * q; P[:, 1] = np.minimum(P[:, 1], low + .04); return P


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def with_hem(P, low, bones, shares, joints):
    """Under a hem trousers go with both thighs exactly as the top does (sewing.hips), so a rising leg cannot push through; below it they are their own again."""
    y0, S = joints[43, 1], joints[43, 1] / .84; k = step(low - .13, low - .02, P[:, 1]) * step(y0 + .075 * S, y0 - .060 * S, P[:, 1]); s = step(-.135 * S, .135 * S, P[:, 0]); n = np.arange(len(P)); W = np.zeros((len(P), 53))
    for e in range(4):
        W[n, bones[:, e]] += shares[:, e] * (1 - k)
    keep = (.42 + .38 * step(joints[43, 2] + .035 * S, joints[43, 2] - .045 * S, P[:, 2])) * step(y0 - .19 * S, y0 - .13 * S, low); W[:, 27] += k * keep; k = k * (1 - keep)
    W[:, 43] += k * s; W[:, 44] += k * (1 - s); b = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, b, 1); w /= w.sum(1, keepdims=True); b[w == 0] = 0
    return b.astype("u1"), w


def rest(shoe, leg, joints):
    """The front of a hem rests on the shoe: over the instep it is lifted to the leather it would sink into, and what that is too much of breaks softly above it (see outfit.js)."""
    A = 48; any_ = False
    for knee, foot, sign in ((3, 7, 1), (4, 8, -1)):
        F, K = joints[foot], joints[knee]; y1 = F[1] + .22; axis = lambda y, e: F[e] + (K[e] - F[e]) * np.maximum(0, (y - F[1]) / (K[1] - F[1]))
        def polar(q):
            dx, dz = q[:, 0] - axis(q[:, 1], 0), q[:, 2] - axis(q[:, 1], 2); return np.hypot(dx, dz), (np.arctan2(dx, dz) / np.pi + 1) * A / 2
        def lines(g):
            P, t = g["P"], g["levels"][0]; a, b = np.concatenate([t[:, 0], t[:, 1], t[:, 2]]), np.concatenate([t[:, 1], t[:, 2], t[:, 0]]); m = P[a, 0] * sign > 0; a, b = a[m], b[m]; q = np.concatenate([P[a] + (P[b] - P[a]) * k for k in (0, .25, .5, .75)]); q = q[q[:, 1] <= y1]; r, f = polar(q); return q[:, 1], r, np.floor(f).astype(int) % A
        low = np.full(A, 9.0); wide = np.zeros(A); up = np.zeros(A); y, r, a = lines(leg); ok = r < .2; y, r, a = y[ok], r[ok], a[ok]
        for k in (-1, 0, 1):
            np.minimum.at(low, (a + k) % A, y)
        ok = y < low[a] + .012; np.maximum.at(wide, a[ok], r[ok])
        if wide.sum() < .062 * joints[27, 1] * (wide > 0).sum():
            continue  # a tight hem holds where it is, over the sock
        y, r, a = lines(shoe); ok = (wide[a] > 0) & (r > wide[a] + .001); np.maximum.at(up, a[ok], y[ok] + .003 - low[a[ok]])
        lift = np.minimum(.05, up) * step(.0, .60, np.cos(((np.arange(A) + .5) / A * 2 - 1) * np.pi)); lift = np.max([lift, np.roll(lift, 1), np.roll(lift, -1)], 0)
        for _ in range(14):
            lift = (np.roll(lift, 1) + 2 * lift + np.roll(lift, -1)) / 4
        if lift.max() < .001:
            continue
        any_ = True; P = leg["P"].copy(); r, f = polar(P); f = f - .5; a = (np.floor(f).astype(int) + A) % A; b = (a + 1) % A; k = f - np.floor(f); y = P[:, 1].copy(); v = lift[a] * (1 - k) + lift[b] * k; s = np.maximum(0, (y - low[a] * (1 - k) - low[b] * k) / .15); on = (P[:, 0] * sign > 0) & (y <= y1) & (r <= .2) & (low[a] < 8) & (low[b] < 8) & (s < 1) & (v > 0)
        q = 1 + v * .5 * s * (1 - s) / np.maximum(r, .02); Y = y + v * (1 - step(0, 1, s)); X = np.stack([axis(Y, 0) + (P[:, 0] - axis(y, 0)) * q, Y, axis(Y, 2) + (P[:, 2] - axis(y, 2)) * q], 1); X = np.where(on[:, None], X, P); leg["far"] = leg["far"] + X - leg["P"]; leg["P"] = X
    if any_:
        leg["N"] = gather(leg["P"], leg["index"], len(leg["P"]), leg["same"])


def cuffs(out, joints):
    """Where trousers and shoes meet: a wide hem hangs over the shaft, a tight one goes into it (see outfit.js)."""
    find = lambda slot: next((g for g in out if g["slot"] == slot), None); shoe, leg = find("shoes"), find("bottom")
    if shoe is None or leg is None:
        return
    rest(shoe, leg, joints); H, A = 24, 48
    for knee, foot, sign in ((3, 7, 1), (4, 8, -1)):
        F, K = joints[foot], joints[knee]; y0, y1 = F[1] - .07, F[1] + .22; axis = lambda y, e: F[e] + (K[e] - F[e]) * np.maximum(0, (y - F[1]) / (K[1] - F[1]))
        def polar(q):
            dx, dz = q[:, 0] - axis(q[:, 1], 0), q[:, 2] - axis(q[:, 1], 2); return np.hypot(dx, dz), (np.arctan2(dx, dz) / np.pi + 1) * A / 2
        def lines(g):
            P, t = g["P"], g["levels"][0]; a, b = np.concatenate([t[:, 0], t[:, 1], t[:, 2]]), np.concatenate([t[:, 1], t[:, 2], t[:, 0]]); m = P[a, 0] * sign > 0; a, b = a[m], b[m]; q = np.concatenate([P[a] + (P[b] - P[a]) * k for k in (0, .25, .5, .75)]); q = q[(q[:, 1] >= y0) & (q[:, 1] <= y1)]; r, f = polar(q)
            return q[:, 1], r, np.floor(f).astype(int) % A, np.minimum(H - 1, np.floor((q[:, 1] - y0) / (y1 - y0) * H).astype(int))
        near = np.full((H, A), 9.0); far = np.zeros((H, A)); inner = np.full((H, A), 9.0); hem = np.full(A, 9.0); top = np.full(A, -9.0); y, r, a, h = lines(leg); ok = r <= .2; y, r, a, h = y[ok], r[ok], a[ok], h[ok]; np.minimum.at(near, (h, a), r)
        for k in range(-2, 3):
            np.minimum.at(hem, (a + k) % A, y)
        low = y < hem[a] + .03
        if low.any() and r[low].mean() > .079 * joints[27][1]:
            continue  # so wide a hem falls free round the shoe, which stays in sight
        y, r, a, h = lines(shoe); np.maximum.at(far, (h, a), r); np.minimum.at(inner, (h, a), r)
        for k in range(-1, 2):
            np.maximum.at(top, (a + k) % A, y)
        wide = []
        for a in np.flatnonzero((hem < 8) & (top > hem + .004)):
            h = min(H - 1, int((min(y1, hem[a] + .008) - y0) / (y1 - y0) * H))
            if near[h, a] < 8 and far[h, a] > 0:
                wide.append(near[h, a] - far[h, a])
        if not wide:
            continue
        over = sorted(wide)[len(wide) // 2] > -.004; R = near if over else inner; R[R > 8] = 0
        for _ in range(24):
            Q = R.copy(); has = Q > 0; up = lambda m, d: np.pad(m, ((1, 1), (0, 0)))[1 + d:1 + d + H]; u = up(Q, -1) + up(Q, 1) + np.roll(Q, -1, 1) + np.roll(Q, 1, 1); k = up(has * 1, -1) + up(has * 1, 1) + np.roll(has, -1, 1) * 1 + np.roll(has, 1, 1) * 1; m = ~has & (k > 0); R[m] = u[m] / k[m]
            if not (~has & (k == 0)).any():
                break
        g = shoe if over else leg; old = g["P"]; P = g["P"] = old.copy(); line = hem if over else top; r, f = polar(P); f = f - .5; a = (np.floor(f).astype(int) + A) % A; b = (a + 1) % A; k = f - np.floor(f); y = P[:, 1].copy()
        ok = (P[:, 0] * sign > 0) & (y <= y1 + .02) & (y >= y0) & (np.abs(line[a]) < 8) & (np.abs(line[b]) < 8); l = line[a] * (1 - k) + line[b] * k; deep = np.where(ok, y - l if over else l - y, -1); gone = deep > (.050 if over else .022); e0 = step(-.012, .001, deep); e = e0 * step(-.005, .030, y - F[1]) if over else e0  # of a shoe only the shaft above the ankle goes with the shin and is drawn in: below it leather bends with the foot; from afar, where cloth does not move, all of it is drawn in (far)
        h = np.clip(((np.maximum(y, l + .004) if over else np.minimum(y, l - .004)) - y0) / (y1 - y0) * H - .5, 0, H - 1.001); h0 = np.floor(h).astype(int); t = h - h0
        m = np.maximum(.012, (R[h0, a] * (1 - k) + R[h0, b] * k) * (1 - t) + (R[h0 + 1, a] * (1 - k) + R[h0 + 1, b] * k) * t - (.005 if over else .002)); q = np.where((e0 > 0) & (r > m), m / np.maximum(r, 1e-9) - 1, 0); go = np.zeros_like(P)
        for c in (0, 2):
            x = axis(y, c); go[:, c] = (P[:, c] - x) * q * e0; P[:, c] += (P[:, c] - x) * q * e
        if over:
            n = np.arange(len(P)); W = np.zeros((len(P), 53)); W[:, knee] = e
            for c in range(4):
                W[n, g["bones"][:, c]] += g["shares"][:, c] * (1 - e)
            b = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, b, 1); w /= w.sum(1, keepdims=True); b[w == 0] = 0; g["bones"], g["shares"] = b.astype("u1"), w
            if g.get("lies") is not None:  # a lace goes with the leather it lies on, and ends with it
                j = g["lies"]; m = np.flatnonzero((j != n) & (old[:, 0] * sign > 0)); j = j[m]; P[m] = old[m] + P[j] - old[j]; go[m] = go[j]; gone[m] = deep[j] > .050; g["bones"][m], g["shares"][m] = g["bones"][j], g["shares"][j]
        g["far"] = g["far"] + go; g["levels"] = [t[~gone[t].all(1)] for t in g["levels"]]; g["N"] = gather(P, g["index"], len(P), g["same"])


def outfit(body):
    """The garments worn: points, normals, faces for each level, and the body faces they hide."""
    fit = variety()["bodies"][body.a["body"]]["fit"]; hidden = np.zeros(20000, bool); out, cover = [], None
    for slot in reversed(SLOTS):
        g = body.a["outfit"].get(slot)
        if not g:
            continue
        h, d = read("outfits/" + g["name"]); P = garment_points(d, h, fit, body); gone = np.zeros(len(P), bool); far = None
        if slot == "top":
            cover = drum(P, body.joints, d["index"].astype(int).reshape(-1, 3))
        bones, shares = d["bones"], d["shares"] / 255
        if slot == "bottom" and cover is not None:
            skirt = g["name"].startswith("skirt"); P, gone, low = beneath(P, cover, .010 if g["name"].startswith("shorts") else .016, garment_offsets(d, h, fit), skirt); bones, shares = (bones, shares) if (body.a["outfit"].get("top") or {}).get("name") == "coat" else with_hem(P, low, bones, shares, body.joints); far = tucked(P, cover, low); let_out(next(o for o in out if o["slot"] == "top"), drum(P, body.joints, d["index"].astype(int).reshape(-1, 3), True), cover, body.joints)  # the fronts of a coat go with their own leg, as trousers do
        any_fit = next(d["fit_" + k] for k in "fmgb" if "fit_" + k in d).astype(int); same = twins(d, any_fit, "hang" in h)
        n = gather(P, d["index"].astype(int), len(P), same); bits = np.unpackbits(d["hides"], bitorder="little"); hidden[:len(bits)] |= bits.astype(bool)
        levels = [d["index"].astype(int)] + [d["index_%d" % i].astype(int) for i in (1, 2, 3) if "index_%d" % i in d]
        out.append(dict(slot=slot, name=g["name"], g=g, look=h["look"], metres=h["metres"], P=P, far=P if far is None else far, N=n, uv=d["uv"] / 65535, bones=bones, shares=shares, same=same, index=d["index"].astype(int), levels=[t[~gone[t].all(1)] for t in levels], lies=d["lies"].astype(int) if "lies" in d else None))
    cuffs(out, body.joints); return out, hidden


UNDER = (0, .022, .036, .042)  # how far skin under cloth is drawn in at each level
EDGE = .4  # the share of it where the bare skin begins, still well under the cloth


def shown_body(hidden, tri, level):
    """The body's faces that no cloth hides. Coarse faces go when every corner lies in hidden cloth only."""
    h, c = read("library/core"); q = next(x for x in h["pieces"] if x["name"] == "skin_body"); f = c["face_of"]; index = c["index"][q["start"] // 3:(q["start"] + q["count"]) // 3]
    keep = (f < 0) | ~hidden[np.maximum(f, 0)]
    if level == 0:
        return tri[keep]
    return tri[_seen(index[keep], c["point"])[tri].sum(1) >= (1 if level == 1 else 2)]  # from afar a collar has gaps: rather its own inside there than skin


def _seen(faces, point):
    """The corners that some bare face uses, and their twins at the seams of the picture."""
    seen = np.zeros(point.max() + 1, bool); seen[point[faces.reshape(-1)]] = True
    return seen[point]


def covered(hidden):
    """How much each of the core's corners lies under cloth (EDGE where bare skin begins): from three metres on they are drawn in a little, so coarse cloth never shows skin; at close they stay."""
    h, c = read("library/core"); q = next(x for x in h["pieces"] if x["name"] == "skin_body"); f = c["face_of"]; index = c["index"][q["start"] // 3:(q["start"] + q["count"]) // 3]
    keep = (f < 0) | ~hidden[np.maximum(f, 0)]; seen = _seen(index[keep], c["point"]); dark = _seen(index[~keep], c["point"])
    return dark * np.where(seen, EDGE, 1.0)
