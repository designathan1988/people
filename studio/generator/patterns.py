"""Paper patterns, drafted from the measures of a body the way a cutter does: front, back, sleeve with its cap, rib, cuff, waistband, trouser legs.

The shapes follow the basic blocks of pattern making (Aldrich) and the made-to-measure programs of GarmentCode (Korosteleva & Sorkine-Hornung 2023, MIT). Metres."""
import functools

import numpy as np
from scipy.spatial import ConvexHull

from drape import Piece2, curve, inside, length  # noqa: F401
from tailor import step

LINE = lambda *p: np.array(p, float)


def joined(*lines):
    out = [np.asarray(lines[0], float)]
    for l in lines[1:]:
        out.append(np.asarray(l, float)[1:])
    return np.concatenate(out)


class Measures:
    """Girths, widths and heights of a dummy."""

    def __init__(self, d):
        self.d, self.J, self.S = d, d.J, d.S; J, S = d.J, d.S; used = np.unique(d.tri0); p = d.soft[used]; arm = d.arm0[used]; self.trunk = p[arm < .35]; T = self.trunk
        ys = np.arange(J["foot_l"][1], J["neck"][1] + .10 * S, .01); self.y = ys; row = [T[np.abs(T[:, 1] - y) < .013] for y in ys]
        legs = ys < J["thigh_l"][1] - .10 * S; g, a, f, b = [], [], [], []
        for q, l in zip(row, legs):
            if l:
                q = q[q[:, 0] > 0]
            if len(q) < 6:
                g.append(np.nan); a.append(np.nan); f.append(np.nan); b.append(np.nan); continue
            h = q[:, [0, 2]]; v = h[ConvexHull(h).vertices]; g.append(np.linalg.norm(v - np.roll(v, 1, 0), axis=1).sum()); a.append(np.abs(q[:, 0]).max()); f.append(q[:, 2].max()); b.append(q[:, 2].min())
        fill = lambda v: np.interp(ys, ys[np.isfinite(v)], np.array(v)[np.isfinite(v)]); self.g, self.a, self.f, self.b = (fill(np.array(v, float)) for v in (g, a, f, b))
        pel = J["pelvis"][1]; between = lambda lo, hi: (ys > lo) & (ys < hi)
        m = between(J["spine_02"][1], J["clavicle_l"][1] - .06 * S); self.y_chest = ys[m][self.g[m].argmax()]; self.chest = self.g[m].max(); m = between(pel + .03 * S, J["spine_02"][1] + .03 * S); self.y_waist = ys[m][self.g[m].argmin()]; self.waist = self.g[m].min(); m = between(pel - .10 * S, pel + .06 * S); self.y_hip = ys[m][self.g[m].argmax()]; self.hip = self.g[m].max()
        mid = T[(np.abs(T[:, 0]) < .012) & (T[:, 1] > pel - .16 * S) & (T[:, 1] < pel)]; self.y_crotch = mid[:, 1].min() if len(mid) else pel - .10 * S
        # the shoulder: from the root of the neck to the bone's end
        sx = J["upperarm_l"][0] * .97; top = lambda x: p[(np.abs(p[:, 0] - x) < .014) & (np.abs(p[:, 2] - J["upperarm_l"][2]) < .06) & (p[:, 1] < J["neck"][1] + .05 * S)][:, 1].max(); self.tip = np.array([sx, top(sx)]); self.top = top
        A, B, C = J["upperarm_l"], J["forearm_l"], J["hand_l"]; self.l1, self.l2 = np.linalg.norm(B - A), np.linalg.norm(C - B); q = p[(arm > .6) & (p[:, 0] > 0)]; self.arm_r = []
        for a_, b_, ts in ((A, B, np.linspace(.35, 1, 6)), (B, C, np.linspace(.15, 1, 6))):
            u = (b_ - a_) / np.linalg.norm(b_ - a_)
            for t in ts:
                c = a_ + (b_ - a_) * t; w = q - c; h = w @ u; w = w[np.abs(h) < .02]; h = h[np.abs(h) < .02]; r_ = np.linalg.norm(w - h[:, None] * u, axis=1); r_ = r_[r_ < .10]; self.arm_r.append(np.percentile(r_, 85) if len(r_) else .04)
        self.bicep, self.wrist = 2 * np.pi * self.arm_r[1], 2 * np.pi * self.arm_r[-1]; self.y_pit = self.tip[1] - .155 * S

    def __getattr__(self, k):
        raise AttributeError(k)

    def girth(self, y):
        return float(np.interp(y, self.y, self.g))

    def show(self):
        c = lambda v: round(float(v) * 100, 1); return dict(chest=c(self.chest), waist=c(self.waist), hip=c(self.hip), y_chest=c(self.y_chest), y_waist=c(self.y_waist), y_hip=c(self.y_hip), y_crotch=c(self.y_crotch), tip=[c(v) for v in self.tip], bicep=c(self.bicep), wrist=c(self.wrist), arm=c(self.l1 + self.l2), S=round(self.S, 3))


@functools.lru_cache(None)
def measures(ref):
    import sewing
    return Measures(sewing.other(ref))


# ---- where a flat piece begins: wrapped round the body, a little away from it
def round_trunk(m, y0, half, back=False, room=.022):
    """x: across from the middle, y: up from y0 (a height in the room); half(y): the piece's own half width."""
    def f(q):
        Y = q[:, 1] + y0; w = np.maximum(half(q[:, 1]), 1e-3); a = np.clip(q[:, 0] / w, -1, 1) * np.pi / 2; A, F, B = (np.interp(Y, m.y, v) for v in (m.a, m.f, m.b)); c = (F + B) / 2; X = (A + room) * np.sin(a); Z = np.where(back, c - (c - B + room) * np.cos(a), c + (F - c + room) * np.cos(a)); return np.stack([-X if back else X, Y, Z], 1)
    return f


def round_arm(m, side, s0, full, room=.012, z=0.0):
    """A sleeve: x round the arm (0 on top), y towards the shoulder; s0: how far from the shoulder's joint y=0 lies."""
    J = m.J; A, B, C = J["upperarm_l"], J["forearm_l"], J["hand_l"]; ts = np.r_[np.linspace(.35, 1, 6) * m.l1, m.l1 + np.linspace(.15, 1, 6) * m.l2]
    def f(q):
        s = s0 - q[:, 1]; u1, u2 = (B - A) / m.l1, (C - B) / m.l2; k = step(m.l1 - .03, m.l1 + .03, s)[:, None]; c = np.where((s < m.l1)[:, None], A + u1 * s[:, None], B + u2 * (s - m.l1)[:, None]); ax = u1 * (1 - k) + u2 * k; ax /= np.linalg.norm(ax, axis=1, keepdims=True); front = np.array([0, 0, 1.0]) - ax * ax[:, 2:]; front /= np.linalg.norm(front, axis=1, keepdims=True); up = np.cross(front, ax); up *= np.sign(up[:, 1:2]); w = np.maximum(full(q[:, 1]), 1e-3); th = 2 * np.pi * np.clip(q[:, 0] / w, -.5, .5) * (-1 if side > 0 else 1); r = np.maximum(w / (2 * np.pi), np.interp(s, ts, m.arm_r) + room)[:, None]
        p = c + r * (np.cos(th)[:, None] * up + np.sin(th)[:, None] * front); p[:, 0] *= side; return p
    return f


# ---- tops
def width_at(line_pairs):
    """Half width of a piece at a height, from its side lines."""
    pts = np.concatenate(line_pairs); o = np.argsort(pts[:, 1]); return lambda y: np.interp(y, pts[o, 1], pts[o, 0])


def bodice(m, ease, hem, neck=(.070, .075, .018), drop=0.0, waist=0.0, scye=0.0, flare=0.0, slope=None, tail=0.0, v=False, name=("front", "back"), bust=0.0, sweep=1.0):
    """Front and back of a top. ease: added to the chest girth; hem: height above the pelvis joint; neck: half width, depth in front, depth behind; drop: the shoulder's seam beyond the bone; scye: a deeper armhole; waist: drawn in at each side."""
    S, J = m.S, m.J; C = (m.chest + ease) / 4; nw, nf, nb = (x * S for x in neck); y0 = J["pelvis"][1] + hem * S; top = m.top(nw) + .006 - y0; sx = m.tip[0] + drop * S; slope = np.tan(np.radians(21)) if slope is None else slope; ys = top - (sx - nw) * slope; yu = ys - (.178 + scye) * S; yw = m.y_waist - y0; hip = (m.girth(max(y0, m.y_hip)) + max(ease * .8, .05)) / 4 if y0 < m.y_waist else C; low = max(C + flare, min(hip, C + .035)) if y0 < m.y_waist else C
    out = {}
    for k, back in zip(name, (False, True)):
        c = C + (.004 if not back else -.004); x1 = sx - (.018 if not back else .008) * S; under = LINE([c, yu]); side = curve([low * sweep, tail * S], [low * sweep - waist * .3, max(yw * .45, .03)], [c - waist * 1.35, yw + (yu - yw) * .30], [c, yu]); arm = curve([c, yu], [x1 + (c - x1) * .22, yu + .002], [x1 - .010 * S, yu + (ys - yu) * .42], [sx, ys]); sh = LINE([sx, ys], [nw, top]); depth = nb if back else nf + bust
        n = LINE([nw, top], [0, top - depth]) if v and not back else curve([nw, top], [nw * (.96 if not back else .86), top - depth * (.62 if not back else .92)], [nw * (.55 if not back else .5), top - depth], [0, top - depth]); mir = lambda l: l[::-1] * [-1, 1]; b = curve([0, 0], [low * .5, 0], [low * .62, tail * S * .1], [low * sweep, tail * S]) if tail else LINE([0, 0], [low * sweep, 0])
        E = dict(hem=joined(mir(b), b), side_a=side, arm_a=arm, sh_a=sh, neck=joined(n, mir(n)), sh_b=mir(sh), arm_b=mir(arm), side_b=mir(side)); half = width_at([b[-1:], side, arm, sh]); out[k] = Piece2(k, E, round_trunk(m, y0, half, back))
    out["at"] = dict(y0=y0, top=top, ys=ys, yu=yu, C=C, nw=nw, sx=sx, low=low); f, b = name; return out, [((f, "side_a"), (b, "side_b")), ((f, "side_b"), (b, "side_a")), ((f, "sh_a"), (b, "sh_b")), ((f, "sh_b"), (b, "sh_a"))]


def sleeves(m, body, around, long, wrist, names=("front", "back"), full=1.0, crown=None):
    """Two sleeves whose cap fits the armhole. around: girth at the biceps; long: from the shoulder's bone; wrist: girth at the end; full: more cloth in the cap (gathers)."""
    f, b = names; arm = (length(body[f].edges["arm_a"]) + length(body[b].edges["arm_a"])) / 2 * 1.015 * full; w = around / 2; cap = lambda h: joined(curve([w, 0], [w * .62, h * .02], [w * .46, h * .98], [0, h])); lo, hi = .02, .30
    for _ in range(40):
        h = (lo + hi) / 2; lo, hi = (h, hi) if length(cap(h)) < arm else (lo, h)
    h = h if crown is None else crown; L = long - h; e = wrist / 2; under = curve([e, -L], [e + (w - e) * .30, -L * .66], [w, -L * .33], [w, 0]) if L > .2 else LINE([e, -L], [w, 0]); mir = lambda l: l[::-1] * [-1, 1]; c = cap(h); pieces, seams = [], []
    for side, n in ((1, "sleeve_l"), (-1, "sleeve_r")):
        E = dict(wrist=LINE([-e, -L], [e, -L]), under_a=under, cap_a=c, cap_b=mir(c), under_b=mir(under)); wide = lambda y, u=under: 2 * np.interp(y, u[:, 1], u[:, 0]); s0 = h - .030 * m.S + max(0, body["at"]["sx"] - m.tip[0] - .012 * m.S); pieces.append(Piece2(n, E, round_arm(m, side, s0, wide), 1.0)); fr, bk = ("arm_a", "arm_b") if side > 0 else ("arm_b", "arm_a"); cf, cb = ("cap_b", "cap_a") if side > 0 else ("cap_a", "cap_b"); seams += [((n, cf), (f, fr)), ((n, cb), (b, bk)), ((n, "under_a"), (n, "under_b"))]
    return pieces, seams, dict(h=h, L=L, s0=h - .030 * m.S + max(0, body["at"]["sx"] - m.tip[0] - .012 * m.S))


def band(m, name, long, high, place, arm=0.0):
    """A straight strip closed to a ring; its lower edge (or upper) is sewn on."""
    a = long / 2; return Piece2(name, dict(low=LINE([-a, 0], [a, 0]), end_a=LINE([a, 0], [a, high]), up=LINE([a, high], [-a, high]), end_b=LINE([-a, high], [-a, 0])), place, arm)


def neck_rib(m, body, high=.020, tight=.90):
    """The knitted band round a neck: shorter than the neck line, so it lies close."""
    f, b = body["front"].edges["neck"], body["back"].edges["neck"]; long = (length(f) + length(b)) * tight; A = body["at"]; J = m.J; d0, d1 = -f[:, 1].min() + A["top"], -b[:, 1].min() + A["top"]
    def place(q):
        a = q[:, 0] / long * 2 * np.pi; c = np.cos(a); y = A["y0"] + A["top"] - np.where(c > 0, d0 * np.abs(c) ** 1.6, d1 * np.abs(c) ** 1.6) + q[:, 1] * .6; R = A["nw"] - q[:, 1] * .5; return np.stack([R * np.sin(a), y, J["neck"][2] + .012 * m.S + (R + .012) * c], 1)
    # its middle lies at the front; the ends meet behind
    p = band(m, "rib", long, high, place); n = len(f); lo = p.edges.pop("low"); k = length(f) / (length(f) + length(b)); x = long / 2; q = x * k; p.edges = dict(low_b1=LINE([-x, 0], [-q, 0]), low_f=LINE([-q, 0], [q, 0]), low_b2=LINE([q, 0], [x, 0]), **p.edges); del lo, n
    e = body["back"].edges; l = e.pop("neck"); h = len(l) // 2; new = {}
    for key, v in list(e.items()):
        new[key] = v
        if key == "sh_a":
            new["neck_a"], new["neck_b"] = l[:h + 1], l[h:]
    body["back"].edges = new; return p, [(("rib", "low_f"), ("front", "neck")), (("rib", "low_b2"), ("back", "neck_b")), (("rib", "low_b1"), ("back", "neck_a")), (("rib", "end_a"), ("rib", "end_b"))]


def cuffs(m, sl, long, high, at, names=("cuff_l", "cuff_r")):
    """A band at each wrist; the sleeve is gathered into it. at: how far from the shoulder's joint its upper edge lies."""
    out, seams = [], []
    for side, n, s in ((1, names[0], "sleeve_l"), (-1, names[1], "sleeve_r")):
        p = band(m, n, long, high, round_arm(m, side, at + high, lambda y: np.full(len(y), long), room=.006), 1.0); out.append(p); seams += [((n, "up"), (s, "wrist")), ((n, "end_a"), (n, "end_b"))]
    return out, seams


# ---- trousers
def legs(m, ease=.06, waist_y=.085, knee=.44, hem=.40, long=0.0, crotch=.022, waist_ease=.03, short=None, real=None, band=.038):
    """Four pieces: front and back of each leg. waist_y: height of the waist's seam above the pelvis joint; knee, hem: girths; long: more length than to the ankle; short: height of the hem above the crotch line, negative.
    real: finished measures of a real pair (specs.TROUSERS, metres); they take the place of the eases, and the pieces are drawn until they measure exactly that."""
    S, J = m.S, m.J; yw = J["pelvis"][1] + waist_y * S; yc = m.y_crotch - crotch * S; R = yw - yc; H = m.hip + ease; W = m.girth(yw) + waist_ease; f, b = H / 4 - .010, H / 4 + .010; fe, be = H / 16 - .004, H / 8 + .004; hd = max(yw - m.y_hip, .05); low = -(yc - J["foot_l"][1] + .010 + long) if short is None else short; yk = J["calf_l"][1] - yc
    if real:
        H, W, knee, hem = real["hip"], real["waist"] + .024, real.get("knee", knee), real["opening"]; f, b = H / 4 - .010, H / 4 + .010; hd = min(.175 - band, .12)
    take = max((H - W) / 2, 0); fs, bs, bc = (take * .24, take * .28, take * .30) if not real else (take * .28, take * .34, take * .38); rest_ = {}; out, seams = [], []; ups = .022 * S
    def outline(back, e, R, up):
        w = b if back else f; x_c = (w - e) / 2 + (.004 if back else 0); add = .012 if back else -.012; kn, he = (knee / 2 + add) / 2, (hem / 2 + add) / 2; drop = .010 if back else 0.0; s_ = bs if back else fs; cx = bc if back else .006; up = up if back else 0; thin = .012
        side_top = curve([w - thin, 0], [w - thin * .2, (R - hd) * .75], [w - s_ * .10, R - hd * .62], [w - s_, R])
        if low < yk - .05:
            side = joined(curve([x_c + he, low], [x_c + he, low * .55 + yk * .45], [x_c + kn, yk + (low - yk) * .25], [x_c + kn, yk]), curve([x_c + kn, yk], [x_c + kn * 1.02, yk * .62], [w - thin - (w - thin - x_c - kn) * .28, yk * .28], [w - thin, 0]), side_top); ins = joined(curve([-e, -drop], [-e * .62, yk * .28], [x_c - kn, yk * .60], [x_c - kn, yk]), curve([x_c - kn, yk], [x_c - kn, yk + (low - yk) * .25], [x_c - he, low * .55 + yk * .45], [x_c - he, low]))
        else:
            side = joined(curve([x_c + he, low], [x_c + he, low * .5], [w - thin, low * .3], [w - thin, 0]), side_top); ins = curve([-e, -drop], [-e * .80, low * .3], [x_c - he, low * .7], [x_c - he, low])
        top = LINE([w - s_, R], [cx, R + up]); rise = curve([cx, R + up], [cx * .55, R * .52], [.004 if not back else .0, R * .20 if not back else R * .10], [-e, -drop]) if back else curve([cx, R], [.002, R * .55], [-.002, .012], [-e, 0])
        return w, e, x_c, he, side, ins, top, rise
    def wide_at(o, y):
        side, ins = o[4], o[5]; i, j = np.argsort(side[:, 1]), np.argsort(ins[:, 1]); return np.interp(y, side[i, 1], side[i, 0]) - np.interp(y, ins[j, 1], ins[j, 0])
    def until(goal, lo, hi, measure):
        for _ in range(40):
            x = (lo + hi) / 2; lo, hi = (x, hi) if measure(x) < goal else (lo, x)
        return x
    if real:
        share = .30
        for _ in range(6):
            E_ = until(real["thigh"], .02, .30, lambda x: wide_at(outline(False, x * share, R, 0), -.0254) + wide_at(outline(True, x * (1 - share), R, ups), -.0254)); fe, be = E_ * share, E_ * (1 - share)
            R = until(real["front_rise"] - band, .10, .40, lambda x: length(outline(False, fe, x, 0)[7])); ups = until(real["back_rise"] - band, -.03, .12, lambda x: length(outline(True, be, R, x)[7]))
        yw = yc + R
    for back in (False, True):
        w, e, x_c, he, side, ins, top, rise = outline(back, be if back else fe, R, ups)
        E = dict(hem=LINE([x_c - he, low], [x_c + he, low]), side=side, top=top, rise=rise, inside=ins); wide = (np.stack([np.r_[side[:, 1]], np.r_[side[:, 0]]], 1), np.concatenate([rise, ins])); rest_["back" if back else "front"] = dict(w=w, e=e, x_c=x_c, R=R, up=ups if back else 0.0, low=low, top=top, side=side)
        for sgn, n in ((1, "l"), (-1, "r")):
            # seen from outside: the front of the left leg and the back of the right one have their side seam at the right hand
            keep = (sgn > 0) != back; E2 = E if keep else {k: E[k][::-1] * [-1, 1] for k in ("hem", "inside", "rise", "top", "side")}
            def place(q, sgn=sgn, back=back, keep=keep, wide=wide, w=w, e=e, x_c=x_c):
                x = q[:, 0] if keep else -q[:, 0]; y = q[:, 1]; Y = y + yc; o = np.argsort(wide[0][:, 0]); xs = np.interp(y, wide[0][o, 0], wide[0][o, 1]); o = np.argsort(wide[1][:, 1]); xi = np.interp(y, wide[1][o, 1], wide[1][o, 0]); t = np.clip((x - xi) / np.maximum(xs - xi, 1e-3), 0, 1)
                hx, kx, ax = J["thigh_l"], J["calf_l"], J["foot_l"]; cx_ = np.interp(Y, [ax[1], kx[1], hx[1]], [ax[0], kx[0], hx[0]]); cz = np.interp(Y, [ax[1], kx[1], hx[1]], [ax[2], kx[2], hx[2]]); g = np.interp(Y, m.y, m.g); r_ = np.maximum((xs - xi) * 2 / (2 * np.pi), g / (2 * np.pi) * 1.0 + .010); a = (t - .5) * np.pi; lx = cx_ + r_ * np.sin(a); lz = cz + (-1 if back else 1) * r_ * np.cos(a)
                A, F, B = (np.interp(np.maximum(Y, yc + .03), m.y, v) for v in (m.a, m.f, m.b)); c = (F + B) / 2; u = np.clip(np.maximum(x, 0) / w, 0, 1) * np.pi / 2; px = (A + .018) * np.sin(u); pz = np.where(back, c - (c - B + .018) * np.cos(u), c + (F - c + .018) * np.cos(u)); under = np.clip(-x / e, 0, 1); pz = pz * (1 - under) + c * under; k = step(-.03, .05, y); return np.stack([sgn * (lx * (1 - k) + px * k), Y, lz * (1 - k) + pz * k], 1)
            out.append(Piece2(("back_" if back else "front_") + n, E2, place))
    for n in "lr":
        seams += [(("front_" + n, "side"), ("back_" + n, "side")), (("front_" + n, "inside"), ("back_" + n, "inside"))]
    seams += [(("front_l", "rise"), ("front_r", "rise")), (("back_l", "rise"), ("back_r", "rise"))]; return out, seams, dict(yw=yw, yc=yc, W=W, H=H, **rest_)


def waistband(m, info, pieces, high=.038, tight=1.0, long=None):
    """A band round the waist, closed at the front."""
    tops = {q.name: length(q.edges["top"]) for q in pieces}; long = long or (m.girth(info["yw"] + high / 2) + .012) * tight; all_ = sum(tops.values()); order = ["front_r", "back_r", "back_l", "front_l"]  # from the middle of the front over the wearer's right, seen from outside running to the left...
    order = order[::-1]; cuts = np.r_[0, np.cumsum([tops[k] for k in order])] / all_ * long - long / 2; J = m.J
    def place(q):
        a = q[:, 0] / long * 2 * np.pi; Y = info["yw"] + q[:, 1]; A, F, B = (np.interp(Y, m.y, v) for v in (m.a, m.f, m.b)); c = (F + B) / 2; s, k = np.sin(a), np.cos(a)  # x=0 lies behind
        return np.stack([-(A + .018) * s * 1.0, Y, c - np.where(k > 0, c - B + .018, F - c + .018) * k], 1)
    E = {"low_" + k: LINE([cuts[i], 0], [cuts[i + 1], 0]) for i, k in enumerate(order)}; x = long / 2; E.update(end_a=LINE([x, 0], [x, high]), up=LINE([x, high], [-x, high]), end_b=LINE([-x, high], [-x, 0])); p = Piece2("band", E, place); del J
    return p, [(("band", "low_" + k), (k, "top")) for k in order] + [(("band", "end_a"), ("band", "end_b"))]


# ---- rings sewn to a front and a back: hems of knitwear, cuffs, waistbands of skirts
def halves(piece, key):
    """An edge parted in its middle: key_a, key_b."""
    new = {}
    for k, v in piece.edges.items():
        if k == key:
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v, axis=0), axis=1))]; t = np.linspace(0, s[-1], 81); l = np.stack([np.interp(t, s, v[:, e]) for e in (0, 1)], 1); new[key + "_a"], new[key + "_b"] = l[:41], l[40:]
        else:
            new[k] = v
    piece.edges = new


def ring(m, name, long, high, y0, front, back, below=True, room=.016):
    """A strip closed behind, its middle in front; below: it hangs under the edges it is sewn to (hem bands), else it stands above them (waistbands). front, back: (piece, edge)."""
    f, b = length(front[0].edges[front[1]]), length(back[0].edges[back[1]]); x = long / 2; q = x * f / (f + b); halves(*back); J = m.J
    def place(p):
        a = p[:, 0] / long * 2 * np.pi; Y = y0 + p[:, 1]; A, F, B = (np.interp(Y, m.y, v) for v in (m.a, m.f, m.b)); c = (F + B) / 2; s, k = np.sin(a), np.cos(a); return np.stack([(A + room) * s, Y, c + np.where(k > 0, F - c + room, c - B + room) * k], 1)
    del J; n, n2 = front[0].name, back[0].name
    if below:
        E = dict(low=LINE([-x, 0], [x, 0]), end_a=LINE([x, 0], [x, high]), up_b2=LINE([x, high], [q, high]), up_f=LINE([q, high], [-q, high]), up_b1=LINE([-q, high], [-x, high]), end_b=LINE([-x, high], [-x, 0])); s = [((name, "up_f"), (n, front[1])), ((name, "up_b2"), (n2, back[1] + "_a")), ((name, "up_b1"), (n2, back[1] + "_b"))]
    else:
        E = dict(low_b1=LINE([-x, 0], [-q, 0]), low_f=LINE([-q, 0], [q, 0]), low_b2=LINE([q, 0], [x, 0]), end_a=LINE([x, 0], [x, high]), up=LINE([x, high], [-x, high]), end_b=LINE([-x, high], [-x, 0])); s = [((name, "low_f"), (n, front[1])), ((name, "low_b2"), (n2, back[1] + "_b")), ((name, "low_b1"), (n2, back[1] + "_a"))]
    return Piece2(name, E, place), s + [((name, "end_a"), (name, "end_b"))]


# ---- skirts
def skirt(m, y_top, long, waist, hem, hip=None, names=("skirt_f", "skirt_b"), room=.02, arc=0.0):
    """Front and back of a skirt. waist, hem: whole girths; hip: girth where the body is widest (a fitted skirt); arc: how far the hem's middle hangs below its sides on the flat piece (a cut that flares)."""
    out = []; w, h = waist / 4, hem / 4; yh = -(y_top - m.y_hip) * 1.18
    for back, n in zip((False, True), names):
        if hip:
            g = hip / 4; side = joined(curve([h, -long], [h, -long * .6], [g + .002, yh * 1.35], [g, yh]), curve([g, yh], [g - .001, yh * .55], [w + (g - w) * .22, yh * .30], [w, 0])); top = curve([w, 0], [w * .6, -.004], [w * .3, -.008], [0, -.008]); low = LINE([0, -long], [h, -long])
        else:
            side = LINE([h, -long + arc], [w, 0]); top = curve([w, 0], [w * .6, -arc * .30], [w * .3, -arc * .42], [0, -arc * .45]); low = curve([0, -long - arc * .45], [h * .4, -long - arc * .45], [h * .75, -long + arc * .1], [h, -long + arc])
        mir = lambda l: l[::-1] * [-1, 1]; E = dict(hem=joined(mir(low), low), side_a=side, top=joined(top, mir(top)), side_b=mir(side)); half = width_at([side])
        def place(q, half=half, back=back):
            Y = q[:, 1] + y_top; a = np.clip(q[:, 0] / np.maximum(half(q[:, 1]), 1e-3), -1, 1) * np.pi / 2; A, F, B = (np.interp(np.maximum(Y, m.y_hip - .12), m.y, v) for v in (m.a, m.f, m.b)); c = (F + B) / 2; wide = np.maximum(half(q[:, 1]) * 4 / (2 * np.pi) - (A + (F - B) / 2) / 2, 0) + room; X = (A + wide) * np.sin(a); Z = np.where(back, c - (c - B + wide) * np.cos(a), c + (F - c + wide) * np.cos(a)); return np.stack([-X if back else X, Y, Z], 1)
        out.append(Piece2(n, E, place))
    f, b = names; return out, [((f, "side_a"), (b, "side_b")), ((f, "side_b"), (b, "side_a"))]


def ankle_bands(m, info, long, high):
    """Knitted bands the legs of sweat pants are gathered into."""
    out, seams = [], []; J = m.J; y0 = info["yc"] + info["front"]["low"] - high
    for sgn, s in ((1, "l"), (-1, "r")):
        x = long / 2
        def place(q, sgn=sgn):
            a = q[:, 0] / long * 2 * np.pi; r_ = long / (2 * np.pi) + .006; Y = y0 + q[:, 1]; c = J["foot_l"]; return np.stack([sgn * c[0] + r_ * np.sin(a), Y, c[2] + .004 + r_ * np.cos(a)], 1)
        # x runs, seen from outside, towards the wearer's left; its quarter points are the legs' two seams
        n = "ankle_" + s; E = dict(low=LINE([-x, 0], [x, 0]), end_a=LINE([x, 0], [x, high]), up_b2=LINE([x, high], [x / 2, high]), up_f=LINE([x / 2, high], [-x / 2, high]), up_b1=LINE([-x / 2, high], [-x, high]), end_b=LINE([-x, high], [-x, 0])); out.append(Piece2(n, E, place)); seams += [((n, "up_f"), ("front_" + s, "hem")), ((n, "up_b2"), ("back_" + s, "hem_a")), ((n, "up_b1"), ("back_" + s, "hem_b")), ((n, "end_a"), (n, "end_b"))]
    return out, seams
