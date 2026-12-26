"""The wardrobe: each function cuts, drapes and sews one garment. Usage: python3 wardrobe.py [name ...] (no name: all, in parallel)."""
import json
import os
import subprocess
import sys
import time

import numpy as np

import patterns as pt
import sewing as sw
import sewn
import specs
from cloth import loops
from tailor import Piece, dummy, step


# ---- lines to cut on (>= 0 stays)
def neck(kind="crew", w=.078, front=.075, back=.012, power=2.0, soft=.005):
    def f(q):
        J, S = q.d.J, q.d.S
        x = np.abs(q.p[:, 0]); z = q.p[:, 2] - J["neck"][2] - .012 * S
        if kind == "v":
            x = np.where(x < w * S * .8, np.hypot(x, soft * S) - soft * S * (1 - x / (w * S * .8)), x)
        r = np.maximum(1 - (x / (w * S)) ** (1 if kind == "v" else power), 0)
        lv = J["neck"][1] - .012 * S - np.where(z > 0, front, back) * S * (r if kind == "v" else r ** (1 / power))
        return np.where(x < w * S, lv - q.p[:, 1], np.minimum(.02, J["neck"][1] - .012 * S - q.p[:, 1] + (x - w * S)))
    return f


def sleeve(t):
    def f(q):
        a = q.at
        return np.where(a["on_arm"], (t - a["arm"]) * .25, .02)
    return f


def hem_(y, front=0.0, curve=0.0):
    """Metres above the pelvis joint."""
    def f(q):
        J, S = q.d.J, q.d.S
        x = np.abs(q.p[:, 0])
        rise = curve * S * step(.10 * S, .19 * S, x) + front * S * step(.09 * S, 0, x) * (q.p[:, 2] > J["spine_02"][2])
        return np.where(q.arm > .5, .02, q.p[:, 1] - J["pelvis"][1] - y * S - rise)
    return f


def chest(d, slope, low=-.13):
    J, S = d.J, d.S
    return (slope, J["clavicle_l"][1] - .05 * S, J["pelvis"][1] + low * S)


G = {}


def garment(slot):
    def w(f):
        G[f.__name__] = (slot, f)
        return f
    return w


KNIT, WOVEN, DENIM, WOOL, RIB, SATIN, FLEECE, LEATHER = "jersey", "poplin", "denim", "wool", "knit", "satin", "fleece", "leather"


# ---- cut from flat patterns, sewn, and hung on somebody who stands (patterns.py, drape.py, sewn.py)
def line_to(points):
    """Distance on the flat piece to a line through points."""
    pts = np.array(points, float)
    def f(q):
        d = np.full(len(q), 9.0)
        for a, b in zip(pts[:-1], pts[1:]):
            u = b - a; t = np.clip(((q - a) @ u) / (u @ u), 0, 1); d = np.minimum(d, np.linalg.norm(q - a - t[:, None] * u, axis=1))
        return d
    return f


def patch(points, high=.0013, stitch=.004):
    """A piece sewn on: a pocket. Returns f(q) -> distance to its stitches, how far it stands out."""
    pts = np.array(points, float); edge = line_to(np.concatenate([pts, pts[:1]]))
    def f(q):
        e = edge(q); s = np.where(pt.inside(pts, q), e, -e); return s - stitch, high * step(-.0012, .0012, s)
    return f


def both_ways(*got):
    return np.min([np.abs(g) for g in got], axis=0)


def finished(name, q, slot, look, **k):
    g = sw.Garment(name, q, slot, None, look=look, refit=True, labels=q.p[:, 1], **dict(dict(target=7000), **k)); g.save(); return g


def knit_top(name, sex, look, ease=.10, hem=-.050, neck_=(.080, .094, .020), sleeve=.225, over=.090, end=.055, cloth="jersey", drop=.004, scye=0.0, waist=0.0, v=False, rib=.020, tight=.90, cuff=None, low=None, cap=1.0, stripes=None, zip_=False, pocket=None, seams_=None, parts=None, stitch=.020, slope=None, bust=0.0, stiff=None, turn=.008, cuff_ring=.022, low_ring=.02, band=.0, own_bands=False, **kw):
    """T-shirts, sweaters, sweatshirts and light jackets: front, back, sleeves with a cap; a knitted band round the neck, the wrists (cuff) and the hem (low), each shorter than the cloth it gathers.
    v: a pointed neck with its border drawn on (band: how wide); stripes(piece, x, y, at, sleeve) -> where the second colour lies; seams_(piece, x, at, sleeve) -> (distance to more seams, how far the cloth stands out)."""
    d = dummy(sex); m = pt.measures(d.ref); S, J = d.S, d.J; reach, flare = None, 0.0
    if name in specs.REAL:  # cut to the finished measures of a real one
        c = specs.cut(name, m); ease, hem, flare = c["ease"], c["hem"], c["flare"]; neck_ = (c.get("half_neck", neck_[0]), *neck_[1:]); waist = c.get("waist", waist); drop, scye, slope = c.get("drop", drop), c.get("scye", scye), c.get("slope", slope); over, end, sleeve, reach, cuff_ring = c.get("over", over), c.get("end", end), c.get("sleeve", sleeve), c.get("reach"), c.get("cuff_ring", cuff_ring)
    h0 = hem + (low or 0) / S
    B, seams = pt.bodice(m, ease, h0, neck=neck_, drop=drop, scye=scye, waist=waist, v=v, bust=bust, slope=slope, flare=flare if not low else 0.0); at = B["at"]; f, b = B["front"], B["back"]; P = [f, b]; a2 = dict(L=0, h=0); firm = {}
    if sleeve:
        long = sleeve > 1; total = (reach or m.l1 + m.l2 + .012) - (cuff or 0) - (.024 if name in ("denim_jacket", "track_jacket", "tee_long") else 0) if long else sleeve * S
        sl, s2, a2 = pt.sleeves(m, B, m.bicep + over, total, (m.wrist + end) if long else m.bicep + end, full=cap); P += sl; seams = seams + s2
        if cuff:
            c, s3 = pt.cuffs(m, sl, m.wrist + cuff_ring, cuff, a2["s0"] + a2["L"]); P += c; seams = seams + s3; firm["cuff"] = .15
    neck_line_ = np.concatenate([f.edges["neck"]]); neck_b = b.edges["neck"]
    if rib:
        r_, s3 = pt.neck_rib(m, B, rib, tight); P.append(r_); seams = seams + s3; firm["rib"] = .10
    if low:
        y0 = J["pelvis"][1] + hem * S; l_, s3 = pt.ring(m, "low", specs.REAL[name]["bottom"] / 100 if name in specs.REAL else max(m.girth(y0 + low / 2), m.girth(y0)) + low_ring + .03, low, y0, (f, "hem"), (b, "hem")); P.append(l_); seams = seams + s3; firm["low"] = .15
    firm.update(stiff or {}); q = sewn.Worn(d, P, seams, sewn.CLOTH[cloth], "top", stiff=firm); edge_f, edge_b = line_to(neck_line_), line_to(neck_b); ribs = lambda t: .0009 * np.abs(np.sin(t * np.pi / .0056))
    def marks(piece, x):
        far = np.full(len(x), .05); up = np.zeros(len(x)); col = np.full(len(x), -1.0)
        if piece in ("front", "back"):
            if not low:
                far = np.abs(x[:, 1] - stitch)
            if band:
                e = (edge_f if piece == "front" else edge_b)(x); far = np.minimum(far, np.abs(e - band)); col = np.where(e < band, 1.0, col)
        elif piece.startswith("sleeve"):
            if not cuff:
                far = np.abs(x[:, 1] + a2["L"] - stitch)
        else:
            up = ribs(x[:, 0]) * (cloth != "jersey" or piece != "rib")
        if stripes is not None:
            col = np.where(stripes(piece, x[:, 0], x[:, 1], at, a2), 1.0, col)
        if seams_ is not None:
            e, h = seams_(piece, x, at, a2); far = both_ways(far, e); up = up + h
        return far, up, col
    q.dress(turn=turn, zones=None if own_bands else {"rib": 1, "cuff": 1, "low": 1}, marks=marks); return finished(name, q, "top", look, parts=parts(q, at) if parts else (), **kw)


@garment("top")
def tee(name):
    return knit_top(name, "m", dict(name="Camiseta", colour="#d9d5cc", tint2="#d9d5cc", weave=KNIT, rough=.82, fuzz=.35))


@garment("top")
def tee_fitted(name):
    return knit_top(name, "f", dict(name="Baby look", colour="#b04a4f", tint2="#b04a4f", weave=KNIT, rough=.82, fuzz=.35), ease=.035, hem=-.035, neck_=(.084, .112, .024), sleeve=.150, over=.045, end=.035, waist=.022, bust=.006)


@garment("top")
def tee_long(name):
    return knit_top(name, "m", dict(name="Camiseta manga longa", colour="#3d4a5c", tint2="#3d4a5c", weave=KNIT, rough=.82, fuzz=.35), sleeve=1.9, over=.075, end=.045, ease=.09)


@garment("top")
def tee_wide(name):
    return knit_top(name, "m", dict(name="Camiseta larga", colour="#22242a", tint2="#22242a", weave=KNIT, rough=.82, fuzz=.4), ease=.24, hem=-.095, neck_=(.082, .096, .020), sleeve=.235, over=.160, end=.140, drop=.040, scye=.026, rib=.026)


@garment("top")
def jersey(name):
    def stripes(piece, x, y, at, a):
        if piece.startswith("sleeve"):
            e = y + a["L"]; return (e > .030) & (e < .052)
        return (np.abs(np.abs(x) - at["C"]) < .016) & (y < at["yu"]) if piece in ("front", "back") else np.zeros(len(x), bool)
    return knit_top(name, "m", dict(name="Camisa esportiva", colour="#1f6b45", tint2="#e8c53a", rough=.62, fuzz=.1, weave="mesh"), ease=.13, neck_=(.076, .150, .018), sleeve=.225, over=.100, end=.075, cloth="sport", v=True, rib=0, band=.015, stripes=stripes)


@garment("top")
def tank(name):
    return knit_top(name, "f", dict(name="Regata", colour="#e6e0d6", tint2="#e6e0d6", weave=RIB, rough=.8, fuzz=.3), cloth="bare", ease=.02, hem=-.035, neck_=(.094, .100, .070), sleeve=0, drop=-.014, scye=-.004, waist=.020, rib=0, bust=.004, stitch=.014, turn=.006)


@garment("top")
def blouse(name):
    """Open neck, sleeves full at the cap and gathered into a band below the elbow."""
    return knit_top(name, "f", dict(name="Blusa", colour="#c9a7a0", tint2="#c9a7a0", weave=WOVEN, rough=.76, fuzz=.10), ease=.14, hem=-.020, neck_=(.086, .108, .020), sleeve=1.9, over=.110, end=.110, cloth="satin", v=True, rib=0, cap=1.10, cuff=.028, own_bands=True, cuff_ring=.085, waist=.006, stitch=.010, turn=.006, bust=.006)


def woven_shirt(name, sex, look, ease=.125, hem=-.095, tail=.045, sleeve=1.9, over=.095, waist=.004, pocket=True, collar_kw=None, cuff=.060, n_buttons=7, neck_=(.068, .072, .020), drop=.006, cloth="poplin", placket=9, yoke=True, **kw):
    """A shirt: placket, yoke, patch pocket, sleeves gathered into cuffs, collar on a band."""
    d = dummy(sex); m = pt.measures(d.ref); S, J = d.S, d.J
    c_ = specs.cut(name, m); over, sleeve = c_["over"], c_.get("sleeve", sleeve)
    B, seams = pt.bodice(m, c_["ease"], c_["hem"], neck=(c_["half_neck"], *neck_[1:]), drop=c_["drop"], scye=c_["scye"], slope=c_["slope"], flare=c_["flare"], waist=c_.get("waist", 0.0), tail=tail); hem = c_["hem"]; at = B["at"]; P = [B["front"], B["back"]]; long = sleeve > 1; ring = m.wrist + c_.get("cuff_ring", .055); total = c_["reach"] - .024 - cuff if long else sleeve * S
    sl, s2, a2 = pt.sleeves(m, B, m.bicep + over, total, ring * 1.24 if long else m.bicep + c_["end"]); P += sl; seams = seams + s2
    if long:
        c, s3 = pt.cuffs(m, sl, ring, cuff, a2["s0"] + a2["L"]); P += c; seams = seams + s3
    q = sewn.Worn(d, P, seams, sewn.CLOTH[cloth], "top", stiff={"cuff": .5}); yp = at["yu"] + .005; X = .080 * S; w_ = .046; pocket_ = patch([(X - w_, yp), (X - w_, yp - .092), (X, yp - .108), (X + w_, yp - .092), (X + w_, yp)]); y_hem = lambda x: tail * S * step(.30, 1.0, np.abs(x) / at["low"]) ** 1.0
    stop = at["top"] - neck_[1] * S; low_ = -9 if placket > 1 else stop - placket
    def marks(piece, x):
        far = np.full(len(x), .05); up = np.zeros(len(x))
        if piece in ("front", "back"):
            far = np.abs(x[:, 1] - y_hem(x[:, 0]) - .008)
        if piece == "front":
            on = x[:, 1] > low_; far = np.where(on, both_ways(far, np.abs(x[:, 0]) - .0165), far); up += .0012 * step(.0185, .0165, x[:, 0]) * on * step(-.0195, -.0175, x[:, 0]); far = np.where(np.abs(x[:, 1] - low_) < .003, np.where(np.abs(x[:, 0]) < .0165, 0, far), far)
            if pocket:
                e, h = pocket_(x); far = both_ways(far, e, np.where((np.abs(x[:, 0] - X) < w_), x[:, 1] - yp + .024, .05)); up += h
        if piece == "back" and yoke:
            yk = at["ys"] - .035 * S; far = both_ways(far, x[:, 1] - yk); pleat = np.abs(np.abs(x[:, 0]) - .014); fade = step(yk - .16, yk - .01, x[:, 1]) * (x[:, 1] < yk); up += .0022 * fade * step(.018, .013, np.abs(x[:, 0])); far = np.where(fade > .75, np.minimum(far, pleat), far)
        if piece.startswith("cuff"):
            far = both_ways(x[:, 1] - .006, cuff - .006 - x[:, 1])
        if piece.startswith("sleeve"):
            e = x[:, 1] + a2["L"]; far = np.abs(e - .020) if not long else both_ways(line_to([(.045, -a2["L"]), (.045, -a2["L"] + .10), (.055, -a2["L"] + .115), (.065, -a2["L"] + .10), (.065, -a2["L"])])(x * [1, 1]), np.full(len(x), .05))
        return far, up
    q.dress(turn=.006, marks=marks); y0 = J["pelvis"][1] + hem * S; ys = np.linspace(y0 + stop - .055 * S, y0 + .085 * S, n_buttons) if placket > 1 else np.linspace(y0 + stop - .02 * S, y0 + stop - placket + .03, n_buttons)
    return finished(name, q, "top", look, parts=[sw.collar(q, **(collar_kw or {})), sw.buttons(q, ys, .0, zone=1)], target_parts=3400, **kw)


@garment("top")
def shirt(name):
    return woven_shirt(name, "m", dict(name="Camisa social", colour="#dfe5ee", tint2="#f4f2ec", weave=WOVEN, rough=.72, fuzz=.12))


@garment("top")
def shirt_short(name):
    return woven_shirt(name, "m", dict(name="Camisa estampada", colour="#26706b", tint2="#efe3c4", weave=WOVEN, rough=.70, fuzz=.12, pattern="leaves"), ease=.165, hem=-.085, tail=0.0, sleeve=.235, over=.125, drop=.010, cloth="satin")


@garment("top")
def shirt_fitted(name):
    return woven_shirt(name, "f", dict(name="Camisa feminina", colour="#eceae6", tint2="#f4f2ec", weave=WOVEN, rough=.68, fuzz=.10), ease=.075, hem=-.070, tail=.040, over=.070, waist=.020, pocket=False, cuff=.050, collar_kw=dict(stand=.024, fall_=.036, point=.066))


@garment("top")
def polo(name):
    return woven_shirt(name, "m", dict(name="Polo", colour="#8c2f39", tint2="#e6e0d6", weave="pique", rough=.80, fuzz=.25), ease=.10, hem=-.055, tail=0.0, sleeve=.225, over=.075, waist=0.0, pocket=False, placket=.135, n_buttons=3, cloth="jersey", yoke=False, collar_kw=dict(stand=.022, fall_=.034, point=.056))


@garment("top")
def sweater(name):
    return knit_top(name, "m", dict(name="Suéter", colour="#a8793e", tint2="#a8793e", weave=RIB, rough=.9, fuzz=.7), ease=.15, hem=-.045, neck_=(.082, .092, .020), sleeve=1.9, over=.110, end=.090, cloth="knit", cuff=.065, low=.060, rib=.026, scye=.012, drop=.010)


def hooded(q, at):
    h = sw.hood(q); return [h, sw.cord(q, .034, over=h.p), sw.cord(q, -.034, over=h.p)]


@garment("top")
def hoodie(name):
    S = dummy("m").S
    def more(piece, x, at, a):
        if piece != "front":
            return np.full(len(x), .05), np.zeros(len(x))
        e, h = patch([(-.105 * S, .004), (-.105 * S, .070 * S), (-.055 * S, .150 * S), (.055 * S, .150 * S), (.105 * S, .070 * S), (.105 * S, .004)], .0020, .005)(x); return e, h
    return knit_top(name, "m", dict(name="Moletom com capuz", colour="#5c6470", tint2="#cfd2d6", weave=FLEECE, rough=.88, fuzz=.6), ease=.20, hem=-.055, neck_=(.080, .088, .018), sleeve=1.9, over=.130, end=.105, cloth="fleece", cuff=.065, low=.065, rib=0, scye=.016, drop=.018, seams_=more, own_bands=True, parts=hooded)


@garment("top")
def track_jacket(name):
    def stripes(piece, x, y, at, a):
        return (np.abs(np.abs(x) - .016) < .006) & (y > -a["L"]) if piece.startswith("sleeve") else np.zeros(len(x), bool)
    def more(piece, x, at, a):
        if piece != "front":
            return np.full(len(x), .05), np.zeros(len(x))
        S = dummy("m").S; e = np.minimum(np.abs(np.abs(x[:, 0]) - .012), line_to([(.115 * S, .075), (.165 * S, .195)])(x * [1, 1] * np.stack([np.sign(x[:, 0]), np.ones(len(x))], 1))); zip_ = np.abs(x[:, 0]) < .0035; return e, np.where(zip_, .0012 * (np.sin(x[:, 1] * np.pi / .0022) > 0), 0)
    return knit_top(name, "m", dict(name="Jaqueta esportiva", colour="#1d2b4a", tint2="#e9e9e6", weave="tricot", rough=.76, fuzz=.14), ease=.15, hem=-.045, neck_=(.070, .070, .016), sleeve=1.9, over=.110, end=.090, cloth="sport", cuff=.050, low=.050, rib=0, stripes=stripes, seams_=more, own_bands=True, parts=lambda q, at: [sw.collar(q, stand=.045, fall_=.004, point=.004, open_=.004, roll=.002, room=.009), *sw.zipper(q, q.p[:, 1].min() + .012)])


@garment("top")
def denim_jacket(name):
    d = dummy("m"); J, S = d.J, d.S; flap = lambda x0, y0: patch([(x0 - .055 * S, y0), (x0 - .055 * S, y0 - .040 * S), (x0, y0 - .062 * S), (x0 + .055 * S, y0 - .040 * S), (x0 + .055 * S, y0)], .0018, .004)
    def more(piece, x, at, a):
        far = np.full(len(x), .05); up = np.zeros(len(x)); yk = at["yu"] + .020 * S; s = np.stack([np.abs(x[:, 0]), x[:, 1]], 1)
        if piece == "front":
            far = np.minimum(np.abs(s[:, 0] - .020), np.where(s[:, 0] > .020, np.abs(x[:, 1] - yk), .05)); far = np.minimum(far, np.abs(far - .006) + (far > .02) * .05); e, h = flap(.092 * S, yk)(s); up += h; far = both_ways(far, e); u, w_ = line_to([(.060 * S, yk - .05 * S), (.040 * S, 0)]), line_to([(.128 * S, yk - .05 * S), (.112 * S, 0)]); far = both_ways(far, u(s), u(s) - .006, w_(s), w_(s) - .006)
        if piece == "back":
            yb = at["ys"] - .060 * S; far = np.minimum(np.abs(x[:, 1] - yb), np.abs(x[:, 1] - yb + .006)); u = line_to([(.095 * S, yb), (.065 * S, 0)]); far = both_ways(far, np.where(x[:, 1] < yb, u(s), .05), np.where(x[:, 1] < yb, u(s) - .006, .05))
        if piece in ("low", "cuff_l", "cuff_r"):
            far = both_ways(x[:, 1] - .005, .040 - x[:, 1])
        return far, up
    return knit_top(name, "m", dict(name="Jaqueta jeans", colour="#4a6486", tint2="#9a7a4a", weave=DENIM, rough=.78, fuzz=.2), ease=.15, hem=-.030, neck_=(.070, .078, .016), sleeve=1.9, over=.100, end=.110, cloth="denim", cuff=.045, low=.045, cuff_ring=.060, low_ring=.045, rib=0, seams_=more, own_bands=True, stiff={"cuff": .6, "low": .6},
                    parts=lambda q, at: [sw.collar(q, stand=.022, fall_=.050, point=.072, open_=.022), sw.buttons(q, np.linspace(J["neck"][1] - .105 * S, J["pelvis"][1] - .010 * S, 6), 0, .0075, 1, 1.0)], target_parts=3400)


def jacket_base(name, sex, look, vee, tie_, lap=.085, breast=2, cloth="coat", pockets=-.02, arm=.007):
    """Jacket or coat: cut in heavy cloth, open to the button; beneath it the front of a shirt, its collar, a tie; lapels, buttons, flap pockets."""
    d = dummy(sex); m = pt.measures(d.ref); J, S = d.J, d.S; c = specs.cut(name, m); hem = c["hem"]; out_ = specs.REAL[name]["shoulder"] / 200; nw_ = c["half_neck"] * S; pad = .012 if sex == "m" else .008; c["slope"] = max(.025, float(m.top(nw_) - m.top(min(out_, m.tip[0]))) - pad * S) / (out_ - nw_); B, seams = pt.bodice(m, c["ease"], hem, neck=(c["half_neck"], vee, .010), drop=c["drop"], scye=c["scye"], slope=c["slope"], waist=c["waist"], v=True, flare=c["flare"]); at = B["at"]; f, b = B["front"], B["back"]; low = at["low"]
    if hem > -.2:  # the fronts swing apart below the last button
        cut_ = pt.curve([.0012, .135 * S], [.010 * S, .070 * S], [.016 * S, .002 * S], [.075 * S, 0], 60); f.edges["hem"] = np.concatenate([[[-low, 0]], (cut_ * [-1, 1])[::-1], [[0, .137 * S]], cut_, [[low, 0]]])
    sl, s2, a2 = pt.sleeves(m, B, m.bicep + c["over"], c["reach"] + arm, m.wrist + c["end"], full=1.03); q = sewn.Worn(d, [f, b, *sl], seams + s2, sewn.CLOTH[cloth], "top", h=.0165, arms=.45 if hem < -.2 else 1.0, pad=(pad, out_ / S)); y0 = at["y0"]; yb = J["neck"][1] - (vee + .035) * S; yk = J["pelvis"][1] + pockets * S - y0
    px = .112 * S; flap = patch([(px - .066 * S, yk + .002), (px - .064 * S, yk - .046 * S), (px + .062 * S, yk - .052 * S), (px + .066 * S, yk + .004)], .0036, .003); chest_ = patch([(.070 * S, at["yu"] - .010), (.071 * S, at["yu"] + .012), (.145 * S, at["yu"] + .020), (.144 * S, at["yu"] - .002)], .0014, .002); dart = line_to([(.098 * S, at["yu"] - .045), (.090 * S, yk + .004)]); side_ = line_to([(low * .80, at["yu"] - .01), (low * .78, 0)])
    def marks(piece, x):
        far = np.full(len(x), .05); up = np.zeros(len(x))
        if piece == "front":
            s = np.stack([np.abs(x[:, 0]), x[:, 1]], 1); e, h1 = flap(s); far = np.minimum(np.abs(e), dart(s)); up = h1; far = np.where(x[:, 1] < yb - y0 + .01, np.minimum(far, np.abs(x[:, 0] - .001)), far); up += .0016 * step(.022, .019, x[:, 0]) * (x[:, 0] > .001) * (x[:, 1] < yb - y0)
            if breast < 5:
                e, h2 = chest_(x); far = both_ways(far, e); up += h2
        elif piece == "back":
            far = np.where(x[:, 1] < at["yu"] + .12, np.abs(x[:, 0]), .05); up += .0018 * (x[:, 0] > 0) * step(.17, .15, x[:, 1]) * step(.02, .0, x[:, 0])
        else:
            far = np.where(np.abs(x[:, 0] + (.052 if piece.endswith("l") else -.052)) < .003, np.where(x[:, 1] < -a2["L"] + .10, 0, .05), far)
        return far, up
    q.close = .014; q.dress(turn=.012, marks=marks)
    # the shirt under it: only what the opening shows
    inner_neck = neck("shirt", .056, .018 if tie_ else .010, -.004)
    s = Piece(d, [inner_neck, lambda q: (.086 * np.clip(1 - (J["neck"][1] - q.p[:, 1]) / (vee * S), 0, 1) + .050) * S - np.abs(q.p[:, 0]) + 0 * q.arm, lambda q: q.p[:, 2] - J["neck"][2] + .014 * S, lambda q: q.p[:, 1] - (J["neck"][1] - (vee + .06) * S)], widen=chest(d, .1), gap=.006)
    s.drape(around=1.02, along=1.01, gap=.0055, steps=60, inner=14, hold=lambda q: np.full(len(q.p), .1)); s.refine()
    near_neck = lambda p: step(J["neck"][1] - (vee + .02) * S, J["neck"][1] - .05 * S, p[:, 1]); shirt_ = sw.Part(s.p, s.t, 1); shirt_.firm = lambda p: near_neck(p) * step(.100 * S, .060 * S, np.abs(p[:, 0])); shirt_.covers = True; full = Piece(d, [inner_neck, hem_(.1), sleeve(.3)], widen=chest(d, .1), gap=.006)
    inner = sw.collar(full, zone=1, fall_=.034, point=.066, open_=.001 if tie_ else .005, roll=.003, dip=.05 if tie_ else .25, wide=.6 if tie_ else 0, behind=.05); inner.firm = 1.0; lapel, over_ = sw.lapels(q, width=lap, over=inner)
    parts = [shirt_, inner, *lapel, sw.buttons(q, [yb - .105 * S * i for i in range(breast)], .0, .0095, 0)]
    if tie_:
        knot = sw.neck_line(full)[0]; s.p = sw.below(q, s.p, .010); k_ = sw.tie(s_front(full, s), 2, length=vee + .17, start=knot, over=inner.p[inner.p[:, 2] > J["neck"][2]]); r_, c_ = k_.grid.shape[:2]; face_ = k_.p[:r_ * c_]; low_ = face_[:, 1:2] < yb + .140 * S; to_ = np.where(low_, np.minimum(sw.below(q, face_, .014), sw.below(over_, face_, .005)), face_); go_ = (to_ - face_)[:, 2].reshape(r_, c_).min(1); go_ = np.minimum.accumulate(go_); go_ = np.convolve(np.pad(go_, 3, mode="edge"), np.ones(7) / 7, "valid"); d_ = np.zeros((r_ * c_, 3)); d_[:, 2] = np.repeat(go_, c_); k_.p = k_.p + sw.layers(d_, k_.grid); k_.firm = near_neck; end = k_.p[k_.t][:, :, 1].max(1) > J["neck"][1] - (vee + .100) * S; k_.t, k_.lab = k_.t[end], k_.lab[end]; parts.append(k_)  # what the buttoned front covers is not there
    shirt_.p = sw.behind_(q, shirt_, .010, 3); shirt_.p = sw.behind_(over_, shirt_, .010, 3)
    if not tie_ and look["tint2"] != look["tint3"] or name == "blazer_fitted":  # a shirt without a tie shows its front
        s.p = shirt_.p; high_ = sw.neck_line(full)[0][1]; front_ = s_front(full, s); low_ = J["neck"][1] - (vee + .02) * S; parts += [sw.placket(front_, low_, high=high_ - .002), sw.buttons(front_, np.arange(high_ - .045 * S, low_, -.070 * S), 0, .0055, 1)]
    if name == "blazer":
        parts += sw.cuffs(q)
    return finished(name, q, "top", look, parts=parts, target=6200, target_parts=5600)


def s_front(full, s):
    full.p, full.t = s.p, s.t  # the tie lies on the shirt that shows; the neck line is the whole shirt's
    x = sw.neck_line
    del x
    return Fronted(full, s)


class Fronted:
    def __init__(self, full, s):
        self.d, self.p, self.t = s.d, s.p, s.t

    def loop(self, where):
        # its own upper border, from side to side
        ls = [l for l in loops(self.t) if len(l) > 12]
        l = max(ls, key=len)
        return l


@garment("top")
def blazer(name):
    return jacket_base(name, "m", dict(name="Paletó com gravata", colour="#23283a", tint2="#eef0f2", tint3="#6b1f2a", weave=WOOL, rough=.86, fuzz=.35), .275, True)


@garment("top")
def blazer_fitted(name):
    return jacket_base(name, "f", dict(name="Blazer feminino", colour="#39353a", tint2="#f1ece4", tint3="#f1ece4", weave=WOOL, rough=.86, fuzz=.35), .255, False, lap=.072, breast=1, arm=.016, pockets=.030)


@garment("top")
def coat(name):
    return jacket_base(name, "m", dict(name="Casaco longo", colour="#a98d6a", tint2="#2b2a2c", tint3="#2b2a2c", weave=WOOL, rough=.92, fuzz=.65), .230, False, lap=.088, breast=3, pockets=-.045, arm=.004)


# ---- below the waist
def trousers_cut(name, sex, cloth, stiff=.5, band_high=.038, tight=1.0, ankle=None, elastic=False, **k):
    """Four legs' pieces and a waistband, hung; returns the garment and where its lines lie. ankle: (girth, height) of knitted bands; elastic: a gathered waist."""
    d = dummy(sex); m = pt.measures(d.ref)
    if ankle:
        k["long"] = k.get("long", 0.0) - ankle[1]
    real = specs.TROUSERS.get(name); real = real and {a: v / 100 for a, v in real.items()}
    P, seams, info = pt.legs(m, real=real, band=band_high, **k); band, s2 = pt.waistband(m, info, P, high=band_high, tight=tight, long=real and real["waist"] + .012); info["band"] = pt.length(band.edges["up"]); info["high"] = band_high; n = len(P); wy = (info["yw"] - d.J["pelvis"][1]) / d.S; P = P + [band]; seams = seams + s2
    if ankle:
        for q in P[:n]:
            if q.name.startswith("back"):
                pt.halves(q, "hem")
        a_, s3 = pt.ankle_bands(m, info, *ankle); P += a_; seams = seams + s3
    def pins(s):
        on = np.zeros(len(s.p)); on[np.unique(s.t[s.piece == n])] = .05; y = s.d.J["pelvis"][1] + wy * s.d.S; home = s.p.copy(); home[:, 1] = np.clip(home[:, 1], y, y + band_high * s.d.S / d.S); return on, home
    base = dict(sewn.CLOTH[cloth]) if isinstance(cloth, str) else dict(cloth)
    if info["front"]["low"] < -.5 and k.get("hem", .4) > .30:
        base["foot"] = .021
    q = sewn.Worn(d, P, seams, base, "bottom", stiff={"band": stiff, "ankle": .1}, pins=pins, soft=5); return d, q, info


def trousers_base(name, sex, look, cloth="wool", crease=False, slant=True, welts=True, fly=True, loops_=True, back_line=None, side_stripe=0.0, stitch=.030, colour_band=0, turn=.010, knit_bands=False, button=True, **k):
    """Tailored and sports trousers: slanted pockets, welt pockets behind, a pressed crease, belt loops, or an elastic waist."""
    d, q, I = trousers_cut(name, sex, cloth, **k); S = d.S; F, B = I["front"], I["back"]; R, low = F["R"], F["low"]; sx = F["top"][0, 0]; top_b = B["top"]
    mouth = line_to([(sx - .038 * S, R + .01), (sx + .010 * S, R - .150 * S)]); fly_ = line_to([(.034, R + .01), (.034, R - .110), (.026, R - .135), (.006, R - .150)]); c = (top_b[0, 0] + top_b[1, 0]) / 2; yb = R - .080 * S; welt = patch([(c - .060 * S, yb - .006), (c - .060 * S, yb + .006), (c + .060 * S, yb + .006), (c + .060 * S, yb - .006)], .0012, .0005); belt = np.array([0, .16, .34]) * I["band"]; ribs = lambda t, p_=.0062: .0011 * np.abs(np.sin(t * np.pi / p_))
    def marks(piece, x):
        far = np.full(len(x), .05); up = np.zeros(len(x)); col = np.full(len(x), -1.0); mir = piece in ("front_r", "back_l")
        if piece.startswith("ankle"):
            return far, ribs(x[:, 0]), col
        if piece == "band":
            if knit_bands:
                up = ribs(x[:, 0], .010) + .0012 * np.abs(np.sin(x[:, 1] / I["high"] * 3 * np.pi)); return far, up, col
            far = both_ways(x[:, 1] - .003, I["high"] - .003 - x[:, 1])
            if loops_:
                l = np.min([np.abs(np.abs(x[:, 0]) - b) for b in belt], axis=0); far = np.where(l < .006, np.abs(l - .0035), far); up += .0022 * step(.0058, .0045, l)
            return far, up, col
        y = x * [-1, 1] if mir else x
        if not k.get("ankle"):
            far = np.abs(y[:, 1] - low - stitch) if stitch else far
        if side_stripe:
            w_ = F if piece.startswith("front") else B; edge = q.side_of[piece](y[:, 1]); col = np.where(edge - y[:, 0] < side_stripe, 1.0, col)
        if piece.startswith("front"):
            if slant:
                e = mouth(y); far = both_ways(far, e, e - .005); up += .0011 * step(.012, .0, np.abs(e)) * (y[:, 0] < sx - .038 * S + (R - y[:, 1]) * .32) * (y[:, 1] > R - .155 * S)
            if fly and piece == "front_l":
                far = both_ways(far, fly_(y)); up += .0009 * (y[:, 0] < .032) * step(R - .155, R - .125, y[:, 1])
        elif welts:
            e, h = welt(y); far = both_ways(far, e); up += h
        if crease:  # pressed with the iron: a sharp ridge down the middle
            xc = (F if piece.startswith("front") else B)["x_c"]; e = np.abs(y[:, 0] - xc); up += .0030 * np.exp(-e / .0035) * step(R - .02, R - .14, y[:, 1])
        return far, up, col
    sides = {}
    for piece, w_ in (("front_l", F), ("front_r", F), ("back_l", B), ("back_r", B)):
        l = w_["side"]; o = np.argsort(l[:, 1]); sides[piece] = lambda h, l=l, o=o: np.interp(h, l[o, 1], l[o, 0])
    q.side_of = sides; q.dress(turn=turn, marks=marks); return finished(name, q, "bottom", look, parts=[sw.buttons(q, [I["yw"] + I["high"] / 2], .0, .0075, 1)] if button else ())


def jeans_base(name, sex, look, cloth="denim", yoke=True, **k):
    d, q, I = trousers_cut(name, sex, cloth, **k); S = d.S; F, B = I["front"], I["back"]; R, low = F["R"], F["low"]; top_f, top_b = F["top"], B["top"]
    side_x = top_f[0, 0]; scoop = line_to([(side_x - .105 * S, R + .01), (side_x - .098 * S, R - .025), (side_x - .080 * S, R - .048), (side_x - .050 * S, R - .062), (side_x + .06, R - .072)]); fly = line_to([(.038, R + .01), (.038, R - .095), (.030, R - .122), (.006, R - .142)]); coin = line_to([(side_x - .088 * S, R - .030), (side_x - .02, R - .030)])
    yk = line_to([(-.05, R - .040), (B["w"] + .05, R - .032)]); c = (top_b[0, 0] + top_b[1, 0]) / 2 + .004; t = R - .078; w_ = .066 * S; pocket_ = patch([(c - w_, t), (c - w_ * .90, t - .115 * S), (c, t - .142 * S), (c + w_ * .90, t - .115 * S), (c + w_, t)], .0016, .0035); belt = np.array([0, .235, .40]) * I["band"]
    def marks(piece, x):
        far = np.full(len(x), .05); up = np.zeros(len(x)); mir = piece in ("front_r", "back_l")
        if piece == "band":
            far = both_ways(x[:, 1] - .004, I["high"] - .004 - x[:, 1]); loop = np.min([np.abs(np.abs(x[:, 0]) - b) for b in belt], axis=0); far = np.where(loop < .007, np.abs(loop - .0035), far); up += .0022 * step(.0068, .0055, loop); return far, up
        y = x * [-1, 1] if mir else x; far = np.abs(y[:, 1] - low - .013)
        if piece.startswith("front"):
            e = scoop(y); far = both_ways(far, e, e - .006); up -= .0012 * step(.004, .0, e) * 0; under = pt.inside(np.array([(side_x - .105 * S, R + .02), (side_x - .098 * S, R - .025), (side_x - .080 * S, R - .048), (side_x - .050 * S, R - .062), (side_x + .08, R - .074), (side_x + .08, R + .02)]), y); up -= .0014 * under
            if piece == "front_r":
                far = np.where(under & (y[:, 0] > side_x - .082 * S), np.minimum(far, coin(y)), far)
            else:
                e = fly(y); far = both_ways(far, e, e - .006); up += .0010 * (y[:, 0] < .036) * step(R - .145, R - .12, y[:, 1])
        else:
            if yoke:
                e = yk(y); far = both_ways(far, e, e - .006)
            e, h = pocket_(y); far = both_ways(far, e); up += h
        return far, up
    q.dress(turn=.010, marks=marks); return finished(name, q, "bottom", look, parts=[sw.buttons(q, [I["yw"] + .019], .0, .0085, 1, 1.0)])


@garment("bottom")
def jeans(name):
    return jeans_base(name, "m", dict(name="Jeans reto", colour="#41597c", tint2="#9a7440", weave=DENIM, rough=.80, fuzz=.2, worn=1))


@garment("bottom")
def jeans_slim(name):
    return jeans_base(name, "f", dict(name="Jeans justo", colour="#2c3a55", tint2="#8a6a3c", weave=DENIM, rough=.78, fuzz=.2, worn=.7), cloth=dict(bend=.12, soft=.7, mu=.45, gap=.0034), ease=.005, knee=.345, hem=.285, waist_ease=.012, crotch=.012, long=-.015)


@garment("bottom")
def trousers(name):
    return trousers_base(name, "m", dict(name="Calça social", colour="#2a2f3d", tint2="#2a2f3d", weave=WOOL, rough=.85, fuzz=.3), crease=True, ease=.075, knee=.455, hem=.400, stitch=0)


@garment("bottom")
def trousers_wide(name):
    return trousers_base(name, "f", dict(name="Pantalona", colour="#7c6a58", tint2="#7c6a58", weave=WOVEN, rough=.74, fuzz=.2), cloth=dict(bend=.05, soft=.65, mu=.30, gap=.0034), welts=False, ease=.075, knee=.560, hem=.640, waist_y=.105, waist_ease=.015, long=-.016, button=False, loops_=False)


@garment("bottom")
def joggers(name):
    return trousers_base(name, "m", dict(name="Calça de moletom", colour="#474c55", tint2="#d5d7da", weave=FLEECE, rough=.88, fuzz=.55), cloth="fleece", fly=False, welts=False, loops_=False, knit_bands=True, button=False, ease=.13, knee=.440, hem=.350, tight=.97, band_high=.045, ankle=(.250, .055), long=.02)


@garment("bottom")
def leggings(name):
    return trousers_base(name, "f", dict(name="Legging", colour="#1b1c22", tint2="#1b1c22", weave="tricot", rough=.80, fuzz=.08), cloth=dict(bend=.02, soft=.35, mu=.6, gap=.0022), fly=False, welts=False, slant=False, loops_=False, button=False, ease=-.045, knee=.315, hem=.215, waist_y=.115, waist_ease=-.03, tight=.95, band_high=.060, crotch=.002, long=-.045, stitch=.012)


@garment("bottom")
def shorts(name):
    return trousers_base(name, "m", dict(name="Bermuda", colour="#8a7a5e", tint2="#8a7a5e", weave=WOVEN, rough=.80, fuzz=.2), cloth=dict(bend=.14, soft=.8, mu=.35, gap=.0036), ease=.085, knee=.50, hem=.560, short=-.230, crotch=.014, stitch=.025)


@garment("bottom")
def shorts_sport(name):
    return trousers_base(name, "m", dict(name="Calção esportivo", colour="#1c2433", tint2="#e9e9e6", weave="mesh", rough=.78, fuzz=.10), cloth="sport", fly=False, welts=False, slant=False, loops_=False, knit_bands=True, button=False, ease=.13, knee=.60, hem=.640, short=-.170, crotch=.048, tight=.96, stitch=.016, side_stripe=.016)


def skirt_base(name, look, long, hem, cloth, waist_y=.105, gather=1.0, hip=None, arc=0.0, band_high=.034, apart=1.0, pleats=None, stitch=.018, slit=False, **kw):
    """A front, a back and a waistband. gather: how much more cloth than waist; pleats(x, y) -> how far they stand out."""
    d = dummy("f"); m = pt.measures(d.ref); J, S = d.J, d.S; c = specs.skirt(name, m, band_high); waist_y, W, hip, long, hem = c["waist_y"], c["waist"], c["hip"], c["long"], c["sweep"]; y = J["pelvis"][1] + waist_y * S; P, seams = pt.skirt(m, y, long, W * gather, hem, hip=hip, arc=arc); b_, s2 = pt.ring(m, "band", W, band_high, y, (P[0], "top"), (P[1], "top"), below=False); wy = waist_y
    def pins(s):
        on = np.zeros(len(s.p)); on[np.unique(s.t[s.piece == 2])] = .05; h = s.d.J["pelvis"][1] + wy * s.d.S; home = s.p.copy(); home[:, 1] = np.clip(home[:, 1], h, h + band_high * s.d.S / d.S); return on, home
    q = sewn.Worn(d, P + [b_], seams + s2, sewn.CLOTH[cloth] if isinstance(cloth, str) else cloth, "bottom", stiff={"band": .5}, pins=pins, weights=lambda q, W, names: sw.hips(q, W, names, apart=apart), soft=10)
    def marks(piece, x):
        far = np.full(len(x), .05); up = np.zeros(len(x))
        if piece == "band":
            return both_ways(x[:, 1] - .003, band_high - .003 - x[:, 1]), up
        far = np.abs(P[0].low_line(x) - stitch) if stitch else far
        if pleats is not None:
            up = pleats(x[:, 0], x[:, 1])
        return far, up
    low = P[0].edges["hem"]; P[0].low_line = lambda x: x[:, 1] - np.interp(x[:, 0], low[:, 0], low[:, 1]); q.bare_ = .035; q.dress(turn=.010, marks=marks); return finished(name, q, "bottom", look, cover=.055, fits=("f", "g"), **kw)


@garment("bottom")
def skirt_pencil(name):
    return skirt_base(name, dict(name="Saia lápis", colour="#2b2d36", tint2="#2b2d36", weave=WOOL, rough=.84, fuzz=.3), .56, .930, "wool", hip=.045, stitch=.030)


@garment("bottom")
def skirt_flared(name):
    return skirt_base(name, dict(name="Saia rodada", colour="#c27a3e", tint2="#f0dfc0", weave=WOVEN, rough=.72, fuzz=.15, pattern="flowers"), .46, 1.70, "poplin", gather=1.05, arc=.085, apart=.5, target=7600)


@garment("bottom")
def skirt_midi(name):
    fold = lambda x, y: .0020 * np.abs(((x / .024) % 1) - .5) * 2 * step(.0, -.06, y)
    return skirt_base(name, dict(name="Saia midi plissada", colour="#4f6b5a", tint2="#4f6b5a", weave=SATIN, rough=.62, fuzz=.1), .72, 1.75, "satin", gather=1.10, arc=.070, apart=.5, pleats=fold, target=8200)


# ---- whole
def dress_base(name, look, neck_, long, hem, cloth, ease=.06, sleeve=.17, over=.06, end=.05, drop=.0, scye=0.0, gather=1.0, hip=None, arc=0.0, waist_y=.120, waist=.024, v=False, apart=1.0, bust=.008, stitch=.018, back_line=False, band=0.0, **kw):
    """A bodice to the waist and a skirt sewn to it."""
    d = dummy("f"); m = pt.measures(d.ref); J, S = d.J, d.S; c = specs.dress(name, m); ease, waist_y, drop, scye, over, end, sleeve, long, hem = c["ease"], c["waist_y"], c["drop"], c["scye"], c.get("over", over), c.get("end", end), c.get("sleeve", sleeve), c["long"], c["sweep"]; neck_ = (c["half_neck"], *neck_[1:])
    B, seams = pt.bodice(m, ease, waist_y, neck=neck_, drop=drop, scye=scye, waist=0.0, v=v, bust=bust, slope=c["slope"]); at = B["at"]; y = at["y0"]; W = c["waist"]; take = (at["low"] * 4 - W) / 4  # drawn in at the sides, as a dart would
    for k in ("front", "back"):
        E = B[k].edges; bend = lambda l: np.stack([l[:, 0] - np.sign(l[:, 0]) * take * np.clip(1 - l[:, 1] / at["yu"], 0, 1) ** 1.15, l[:, 1]], 1); E["side_a"], E["side_b"] = bend(E["side_a"]), bend(E["side_b"]); E["hem"] = np.array([E["side_b"][-1], [0, 0], E["side_a"][0]])
    P = [B["front"], B["back"]]; a2 = dict(L=0)
    if sleeve:
        sl, s2, a2 = pt.sleeves(m, B, m.bicep + over, sleeve * S, m.bicep + end); P += sl; seams = seams + s2
    K, s3 = pt.skirt(m, y, long, W * gather, hem, hip=c["hip"], arc=arc); P += K; seams = seams + s3 + [(("skirt_f", "top"), ("front", "hem")), (("skirt_b", "top"), ("back", "hem"))]
    q = sewn.Worn(d, P, seams, sewn.CLOTH[cloth] if isinstance(cloth, str) else cloth, "full", weights=lambda q, W, names: sw.hips(q, W, names, apart=apart), soft=8); low = K[0].edges["hem"]; edge_f, edge_b = line_to(B["front"].edges["neck"]), line_to(B["back"].edges["neck"])
    def marks(piece, x):
        far = np.full(len(x), .05); up = np.zeros(len(x))
        if piece in ("front", "back"):
            far = np.abs((edge_f if piece == "front" else edge_b)(x) - .010)
        elif piece.startswith("sleeve"):
            far = np.abs(x[:, 1] + a2["L"] - .018)
        else:
            far = np.abs(x[:, 1] - np.interp(x[:, 0], low[:, 0], low[:, 1]) - stitch)
        if back_line and piece in ("back", "skirt_b"):
            far = both_ways(far, x[:, 0])
        return far, up
    q.bare_ = .035; q.dress(turn=.008, marks=marks); return finished(name, q, "full", look, **dict(dict(target=9400, cover=.055, fits=("f", "g")), **kw))


@garment("full")
def dress_summer(name):
    return dress_base(name, dict(name="Vestido de verão", colour="#d9a441", tint2="#fff3d6", weave=WOVEN, rough=.72, fuzz=.15, pattern="flowers"), (.090, .098, .035), .495, 1.70, "poplin", ease=.055, sleeve=.165, over=.075, end=.070, gather=1.28, arc=.050, apart=.5)


@garment("full")
def dress_long(name):
    return dress_base(name, dict(name="Vestido longo", colour="#7a2f3f", tint2="#7a2f3f", weave=SATIN, rough=.74, fuzz=.15), (.086, .100, .050), .92, 1.80, "lined", ease=.052, sleeve=0, drop=-.014, scye=-.022, waist=.030, gather=1.18, arc=.045, apart=.5, v=True)


@garment("full")
def dress_office(name):
    return dress_base(name, dict(name="Vestido tubinho", colour="#26354f", tint2="#26354f", weave=WOOL, rough=.80, fuzz=.25), (.098, .085, .020), .565, .975, dict(bend=.10, soft=.7, mu=.4, gap=.0040), ease=.055, sleeve=.200, over=.050, end=.040, hip=.045, back_line=True, stitch=.030)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for k in sys.argv[1:]:
            t = time.time(); G[k][1](k); print(k, "%.0f s" % (time.time() - t), flush=True)
    else:
        for r in (0, 8, 6, 14):
            sw.other(r)
        todo, run = list(G), []
        while todo or run:
            while todo and len(run) < 4:
                k = todo.pop(0); run.append((k, subprocess.Popen([sys.executable, __file__, k], env=dict(os.environ, NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1"))))
            for k, p in list(run):
                if p.poll() is not None:
                    run.remove((k, p))
                    if p.returncode:
                        print("FAILED", k, flush=True)
            time.sleep(.3)
