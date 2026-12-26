"""Finished measures of real garments, in centimetres, for the size the measuring body wears: men M (chest 97-102), women S (bust 86-90).

Read from makers' specification sheets (how each place is measured is written there): QVC garment specs A574225, A590715, A487649, A518574, A602304 (men's T-shirts), A626617
(sweatshirt), A521216 (hoodie), A626615 (sweater), A519200 (shirt jacket), A378623, A703387 (women's T-shirts), A367689 (blouse), A341989 (women's shirt), A260924, A397483 (women's
blazers), a men's single-breasted overcoat 40R, A703501, A721748 (women's jeans); Gildan 5000 and 2400; Bonobos and Ben Sherman 40R (suit jackets). Between makers a size differs by 3-5 cm; the table keeps inside that.

chest: round, 2.5 cm under the armhole; shoulder: from seam to seam; length: from the high point of the shoulder to the hem; armhole: straight; bicep, opening: round the sleeve, at its
top and its end; sleeve: from the seam at the shoulder (none: to the wrist bone); bottom, waist: round the hem, the waist; cuff: round a knitted or buttoned cuff; neck: width from seam to seam."""
REAL = dict(
    tee=dict(chest=106, shoulder=46, length=69, armhole=23, bicep=38, opening=36, sleeve=22, bottom=104, neck=18.5),
    tee_long=dict(chest=106, shoulder=46, length=70, armhole=23, bicep=37, opening=21, bottom=104, neck=18.5),
    tee_wide=dict(chest=122, shoulder=54, length=73, armhole=26, bicep=45, opening=42, sleeve=22, bottom=120, neck=19),
    jersey=dict(chest=110, shoulder=47, length=72, armhole=24, bicep=40, opening=37, sleeve=22.5, bottom=110, neck=18),
    sweater=dict(chest=110, shoulder=45, length=67, armhole=24, bicep=39.5, opening=26, cuff=19, bottom=97, neck=18.5),
    hoodie=dict(chest=118, shoulder=50, length=70, armhole=25, bicep=45, opening=28, cuff=21, bottom=104, neck=18.5),
    track_jacket=dict(chest=114, shoulder=47, length=68, armhole=24.5, bicep=42, opening=27, cuff=20, bottom=102, neck=16),
    denim_jacket=dict(chest=114, shoulder=47, length=63, armhole=24.5, bicep=42, opening=30, cuff=25, bottom=102, neck=16),
    shirt=dict(chest=112, shoulder=47.5, length=73, armhole=24, bicep=41, cuff=24.5, bottom=112, neck=15.5),
    shirt_short=dict(chest=112, shoulder=47.5, length=71, armhole=24, bicep=41, opening=38, sleeve=23, bottom=112, neck=15.5),
    polo=dict(chest=107, shoulder=46, length=70, armhole=23, bicep=38, opening=35, sleeve=22, bottom=107, neck=15.5),
    tee_fitted=dict(chest=89, shoulder=36, length=61, armhole=19.5, bicep=30, opening=29, sleeve=15, waist=82, bottom=92, neck=17),
    blouse=dict(chest=97, shoulder=38, length=64, armhole=20, bicep=35, opening=31, cuff=23, waist=94, bottom=101, neck=17.5),
    shirt_fitted=dict(chest=96, shoulder=37.5, length=66, armhole=19.5, bicep=33.5, cuff=21.5, waist=89, bottom=101, neck=14.5),
    tank=dict(chest=86, length=60, waist=80, bottom=91),
    blazer=dict(chest=109, shoulder=46, length=75, armhole=24.5, bicep=39, opening=28, waist=98, bottom=110, neck=17),
    blazer_fitted=dict(chest=98, shoulder=38.5, length=66, armhole=21.5, bicep=35, opening=25.5, waist=87, bottom=107, neck=16.5),
    coat=dict(chest=118, shoulder=48, length=106, armhole=26, bicep=44, opening=32, waist=114, bottom=124, neck=17))


"""waist: round the upper edge of the band; hip: 17.5 cm below it; rises: from the crotch seam to the upper edge of the band; thigh: 2.5 cm below the crotch; knee: 33 cm below it.
Women's from QVC A703501 and A721748, size 2-4; men's: a straight 32; wide: QVC A690648 and A691383, XS; joggers: Wonderlooper, M, knee and cuff as in QVC A642653; shorts: Bonobos chino
short 32; sports shorts: Nike mesh short, M (its deep rise goes with a crotch that hangs)."""
TROUSERS = dict(
    jeans=dict(waist=84, hip=104, thigh=60, knee=44, opening=40, front_rise=27, back_rise=37),
    trousers=dict(waist=84, hip=104, thigh=60, knee=44, opening=38, front_rise=27, back_rise=37),
    jeans_slim=dict(waist=71, hip=91.5, thigh=53, knee=35, opening=28, front_rise=28, back_rise=38),
    trousers_wide=dict(waist=71, hip=98, thigh=66, knee=59, opening=62, front_rise=29, back_rise=39.5),
    joggers=dict(waist=78, hip=105, thigh=63, knee=47, opening=33, front_rise=30, back_rise=40),
    shorts=dict(waist=84, hip=106, thigh=62, opening=56, front_rise=27, back_rise=37),
    shorts_sport=dict(waist=78, hip=110, thigh=68, opening=61, front_rise=33, back_rise=43))

"""Skirts. waist: upper edge of the band; hip: 19.5 cm below it; sweep: round the hem; length: from the upper edge of the band. QVC A344330 (pencil, 2), A644534 (flared)."""
SKIRTS = dict(
    skirt_pencil=dict(waist=71, hip=92, sweep=92, length=62),
    skirt_flared=dict(waist=71, sweep=170, length=54),
    skirt_midi=dict(waist=71, sweep=215, length=78))

"""Dresses. bust: round, 2.5 cm under the armhole; shoulder: seam to seam; down: from the high point of the shoulder to the waist seam; skirt: from the waist seam to the hem. QVC A310064, size 0-2."""
DRESSES = dict(
    dress_summer=dict(bust=92, shoulder=37, armhole=19, bicep=33, opening=33, sleeve=16, waist=76, down=40.5, skirt=52, sweep=170, neck=18),
    dress_office=dict(bust=92, shoulder=37.5, armhole=19, bicep=32.5, opening=31, sleeve=20, waist=78, down=40.5, hip=96, skirt=57, sweep=96, neck=19),
    dress_long=dict(bust=90, shoulder=31, armhole=17.2, waist=76, down=40.5, skirt=92, sweep=185, neck=17.5))


def cut(name, m, high=0.0):
    """What the pattern functions ask for, from the finished measures and the body `m` they are cut for. high: height of a sewn-on band below."""
    s = {k: v / 100 for k, v in REAL[name].items()}; S, J = m.S, m.J; nw = s.get("neck", 0) / 2 or None; out = dict(ease=s["chest"] - m.chest); C = s["chest"] / 4
    top = m.top(nw or .080 * S) + .006; out["hem"] = (top - s["length"] + high - J["pelvis"][1]) / S; out["flare"] = s["bottom"] / 4 - C
    if nw:
        out["half_neck"] = nw / S
    if "waist" in s:
        out["waist"] = (s["chest"] - s["waist"]) / 4
    if "shoulder" in s:
        sx = s["shoulder"] / 2; out["drop"] = (sx - m.tip[0]) / S; out["slope"] = (.051 if s["chest"] > 1.0 else .040) / (sx - nw); out["scye"] = (s["armhole"] ** 2 - (C - sx) ** 2) ** .5 / S - .178; out["over"] = s["bicep"] - m.bicep
    if "sleeve" in s:
        out["sleeve"] = s["sleeve"] / S; out["end"] = s["opening"] - m.bicep
    elif "bicep" in s:
        out["reach"] = m.l1 + m.l2 - (s["shoulder"] / 2 - m.tip[0]) + (.066 if s["chest"] > 1.0 else .050)  # over the shoulder's ball and the elbow, to the root of the hand
        if "opening" in s:
            out["end"] = s["opening"] - m.wrist
    if "cuff" in s:
        out["cuff_ring"] = s["cuff"] - m.wrist
    out["bottom"] = s["bottom"]; return out


def dress(name, m):
    """The same for a dress: what bodice, sleeves and skirt are drawn with."""
    s = {k: v / 100 for k, v in DRESSES[name].items()}; S, J = m.S, m.J; nw, sx, C = s["neck"] / 2, s["shoulder"] / 2, s["bust"] / 4; out = dict(ease=s["bust"] - m.chest, half_neck=nw / S, waist_y=(m.top(nw) + .006 - s["down"] - J["pelvis"][1]) / S)
    out.update(drop=(sx - m.tip[0]) / S, slope=.040 / (sx - nw), scye=(s["armhole"] ** 2 - (C - sx) ** 2) ** .5 / S - .178, waist=s["waist"], long=s["skirt"], sweep=s["sweep"], hip=s.get("hip"))
    if "sleeve" in s:
        out.update(sleeve=s["sleeve"] / S, over=s["bicep"] - m.bicep, end=s["opening"] - m.bicep)
    return out


def skirt(name, m, band):
    """Where a skirt sits (its band lies where the body is as wide) and how it is drawn."""
    import numpy as np
    s = {k: v / 100 for k, v in SKIRTS[name].items()}; y = np.linspace(m.y_hip, m.y_waist, 200); g = np.array([m.girth(v) for v in y]); top = float(y[np.flatnonzero(g > s["waist"] - .012)[-1]]) if (g > s["waist"] - .012).any() else m.y_waist
    return dict(waist_y=(top - band - m.J["pelvis"][1]) / m.S, waist=s["waist"] + .010, hip=s.get("hip"), long=s["length"] - band, sweep=s["sweep"])
