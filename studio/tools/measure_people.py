"""Measures the sixteen bodies the way real people are measured and says where each one stands among them.

Adults: ANSUR II, 4,082 men and 1,986 women (Gordon et al. 2014; csv files from the Penn State Open Design Lab). Children: Snyder et al. 1977 (UM-HSRI), means and
standard deviations by age. Joint to joint lengths: de Leva 1996. Usage: python3 measure_people.py [person ...]   A line with ! lies outside the 2nd to 98th percentile of people of that height."""
import json
import os
import sys

import numpy as np
from scipy.spatial import ConvexHull

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "generator"))
import compose  # noqa: E402
import drape  # noqa: E402
import pack  # noqa: E402

REAL = os.environ.get("REAL", "/home/user/cache/real")
h, C = pack.read(os.path.join(compose.LIB, "core.people")) if hasattr(compose, "LIB") else compose.read("library/core"); N = h["bone_names"]; I = {n: i for i, n in enumerate(N)}; B = h["body_points"]; Q = C["body_quads"].astype(int)
DOM = np.take_along_axis(C["bones"], C["shares"].argmax(1)[:, None], 1)[:, 0].astype(int)
TRUNK = {I[n] for n in ("pelvis", "spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r", "neck", "thigh_l", "thigh_r")}
T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])


def cut(p, at, normal, bones):
    """Girth as a tape gives it: the hull of the cut."""
    ok = np.isin(DOM[:B], list(bones)); t = T[ok[T].all(1)]; s = (p - at) @ normal; out = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        i, j = t[:, a], t[:, b]; m = (s[i] > 0) != (s[j] > 0); i, j = i[m], j[m]; k = (s[i] / (s[i] - s[j]))[:, None]; out.append(p[i] * (1 - k) + p[j] * k)
    x = np.concatenate(out)
    if len(x) < 6:
        return np.nan, x
    u = np.cross(normal, [0.3, .1, .9]); u /= np.linalg.norm(u); v = np.cross(normal, u); q = np.stack([x @ u, x @ v], 1); H = q[ConvexHull(q).vertices]; return np.linalg.norm(H - np.roll(H, 1, 0), axis=1).sum(), x


def body(a):
    b = compose.Body(a); p = b.p[:B]; J = b.joints; ref = a["body"]; up = np.array([0, 1.0, 0]); m = {}; j = lambda n: J[I[n]]
    W = np.zeros((b.count, 53)); np.put_along_axis(W, C["bones"][:b.count].astype(int), C["shares"][:b.count] / C["shares"][:b.count].sum(1, keepdims=True), 1)
    # the lines above are for arms that hang
    M = drape.matrices(ref, 1.0); s = drape.bent(b.p[:b.count], W, M)
    floor = p[:, 1].min(); scan = b.p[B:b.count]; m["stature"] = max(scan[:, 1].max(), p[:, 1].max()) - floor; S = m["stature"]
    g = lambda y, bones=TRUNK: cut(p, np.array([0, y, 0]), up, bones)[0]; ys = lambda lo, hi: np.arange(lo, hi, .006)
    chest = [g(y) for y in ys(j("spine_03")[1] - .02 * S, j("upperarm_l")[1] - .055 * S)]; m["chestcircumference"] = np.nanmax(chest)
    pel = j("pelvis")[1]; m["waistcircumference"] = g(.602 * S + floor); m["buttockcircumference"] = np.nanmax([g(y) for y in ys(pel - .07 * S, pel + .03 * S)]); m["narrowest waist"] = np.nanmin([g(y) for y in ys(pel + .02 * S, j("spine_03")[1])])
    mid = p[(np.abs(p[:, 0]) < .012) & (p[:, 1] < pel) & (p[:, 1] > pel - .14 * S)]; m["crotchheight"] = mid[:, 1].min() - floor if len(mid) else np.nan
    leg = {I["thigh_l"], I["calf_l"]}; k, a_ = j("calf_l"), j("foot_l"); t_ = j("thigh_l"); w = (k - t_) / np.linalg.norm(k - t_); m["thighcircumference"] = np.nanmax([cut(p, t_ + w * d * S, w, leg)[0] for d in (.055, .065, .075)]); u = (a_ - k) / np.linalg.norm(a_ - k); L = np.linalg.norm(a_ - k)
    m["calfcircumference"] = np.nanmax([cut(p, k + u * L * f, u, {I["calf_l"]})[0] for f in np.arange(.15, .5, .03)]); m["anklecircumference"] = np.nanmin([cut(p, k + u * L * f, u, {I["calf_l"], I["foot_l"]})[0] for f in np.arange(.75, .95, .03)])
    A, E, H = j("upperarm_l"), j("forearm_l"), j("hand_l"); w = (E - A) / np.linalg.norm(E - A); u = (H - E) / np.linalg.norm(H - E); arm = {I["upperarm_l"], I["forearm_l"]}; l1, l2 = np.linalg.norm(E - A), np.linalg.norm(H - E)
    m["biceps, hanging"] = np.nanmax([cut(p, A + w * l1 * f, w, arm)[0] for f in (.5, .6, .7)]); m["forearmcircumferenceflexed"] = np.nanmax([cut(p, E + u * l2 * f, u, {I["forearm_l"]})[0] for f in (.12, .2, .28, .36)]); m["wristcircumference"] = np.nanmin([cut(p, E + u * l2 * f, u, {I["forearm_l"], I["hand_l"]})[0] for f in (.88, .93, .98)])
    nk = j("neck"); hd = j("head"); w = (hd - nk) / np.linalg.norm(hd - nk); m["neckcircumference"] = np.nanmin([cut(p, nk + (hd - nk) * f, w, {I["neck"], I["head"], I["spine_03"]})[0] for f in (.3, .5, .7)])
    hand = p[np.isin(DOM[:B], [I[f"middle_0{k}_l"] for k in (1, 2, 3)])]; m["handlength"] = max((hand - H) @ u) + .004; pal = p[np.isin(DOM[:B], [I["hand_l"]])]; del pal
    foot = p[np.isin(DOM[:B], [I["foot_l"], I["toe_l"]])]; f2 = foot[:, [0, 2]]; far = np.linalg.norm(f2[:, None] - f2[None], axis=2); i0, i1 = np.unravel_index(far.argmax(), far.shape); m["footlength"] = far.max(); ax = f2[i1] - f2[i0]; ax /= np.linalg.norm(ax); ac = f2 @ np.array([-ax[1], ax[0]]); m["footbreadthhorizontal"] = np.ptp(ac)
    s_ = s[:B]; d = np.isin(DOM[:B], [I["upperarm_l"], I["upperarm_r"], I["clavicle_l"], I["clavicle_r"]]) & (s_[:, 1] > np.percentile(s_[:, 1], 50)); at_ = lambda n: M[0][I[n]] @ j(n) + M[1][I[n]]; top = at_("upperarm_l")[1]; d &= s_[:, 1] > top - .10 * S; m["bideltoidbreadth"] = np.ptp(s_[d, 0])
    m["joint: shoulders apart"] = abs(at_("upperarm_l")[0] - at_("upperarm_r")[0]); m["joint: upper arm"], m["joint: forearm"] = l1, l2; m["joint: thigh"], m["joint: shank"] = np.linalg.norm(k - t_), L
    # head, in the face scan's own centimetres
    own = C["own"][B:b.count]; head = scan; hy = own[:, 1]; eye = np.array([3.095, 3.62, 8.1]); near = lambda x, y, z: head[np.linalg.norm(own - np.array([x, y, z]), axis=1).argmin()]
    sk = C["scan_skin"][:len(own)] > 0; front = sk & (np.abs(own[:, 0]) < .25) & (own[:, 2] > 6); chin = head[front & (hy < -5.5) & (hy > -9)]; sel = head[front & (np.abs(hy - 3.9) < .35)]; m["mentonsellionlength"] = np.linalg.norm(sel.mean(0) - chin[chin[:, 1].argmin()])
    noear = sk & (np.abs(own[:, 0]) < 9.5) & ~((np.abs(own[:, 0]) > 6.9) & (own[:, 2] < 3.4) & (hy < 6) & (hy > -4)); m["headbreadth"] = np.ptp(head[noear & (hy > 5.5)][:, 0]); m["headlength"] = np.ptp(head[sk & (hy > 4.5)][:, 2]); z = sk & (hy > -1.5) & (hy < 2.5) & (own[:, 2] > 4); m["bizygomaticbreadth"] = np.ptp(head[z][:, 0])
    ring = head[sk & (np.abs(hy - 6.6) < .5)][:, [0, 2]]; H_ = ring[ConvexHull(ring).vertices]; m["headcircumference"] = np.linalg.norm(H_ - np.roll(H_, 1, 0), axis=1).sum(); m["interpupillarybreadth"] = 2 * 3.095e-2 * b.scale * (100 if b.scale < .5 else 1)
    a0, b0, c0 = (p[T[:, i]] for i in range(3)); m["weightkg"] = abs(np.einsum("ij,ij->i", a0, np.cross(b0, c0)).sum() / 6) * 1010; return m


def table(sex):
    import csv
    rows = list(csv.reader(open(os.path.join(REAL, f"ansur_{sex}.csv"), encoding="latin1"))); k = [x.lower() for x in rows[0]]; X = {n: np.array([float(r[i]) for r in rows[1:]]) for i, n in enumerate(k) if rows[1][i].replace(".", "").isdigit()}; return X


# what is not in ANSUR: joints from de Leva 1996 as shares of the height (man 1.741 m, woman 1.735 m)
LEVA = {"m": {"joint: upper arm": .1618, "joint: forearm": .1545, "joint: thigh": .2425, "joint: shank": .2493}, "f": {"joint: upper arm": .1586, "joint: forearm": .1523, "joint: thigh": .2124 + .03, "joint: shank": .2492}}


def main(ids):
    cast = json.load(open(os.path.join(HERE, "..", "..", "people", "library", "cast.json")))["cast"]; tab = {s: table(s) for s in "mf"}; out = {}; rows_ = {}
    for i in ids or range(16):
        c = cast[i]; m = body(c["appearance"]); out[i] = {k: float(v) for k, v in m.items()}; S = m["stature"]; print(f"== {i} {c['sex']} {c['age']}  {S * 100:.1f} cm  {m['weightkg']:.0f} kg  BMI {m['weightkg'] / S ** 2:.1f}"); line = []
        for k, v in m.items():
            if k == "stature":
                continue
            if c["age"] == "child":
                line.append(f"  {k} {v * 100:.1f} ({v / S * 100:.1f}%)"); continue
            X = tab[c["sex"]]
            if k in X:
                x = X[k] / (100 if k == "interpupillarybreadth" else 10); one = np.ones(len(x)); A_ = np.stack([one, X["stature"] / 10] + ([X["weightkg"] / 10] if k != "weightkg" else []), 1); c_ = np.linalg.lstsq(A_, x, rcond=None)[0]; res = x - A_ @ c_
                val = v * (1 if k == "weightkg" else 100); want = float(np.array([1, S * 100, m["weightkg"]][:len(c_)]) @ c_); pc = (res < val - want).mean() * 100; line.append(f"{'!' if pc < 2 or pc > 98 else ' '} {k} {val:.1f}  real {want:.1f} ± {res.std():.1f}  p{pc:.0f}"); rows_.setdefault(k, {})[i] = val / want
            elif k in LEVA[c["sex"]]:
                want = LEVA[c["sex"]][k] * S * 100; rows_.setdefault(k, {})[i] = v * 100 / want; line.append(f"{'!' if abs(v * 100 / want - 1) > .06 else ' '} {k} {v * 100:.1f}  real {want:.1f}")
            else:
                line.append(f"  {k} {v * 100:.1f}")
        print("\n".join(line))
    print("\nours : real, for people of that height and weight\n" + " " * 28 + "".join(f"{i:6d}" for i in next(iter(rows_.values()), {})))
    for k, r_ in rows_.items():
        print(f"{k:28s}" + "".join(f"{v:6.2f}" for v in r_.values()) + f"   mean {np.mean(list(r_.values())):.2f}")
    json.dump(out, open(os.path.join(REAL, "ours.json"), "w"), indent=1)


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]])
