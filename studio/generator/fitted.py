"""fitted.py [garment ...] : the cut that shows a figure. What a pattern takes out of a tube at its side seams and darts is taken out here of the cloth that has already fallen.

The trunk of a garment is looked at as a radius by height and direction. Its slow part goes to where a garment of that kind lies: the body's outline, bridged over its hollows, and the ease of the
kind. Its folds stay, shallower where the cloth is taken in. Cloth taken out is taken out of the picture too: the flat pieces grow narrower there, and prints and weave keep their size. Garments that
men and children share keep one picture, so they are taken in no further than cloth gives. Joints never move, nor sleeves, collars and what lies on a leg.
May run again after a body has changed: then only the place of the cloth is worked out anew."""
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

import compose
import pack
import paths

ARM = [9, 10, *range(12, 26), *range(28, 40), *range(45, 53)]  # arms, hands, fingers
# ease, metres off the outline of the body: at the bust, the waist, the hips; how much of its folds stays at the waist; whether only women wear it
KIND = dict(
    tee_fitted=(.002, .006, .005, .12, True), tank=(.002, .006, .006, .15, True), blouse=(.007, .018, .014, .30, True), shirt_fitted=(.005, .012, .012, .22, True),
    blazer_fitted=(.013, .017, .020, .22, True), dress_office=(.004, .006, .008, .20, True), dress_summer=(.004, .006, .010, .25, True), dress_long=(.004, .006, .010, .20, True),
    tee_long=(.005, .013, .010, .35, False), tee=(.007, .020, .016, .60, False), sweater=(.010, .024, .018, .60, False), track_jacket=(.013, .024, .018, .50, False),
    denim_jacket=(.014, .022, .016, .45, False), hoodie=(.018, .032, .020, .70, False), shirt=(.010, .024, .018, .55, False), shirt_short=(.010, .026, .020, .60, False),
    polo=(.007, .021, .017, .55, False), jersey=(.010, .026, .020, .65, False), coat=(.022, .026, .030, .50, False))
BINS = 96


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def outline(b, ys, z0):
    """The trunk as a tape goes round it: radius by height and direction."""
    c = b.c; n = b.b; P = b.p[:n]; W = c["shares"][:n] / 65535; arm = np.where(np.isin(c["bones"][:n], ARM + [5, 6]), W, 0).sum(1); arm = np.where(np.abs(P[:, 0]) < .10, 0, arm); P = P[arm < .45]; R = np.zeros((len(ys), BINS)); th = (np.arange(BINS) + .5) / BINS * 2 * np.pi - np.pi
    for i, y in enumerate(ys):
        q = P[np.abs(P[:, 1] - y) < .010][:, [0, 2]] - [0, z0]
        if len(q) < 12:
            continue
        h = q[ConvexHull(q).vertices]; k = np.stack([h, np.roll(h, -1, 0)], 1); d = np.stack([np.sin(th), np.cos(th)], 1); e = k[:, 1] - k[:, 0]; det = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]; det = np.where(np.abs(det) < 1e-12, 1e-12, det); t = (k[None, :, 0, 0] * e[None, :, 1] - k[None, :, 0, 1] * e[None, :, 0]) / det; u = (k[None, :, 0, 0] * d[:, None, 1] - k[None, :, 0, 1] * d[:, None, 0]) / det
        R[i] = np.where((t > 0) & (u > -1e-6) & (u < 1 + 1e-6), t, 0).max(1)
    R = np.where(R <= 0, np.nan, R)
    for j in range(BINS):
        ok = np.isfinite(R[:, j]); R[:, j] = np.interp(ys, ys[ok], R[ok, j])
    return gaussian_filter1d(gaussian_filter1d(R, 1.6, axis=0), 1.0, axis=1, mode="wrap")


def read_off(R, ys, y, th):
    a = (th + np.pi) / (2 * np.pi) * BINS - .5; i = np.floor(a).astype(int); k = a - i; i %= BINS; j = (i + 1) % BINS; h = np.clip((y - ys[0]) / (ys[1] - ys[0]), 0, len(ys) - 1.001); g = h.astype(int); t = h - g
    return (R[g, i] * (1 - k) + R[g, j] * k) * (1 - t) + (R[g + 1, i] * (1 - k) + R[g + 1, j] * k) * t


def panels(uv, T, trunk, P):
    """The large flat pieces of the trunk: (points, left, right edge) for each."""
    n = len(uv); c = connected_components(coo_matrix((np.ones(3 * len(T)), (T.ravel(), np.roll(T, -1, 1).ravel())), (n, n)), directed=False)[1]; used = np.zeros(n, bool); used[T] = True; out = []
    for k in np.unique(c[used & trunk]):
        m = np.flatnonzero((c == k) & used)
        if len(m) > 250 and trunk[m].mean() > .6 and np.ptp(P[m, 1]) > .25 and np.ptp(P[m, 0]) > .25:
            out.append(m)
    return out


def take_in(name, folder=None, fit="f", who=0):
    f = os.path.join(folder or os.path.join(paths.PEOPLE, "outfits"), name + ".people"); h, a = pack.read(f); a = {k: np.array(v) for k, v in a.items()}; again = bool(h.get("fitted")); bust, waist, hip, keep, own = KIND[name]
    b = compose.Body(compose.cast()[who]["appearance"]); J = b.joints; S = J[43, 1] / .84; P = np.asarray(compose.garment_points(a, h, fit, b.p)); T = a["index"].astype(int); W = a["shares"] / a["shares"].sum(1, keepdims=True); arm = np.where(np.isin(a["bones"], ARM), W, 0).sum(1)
    dress = name.startswith("dress"); z0 = J[27, 2] + .010; y_bust = J[27, 1] + (J[51, 1] - J[27, 1]) * .735; y_waist = J[27, 1] + .185 * S; y_hip = J[43, 1] - .02 * S; low = P[np.unique(T)][:, 1].min()
    ys = np.arange(min(low, y_hip) - .03, J[26, 1] + .02, .010); H = outline(b, ys, z0)
    # the ease of the kind; under the bust and in the hollow of the back cloth spans
    ease = np.interp(ys, [y_hip, y_waist + .015, y_bust - .055 * S, y_bust], [hip, waist, (waist + bust) / 2, bust]); R = H + ease[:, None]; th = (np.arange(BINS) + .5) / BINS * 2 * np.pi - np.pi; front = np.cos(th) > .2; iy = lambda v: int(np.clip(round((v - ys[0]) / .010), 0, len(ys) - 1)); a0, a1 = iy(y_waist - .02), iy(y_bust - .01)
    slack = .5 if keep < .3 else .8 if own else .9
    for j in range(BINS):
        k = np.linspace(0, 1, a1 - a0 + 1); line = R[a0, j] * (1 - k) + R[a1, j] * k; R[a0:a1 + 1, j] = np.maximum(R[a0:a1 + 1, j], line * slack + R[a0:a1 + 1, j] * (1 - slack)) if front[j] else R[a0:a1 + 1, j]
        if np.cos(th[j]) < -.2:
            c0, c1 = iy(y_hip + .06), iy(y_bust + .03); k = np.linspace(0, 1, c1 - c0 + 1); line = R[c0, j] * (1 - k) + R[c1, j] * k; R[c0:c1 + 1, j] = np.maximum(R[c0:c1 + 1, j], line * slack * .7 + R[c0:c1 + 1, j] * (1 - slack * .7))
    R = gaussian_filter1d(R, 2.4, axis=0); trunk = arm < .5; x, y, z = P.T; r = np.hypot(x, z - z0); t = np.arctan2(x, z - z0)
    # its slow part: what the places round it have in common, layer by layer alike
    used = np.zeros(len(P), bool); used[T] = True; e = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); c = connected_components(coo_matrix((np.ones(3 * len(T)), (e[T].ravel(), np.roll(e[T], -1, 1).ravel())), (e.max() + 1,) * 2), directed=False)[1][e]; shell = c == np.bincount(c[used]).argmax()  # what is sewn on it goes along
    src = np.flatnonzero(used & shell & (arm < .25)); q = np.stack([np.sin(t) * .15, np.cos(t) * .15, y], 1); near, i = cKDTree(q[src]).query(q, k=min(160, len(src))); w = np.exp(-(near / .034) ** 2) + 1e-9; slow = (w * r[src][i]).sum(1) / w.sum(1); fold = r - slow
    on = step(y_bust + .085 * S, y_bust - .055 * S, y) * (1 - step(.10, .45, arm)); on *= (1 - step(y_waist - .012, y_waist - .03, y)) if dress else 1.0
    if name == "coat":
        on *= step(y_hip - .30 * S, y_hip - .05 * S, y)
    goal = read_off(R, ys, y, t); left = 1.0 if again else keep; new = slow + (goal - slow) * on + fold * (1 - (1 - left) * on)
    skin = read_off(H, ys, y, t); new = np.where(on > .01, np.maximum(new, np.minimum(skin + .0025, r)), r); more = new - r; near, i = cKDTree(q[src]).query(q, k=12); w = np.exp(-(near / .012) ** 2) + 1e-9; new = np.where(shell, new, r + (w * more[src][i]).sum(1) / w.sum(1)); was = P.copy(); P = P.copy(); P[:, 0] = np.sin(t) * new; P[:, 2] = z0 + np.cos(t) * new
    a["fit_" + fit] = np.clip(np.round(a["fit_" + fit].astype(float) + (P - was) / h["step"]), -32767, 32767).astype("i2")
    if own and not again:  # the pieces grow narrower, and their picture with them
        uv = a["uv"].astype(float) / 65535; m = h["metres"]; pics = {e: cv2.imread(f[:-7] + e, cv2.IMREAD_UNCHANGED) for e in ("_fold.png", "_info.png")}; size = pics["_fold.png"].shape[0]; row = 1 - (np.arange(size) + .5) / size
        for k in panels(uv, T, trunk, P):
            v = uv[k, 1]; lo, hi = uv[k, 0].min(), uv[k, 0].max(); mid = (lo + hi) / 2; bins = np.linspace(v.min(), v.max(), 41); g = np.clip(np.digitize(v, bins) - 1, 0, 39); ratio = np.where(r[k] > 1e-3, slow[k] + (goal[k] - slow[k]) * on[k], 1) / np.maximum(slow[k], 1e-3); mean = np.array([ratio[g == e].mean() if (g == e).any() else np.nan for e in range(40)]); ok = np.isfinite(mean); at = (bins[1:] + bins[:-1]) / 2; mean = np.interp(at, at[ok], mean[ok]); mean = gaussian_filter1d(mean, 1.2, mode="nearest")
            narrow = lambda q_: np.interp(q_, at, mean); uv[k, 0] = mid + (uv[k, 0] - mid) * narrow(v); y0, y1 = v.min() - .004 / m, v.max() + .004 / m; rows = np.flatnonzero((row > y0) & (row < y1)); c0, c1 = max(0, int((lo - .004 / m) * size)), min(size - 1, int((hi + .004 / m) * size)); X = np.arange(c0, c1 + 1); s = narrow(row[rows])[:, None]; from_x = np.clip(mid * size + (X[None] + .5 - mid * size) / s - .5, c0, c1).astype("f4"); from_y = np.repeat(rows[:, None], len(X), 1).astype("f4")
            for e, I in pics.items():
                I[rows[0]:rows[-1] + 1, c0:c1 + 1] = cv2.remap(I.copy(), from_x, from_y, cv2.INTER_LINEAR)
            # folds that became shallower turn the light less
            I = pics["_fold.png"].astype("f4"); calm = 1 - .55 * (1 - keep) * np.interp(row[rows], np.sort(v), gaussian_filter1d(on[k][np.argsort(v)], 9)); part = I[rows[0]:rows[-1] + 1, c0:c1 + 1]; part[..., 1:3] = 127.5 + (part[..., 1:3] - 127.5) * calm[:, None, None]; pics["_fold.png"] = np.clip(np.round(I), 0, 255).astype("u1")
        a["uv"] = np.clip(np.round(uv * 65535), 0, 65535).astype("u2")
        for e, I in pics.items():
            cv2.imwrite(f[:-7] + e, I)
    h.pop("arrays"); h.pop("figure", None); h["fitted"] = True; pack.write(f, a, **h); print("taken in", name, "up to %.0f mm" % (np.linalg.norm(P - was, axis=1).max() * 1000), "again" if again else "", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or KIND:
        if os.path.exists(os.path.join(paths.PEOPLE, "outfits", name + ".people")):
            take_in(name)
