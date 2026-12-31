"""veil.py [garment ...] : how far each point of the skin steps back behind each garment. Not in space: only in the order in which things are drawn. What lies beneath a garment is drawn as if it were up to DEEP further (LEGS beneath trousers and shorts: so far a thigh seen along its cloth stands before the cloth behind it; a shoulder is too thin for that) from the eye, at the
same place of the picture, so cloth wins over the skin it covers in every pose, also in one nobody has made yet, and with a garment nobody has tried with it. Nothing changes where no cloth is in front.
`veil`: one number for each point of the body (quarter millimetres): nothing outside of the garment, all from 3 cm within its edges on. `layer` for each point of a jacket: its shirt and tie step back behind the jacket, less than the skin; the band of the collar behind its fall; for each point of a shoe: its lining behind the leather, the sock behind both.
Covered is a point from which the way out of the skin meets cloth (Embree), on any wearer. May run again; has to after a garment's form has changed."""
import os
import sys

import cv2
import igl.embree
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import compose
import pack
import paths

ARM = [9, 10, 18, 19, 51, 52, *range(12, 18), *range(20, 26), *range(28, 40), *range(45, 51)]; DEEP, LEGS, OUT, IN, UNIT = .035, .060, .008, .032, .00025; SHIRT, BAND, TIE = .010, .015, .005; LINING, SOCK, INNER = .003, .006, 312; WEARERS = dict(f=(0, 5), m=(8, 13), g=(6,), b=(14,)); BODIES = {}
CONE = np.array([[0, 0, 1.], [.5, 0, .87], [-.5, 0, .87], [0, .5, .87], [0, -.5, .87]])


def body(w):
    if w not in BODIES:
        b = compose.Body(compose.cast()[w]["appearance"]); n = b.normals(b.p)[:b.b]; s = np.where(np.abs(n[:, 1:2]) < .9, [[0., 1., 0.]], [[1., 0., 0.]]); u = np.cross(s, n); u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9); v = np.cross(n, u); BODIES[w] = b, b.p[:b.b], (CONE[None, :, :1] * u[:, None] + CONE[None, :, 1:2] * v[:, None] + CONE[None, :, 2:] * n[:, None])
    return BODIES[w]


def arms(bones, shares):
    return np.where(np.isin(bones, ARM), shares.astype(float), 0).sum(1) / np.maximum(shares.astype(float).sum(1), 1e-9)


def stands(w, h, a, fit):
    """How far a shoe stands off the foot at each point of the body's solid (solid.py), metres: with it the foot is as thick for the trousers as it is in its shoe."""
    b, p, D = body(w); S = b.c["solid"].astype(int); P = np.asarray(compose.garment_points(a, h, fit, b)); P = P[np.unique(a["index"])]; o, n = p[S], D[S, 0]; out = np.zeros(len(S)); low = np.isin(b.c["bones"][S], (1, 2, 3, 4, 7, 8)); low = (b.c["shares"][S] * low).sum(1) > 32767
    for k in np.flatnonzero(low):
        d = P - o[k]; up = d @ n[k]; near = (up > 0) & (up < .022) & (np.linalg.norm(d - up[:, None] * n[k], axis=1) < .010); out[k] = up[near].max() if near.any() else 0
    d, i = cKDTree(o[low]).query(o[low], 7); out[low] = out[low][i].mean(1); return out


def main(name):
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a); T = a["index"].astype("i4"); far = .40 if name.startswith(("skirt", "dress", "coat")) else .12; back = 0; out = OUT if h["slot"] in ("bottom", "shoes") else .002; sleeve = arms(a["bones"], a["shares"])[T].mean(1)
    for fit, who in WEARERS.items():
        if "fit_" + fit not in a:
            continue
        for w in who:
            b, p, D = body(w); P = np.asarray(compose.garment_points(a, h, fit, b)); lo, hi = P[T].min((0, 1)) - .03, P[T].max((0, 1)) + .03; at = np.flatnonzero(((p > lo) & (p < hi)).all(1)); O = (p[at] - .012 * D[at, 0]).astype("f4"); W = D[at].astype("f4")
            hit = np.zeros(len(p), bool); arm = arms(b.c["bones"][:b.b], b.c["shares"][:b.b])[at] > .5
            for mine, F in ((arm, T[sleeve > .3]), (~arm, T[sleeve < .7])):  # a hand beside a hip is not beneath the trousers
                if len(F) and mine.any():
                    E = igl.embree.EmbreeIntersector(); E.init(P.astype("f4"), F); hit[at[mine]] = [E.intersectRay_first(o, d[0], 0., far)[0] >= 0 and sum(E.intersectRay_first(o, x, 0., far)[0] >= 0 for x in d[1:]) >= 2 for o, d in zip(O[mine], W[mine])]
            if not hit.any():
                continue
            s = np.where(hit, cKDTree(p[~hit]).query(p)[0], -cKDTree(p[hit]).query(p)[0]); back = np.maximum(back, np.clip((s + out) / (out + IN), 0, 1) * (LEGS if h["slot"] == "bottom" else DEEP))
    a["veil"] = np.round(back / UNIT).astype("u1"); told = [int((back > 0).sum()), int((back > .034).sum())]
    if name in ("blazer", "blazer_fitted", "coat"):
        I = cv2.imread(f[:-7] + "_info.png", -1); m = I.shape[0]; c = a["uv"][T].mean(1) / 65535; zone = I[np.clip(((1 - c[:, 1]) * m).astype(int), 0, m - 1), np.clip((c[:, 0] * m).astype(int), 0, m - 1), 0]; layer = np.zeros(len(a["uv"]), "u1")
        layer[np.unique(T[zone > 64])] = round(SHIRT / UNIT); layer[np.unique(T[zone > 180])] = round(TIE / UNIT); layer[np.unique(T[zone <= 64])] = 0
        # the band of the collar behind its fall: from there, away from the neck, there is more shirt
        fit = "m" if "fit_m" in a else "f"; b = body(WEARERS[fit][0])[0]; P = np.asarray(compose.garment_points(a, h, fit, b)).astype("f4"); F = np.flatnonzero((zone > 64) & (zone <= 180) & (P[T].mean(1)[:, 1] > b.joints[26][1] - .05)); E = igl.embree.EmbreeIntersector(); E.init(P, T[zone > 64]); M = P[T[F]].mean(1); way = M - b.joints[26]; way[:, 1] = 0; way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
        inner = np.array([E.intersectRay_first(m + w * .0008, w, 0., .016)[0] >= 0 for m, w in zip(M.astype("f4"), way.astype("f4"))], bool); layer[np.setdiff1d(T[F[inner]], T[F[~inner]])] = round(BAND / UNIT)
        # each leaf of the collar is one thing, wholly before or wholly behind: a leaf in parts would have holes
        n = len(layer); piece = connected_components(coo_matrix((np.ones(len(T) * 2), np.concatenate([T[:, :2], T[:, 1:]]).T), (n, n)), False)[1]; of = piece[T[:, 0]]; near = np.bincount(of[F], minlength=n); all_ = np.bincount(of, minlength=n); behind = np.bincount(of[F], inner, minlength=n); leaf = near > .5 * np.maximum(all_, 1); layer[leaf[piece]] = np.where(behind[piece] > .5 * near[piece], round(BAND / UNIT), round(SHIRT / UNIT))[leaf[piece]]
        told.append(f"leaves {int(leaf.sum())}"); a["layer"] = layer; told.append(f"band {int(inner.sum())} of {len(inner)} faces"); told.append(f"shirt and tie {(layer > 0).sum()} points")
    if h["slot"] == "shoes":  # leather, then its lining, then the sock: they lie closer to each other than a foot that bends keeps them apart
        I = cv2.imread(f[:-7] + "_info.png", -1); m = I.shape[0]; c = a["uv"][T].mean(1) / 65535; zone = I[np.clip(((1 - c[:, 1]) * m).astype(int), 0, m - 1), np.clip((c[:, 0] * m).astype(int), 0, m - 1), 0]; layer = np.zeros(len(a["uv"]), "u1"); fit = "m" if "fit_m" in a else "f"; P = np.asarray(compose.garment_points(a, h, fit, body(WEARERS[fit][0])[0]))
        w = np.unique(np.round(P / 2e-5).astype(int), axis=0, return_inverse=True)[1].ravel()[T]; n = w.max() + 1; piece = connected_components(coo_matrix((np.ones(len(T) * 2), np.concatenate([w[:, :2], w[:, 1:]]).T), (n, n)), False)[1][w[:, 0]]; faces = np.bincount(piece); high = np.full(len(faces), -9.); np.maximum.at(high, piece, P[T][..., 1].max(1)); upper = faces.argmax()
        sock = (faces > 300) & (high > high[upper] + .02); inner = np.zeros(len(T), bool)
        for k in np.argsort(-faces)[:2]:
            inner[np.flatnonzero(piece == k)[-INNER:]] = True  # every shoe is made on one form, whose last faces are the lining
        layer[np.unique(T[inner])] = round(LINING / UNIT); layer[np.unique(T[~inner & ~sock[piece]])] = 0; told.append(f"{int((inner & (zone > 180)).sum())} of {int(inner.sum())} faces of lining in its colour"); layer[np.unique(T[sock[piece]])] = round(SOCK / UNIT); a["layer"] = layer; a["stands"] = np.round(np.max([stands(w, h, a, k) for k, who in WEARERS.items() if "fit_" + k in a for w in who], 0) / UNIT).astype("u1"); told.append(f"stands off the foot by up to {a['stands'].max() * UNIT * 1000:.0f} mm at {int((a['stands'] > 0).sum())} points of the solid"); told.append(f"lining {(layer == round(LINING / UNIT)).sum()}, sock {(layer == round(SOCK / UNIT)).sum()} points")
    h.pop("arrays"); pack.write(f, a, **h); print(name, "points of the skin that step back", *told, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or [n[:-7] for n in sorted(os.listdir(os.path.join(paths.PEOPLE, "outfits"))) if n.endswith(".people")]:
        if pack.read(os.path.join(paths.PEOPLE, "outfits", name + ".people"))[0]["slot"] != "accessory":
            main(name)
