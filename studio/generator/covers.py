"""covers.py [garment ...] : which faces of the body a top or a dress hides, found by looking: from each face outwards, forty ways, on people of every build who wear that cut, with the arms as they are measured and hanging.
What can be seen past a hem, an armhole or a neck stays. What the pattern room hid under a jacket stays hidden: it moves over a shirt that is only a front. May run again at any time, and has to after a body or a garment has changed."""
import os
import sys

import igl
import igl.embree
import numpy as np
from scipy.spatial import cKDTree

import compose
import pack
import paths

CORNER = .014; WEARERS = dict(f=(0, 1, 2, 3, 5), g=(6,), m=(8, 9, 10, 11, 13), b=(14,)); k_ = np.arange(40) + .5; z_ = .22 + .78 * k_ / 40; WAYS = np.stack([np.cos(k_ * 2.39996) * np.sqrt(1 - z_ ** 2), np.sin(k_ * 2.39996) * np.sqrt(1 - z_ ** 2), z_], 1)


def escapes(E, o, n, far):
    """How many of the ways out of each face meet no cloth: of all, and of those that go rather straight out."""
    s = np.where(np.abs(n[:, 1:2]) < .9, [[0., 1., 0.]], [[1., 0., 0.]]); u = np.cross(s, n); u /= np.linalg.norm(u, axis=1, keepdims=True); v = np.cross(n, u); D = (WAYS[None, :, :1] * u[:, None] + WAYS[None, :, 1:2] * v[:, None] + WAYS[None, :, 2:] * n[:, None]).astype("f4"); O = (o[:, None] - .004 * D).astype("f4"); t = far + .004
    free = np.array([[E.intersectRay_first(p, d, 0., t)[0] < 0 for p, d in zip(a, b)] for a, b in zip(O, D)]).reshape(len(o), len(WAYS)); return free.sum(1), free[:, WAYS[:, 2] > .62].sum(1)


def throat(b, mid):
    J = b.joints; return (np.abs(mid[:, 0]) < .062) & (mid[:, 1] > J[26, 1] - .10) & (mid[:, 2] > J[26, 2] + .02)


def hides(name, folder=None):
    f = os.path.join(folder or os.path.join(paths.PEOPLE, "outfits"), name + ".people"); h, a = pack.read(f); a = dict(a); core = compose.read("library/core")[1]; quads = core["body_quads"].astype(int); T = a["index"].astype(int); all_ = np.zeros(len(quads), int); close = np.zeros(len(quads), int); many = 0; seen = np.zeros(len(quads), bool)
    for k, who in WEARERS.items():
        if "fit_" + k not in a or name in ("tank", "tee_fitted", "blouse", "shirt_fitted", "blazer_fitted") and k != "f" or name.startswith("dress") and k in "mb":
            continue
        for w in who:
            b = compose.Body(compose.cast()[w]["appearance"]); P = np.asarray(compose.garment_points(a, h, k, b)); X = b.p[quads]; mid = X.mean(1); n = np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 1]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); E = igl.embree.EmbreeIntersector(); E.init(P.astype('f4'), T.astype('i4')); tree = cKDTree(P[T].mean(1)); gap = np.sqrt(igl.point_mesh_squared_distance(mid, P.astype(float), T.astype(np.int64))[0]); d0 = tree.query(mid)[0]; at = np.flatnonzero(d0 < .12)
            e = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1)[T]; g = np.sort(np.stack([e, np.roll(e, -1, 1)], 2).reshape(-1, 2), 1); _, inv, c = np.unique(g, axis=0, return_inverse=True, return_counts=True); rim = P[np.unique(np.stack([T, np.roll(T, -1, 1)], 2).reshape(-1, 2)[c[inv.reshape(-1)] == 1])]; neck = cKDTree(rim);
            if name in ("blazer", "blazer_fitted", "coat"):  # shirt and collar close a jacket to the neck: only its sleeves and its hem are openings
                J = b.joints; top = rim[(np.abs(rim[:, 0]) < .10) & (rim[:, 1] > J[26, 1] - .05)]; seen |= cKDTree(top).query(mid)[0] < .045; rim = rim[(np.abs(rim[:, 0]) > J[51, 0] + .05) | (rim[:, 1] < J[43, 1] + .02)]
            edge = cKDTree(rim).query(mid[at])[0]; from_ = mid[at] - n[at] * np.where(edge > .030, .012, .001)[:, None]  # from beneath the skin: where it comes through the cloth it is hidden all the more
            open_, ahead = escapes(E, from_, n[at], .30)
            ok = np.zeros(len(quads), bool); ok[at] = (open_ == 0) & (edge > .022) | (ahead == 0) & (edge > .030) | (open_ <= 6) & (edge > .065) | (edge > .03 + 1.2 * gap[at]) & (gap[at] < .05);  # so deep under the cloth, by how far it stands off, nothing is seen from its edge, whatever a ray finds; and skin that turns under a sleeve would come through it
            ok[at] &= cKDTree(rim).query(X[at].reshape(-1, 3))[0].reshape(-1, 4).min(1) > CORNER  # a large face reaches far: its corners too stay away from an edge, or a hole looks out as soon as the cloth moves
            i = np.flatnonzero(throat(b, mid[at]) & (edge > .045) & (neck.query(mid[at])[0] > .025)); on = at[i[escapes(E, from_[i], n[at[i]], .018)[1] == 0]] if len(i) else i; close[on] += 1; all_ += ok; many += 1
    new = all_ >= many - (many > 4)  # one of them may let a spot out: there it has to be hidden all the more
    old = np.unpackbits(a["hides"], bitorder="little")[:len(quads)].astype(bool); new |= old & (name in ("blazer", "blazer_fitted", "coat")); b = compose.Body(compose.cast()[0]["appearance"]); mid = b.p[quads].mean(1); new &= ~throat(b, mid) | (close > 0)  # the throat, which a collar left open shows: hidden only where a shirt front lies on it, or it would come through
    new &= ~seen  # the neck in a collar: it moves in there, and has to go on below its edge
    a["hides"] = np.packbits(new, bitorder="little"); h.pop("arrays"); pack.write(f, a, **h); print(name, "hidden", int(old.sum()), "->", int(new.sum()), "shown again", int((old & ~new).sum()), flush=True)



def legs(name):
    """Trousers and shorts: past the hem of a leg one looks up into it as soon as somebody sits. The skin there stays: LEG metres above the hem, more for shorts, which stand off."""
    f = os.path.join(paths.PEOPLE, "outfits", name + ".people"); h, a = pack.read(f); a = dict(a); quads = compose.read("library/core")[1]["body_quads"].astype(int); T = a["index"].astype(int); old = np.unpackbits(a["hides"], bitorder="little")[:len(quads)].astype(bool); show = np.zeros(len(quads), bool)
    for k, who in WEARERS.items():
        if "fit_" + k in a:
            for w in who:
                b = compose.Body(compose.cast()[w]["appearance"]); P = np.asarray(compose.garment_points(a, h, k, b)); X = b.p[quads].mean(1); leg = np.isin(b.c["bones"][quads[:, 0]][np.arange(len(quads)), b.c["shares"][quads[:, 0]].argmax(1)], (1, 2, 3, 4, 7, 8, 43, 44)); q = P[np.unique(T)]
                for s in (1, -1):
                    show |= leg & (X[:, 0] * s > 0) & (X[:, 1] < q[q[:, 0] * s > 0][:, 1].min() + (.055 if name.startswith("shorts") else .04))
    new = old & ~show; a["hides"] = np.packbits(new, bitorder="little"); h.pop("arrays"); pack.write(f, a, **h); print(name, "hidden", int(old.sum()), "->", int(new.sum()), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or [n[:-7] for n in sorted(os.listdir(os.path.join(paths.PEOPLE, "outfits"))) if n.endswith(".people")]:
        if pack.read(os.path.join(paths.PEOPLE, "outfits", name + ".people"))[0]["slot"] in ("top", "full"):
            hides(name)
        elif pack.read(os.path.join(paths.PEOPLE, "outfits", name + ".people"))[0]["slot"] == "bottom" and not name.startswith("skirt"):
            legs(name)
