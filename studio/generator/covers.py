"""covers.py [garment ...] : which faces of the body a top or a dress hides, found by looking: from each face outwards, forty ways, on people of every build who wear that cut, with the arms as they are measured and hanging.
What can be seen past a hem, an armhole or a neck stays. What the pattern room hid under a jacket stays hidden: it moves over a shirt that is only a front. May run again at any time, and has to after a body or a garment has changed."""
import os
import sys

import numba as nb
import numpy as np
from scipy.spatial import cKDTree

import compose
import pack
import paths

WEARERS = dict(f=(0, 1, 2, 3, 5), g=(6,), m=(8, 9, 10, 11, 13), b=(14,)); k_ = np.arange(40) + .5; z_ = .22 + .78 * k_ / 40; WAYS = np.stack([np.cos(k_ * 2.39996) * np.sqrt(1 - z_ ** 2), np.sin(k_ * 2.39996) * np.sqrt(1 - z_ ** 2), z_], 1)


@nb.njit(cache=True)
def escapes(o, n, ways, A, E1, E2, near, start, far):
    """How many of the ways out of each face meet no cloth: of all, and of those that go rather straight out."""
    out = np.zeros((2, len(o)), np.int64); last = 0
    for i in range(len(o)):
        a, b, c = n[i]; s = np.array([0., 1., 0.]) if abs(b) < .9 else np.array([1., 0., 0.]); u = np.cross(s, n[i]); u /= np.sqrt((u * u).sum()); v = np.cross(n[i], u)
        for w in range(len(ways)):
            dx, dy, dz = u * ways[w, 0] + v * ways[w, 1] + n[i] * ways[w, 2]; hit = False
            for q in range(start[i] - 1, start[i + 1]):
                t = last if q < start[i] else near[q]; e1, e2 = E1[t], E2[t]; hx = dy * e2[2] - dz * e2[1]; hy = dz * e2[0] - dx * e2[2]; hz = dx * e2[1] - dy * e2[0]; det = e1[0] * hx + e1[1] * hy + e1[2] * hz
                if abs(det) < 1e-14:
                    continue
                x, y, z = o[i, 0] - A[t, 0], o[i, 1] - A[t, 1], o[i, 2] - A[t, 2]; g = (x * hx + y * hy + z * hz) / det
                if g < -.01 or g > 1.01:
                    continue
                kx = y * e1[2] - z * e1[1]; ky = z * e1[0] - x * e1[2]; kz = x * e1[1] - y * e1[0]; l = (dx * kx + dy * ky + dz * kz) / det
                if l < -.01 or g + l > 1.01:
                    continue
                d = (e2[0] * kx + e2[1] * ky + e2[2] * kz) / det
                if -.004 < d < far:
                    hit = True; last = t; break
            out[0, i] += not hit; out[1, i] += not hit and ways[w, 2] > .62
    return out


def throat(b, mid):
    J = b.joints; return (np.abs(mid[:, 0]) < .062) & (mid[:, 1] > J[26, 1] - .10) & (mid[:, 2] > J[26, 2] + .02)


def hides(name, folder=None):
    f = os.path.join(folder or os.path.join(paths.PEOPLE, "outfits"), name + ".people"); h, a = pack.read(f); a = dict(a); core = compose.read("library/core")[1]; quads = core["body_quads"].astype(int); T = a["index"].astype(int); all_ = np.zeros(len(quads), int); close = np.zeros(len(quads), int); many = 0
    for k, who in WEARERS.items():
        if "fit_" + k not in a or name in ("tank", "tee_fitted", "blouse", "shirt_fitted", "blazer_fitted") and k != "f" or name.startswith("dress") and k in "mb":
            continue
        for w in who:
            b = compose.Body(compose.cast()[w]["appearance"]); P = np.asarray(compose.garment_points(a, h, k, b)); X = b.p[quads]; mid = X.mean(1); n = np.cross(X[:, 2] - X[:, 0], X[:, 3] - X[:, 1]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); A = P[T[:, 0]]; E1, E2 = P[T[:, 1]] - A, P[T[:, 2]] - A; C = P[T].mean(1); tree = cKDTree(C); d0 = tree.query(mid)[0]; at = np.flatnonzero(d0 < .12)
            e = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1)[T]; g = np.sort(np.stack([e, np.roll(e, -1, 1)], 2).reshape(-1, 2), 1); _, inv, c = np.unique(g, axis=0, return_inverse=True, return_counts=True); rim = P[np.unique(np.stack([T, np.roll(T, -1, 1)], 2).reshape(-1, 2)[c[inv.reshape(-1)] == 1])]; neck = cKDTree(rim);
            if name in ("blazer", "blazer_fitted", "coat"):  # shirt and collar close a jacket to the neck: only its sleeves and its hem are openings
                J = b.joints; rim = rim[(np.abs(rim[:, 0]) > J[51, 0] + .05) | (rim[:, 1] < J[43, 1] + .02)]
            edge = cKDTree(rim).query(mid[at])[0]; from_ = mid[at] - n[at] * np.where(edge > .030, .012, .001)[:, None]; got = []  # from beneath the skin: where it comes through the cloth it is hidden all the more
            for c0 in range(0, len(at), 500):
                i = slice(c0, c0 + 500); order = [np.asarray(l, "i4")[np.argsort(((C[l] - x) ** 2).sum(1))] for l, x in zip(tree.query_ball_point(from_[i], .16), from_[i])]; got.append(escapes(from_[i], n[at[i]], WAYS, A, E1, E2, np.concatenate(order), np.r_[0, np.cumsum([len(x) for x in order])], .30))
            open_, ahead = np.concatenate(got, 1)
            ok = np.zeros(len(quads), bool); ok[at] = (open_ == 0) & (edge > .022) | (ahead == 0) & (edge > .030) | (open_ <= 6) & (edge > .065) | (edge > .075) & (d0[at] < .05);  # deep under the cloth nothing is ever seen, whatever a ray finds
            i = np.flatnonzero(throat(b, mid[at]) & (edge > .030) & (neck.query(mid[at])[0] > .012)); near = tree.query_ball_point(from_[i], .045); on = at[i[escapes(from_[i], n[at[i]], WAYS, A, E1, E2, np.concatenate([np.asarray(l, 'i4') for l in near] + [np.zeros(0, 'i4')]), np.r_[0, np.cumsum([len(l) for l in near])], .018)[1] == 0]] if len(i) else i; close[on] += 1; all_ += ok; many += 1
    new = all_ >= many - (many > 4)  # one of them may let a spot out: there it has to be hidden all the more
    old = np.unpackbits(a["hides"], bitorder="little")[:len(quads)].astype(bool); new |= old & (name in ("blazer", "blazer_fitted", "coat")); b = compose.Body(compose.cast()[0]["appearance"]); mid = b.p[quads].mean(1); new &= ~throat(b, mid) | (close > 0)  # the throat, which a collar left open shows: hidden only where a shirt front lies on it, or it would come through
    a["hides"] = np.packbits(new, bitorder="little"); h.pop("arrays"); pack.write(f, a, **h); print(name, "hidden", int(old.sum()), "->", int(new.sum()), "shown again", int((old & ~new).sum()), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or [n[:-7] for n in sorted(os.listdir(os.path.join(paths.PEOPLE, "outfits"))) if n.endswith(".people")]:
        if pack.read(os.path.join(paths.PEOPLE, "outfits", name + ".people"))[0]["slot"] in ("top", "full"):
            hides(name)
