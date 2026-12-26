"""within.py : faces of a garment that nobody can see, because other cloth or the body lies before them on both sides: a shirt's front beneath a jacket, a jacket's front beneath its lapels.
Seen close by they do no harm. In the lighter versions of a garment they would come through the few faces that are left, so build_levels.py leaves them out; a margin stays along every edge."""
import numba as nb
import numpy as np
from scipy.spatial import cKDTree

from covers import WAYS

RINGS = 3  # faces that stay beyond what is seen, along the cloth
GRAZING = 9  # of forty ways out so many flat ones may run on between two layers and find nothing


@nb.njit(cache=True)
def shut(o, n, ways, A, E1, E2, near, start, own, least, far):
    """How many ways out of each face meet nothing: of all, and of those that go rather straight out."""
    out = np.zeros((2, len(o)), np.int64); last = 0
    for i in range(len(o)):
        b = n[i, 1]; s = np.array([0., 1., 0.]) if abs(b) < .9 else np.array([1., 0., 0.]); u = np.cross(s, n[i]); u /= np.sqrt((u * u).sum()); v = np.cross(n[i], u)
        for w in range(len(ways)):
            dx, dy, dz = u * ways[w, 0] + v * ways[w, 1] + n[i] * ways[w, 2]; hit = False
            for q in range(start[i] - 1, start[i + 1]):
                t = last if q < start[i] else near[q]
                if t == own[i]:
                    continue
                e1, e2 = E1[t], E2[t]; hx = dy * e2[2] - dz * e2[1]; hy = dz * e2[0] - dx * e2[2]; hz = dx * e2[1] - dy * e2[0]; det = e1[0] * hx + e1[1] * hy + e1[2] * hz
                if abs(det) < 1e-14:
                    continue
                x, y, z = o[i, 0] - A[t, 0], o[i, 1] - A[t, 1], o[i, 2] - A[t, 2]; g = (x * hx + y * hy + z * hz) / det
                if g < -.01 or g > 1.01:
                    continue
                kx = y * e1[2] - z * e1[1]; ky = z * e1[0] - x * e1[2]; kz = x * e1[1] - y * e1[0]; l = (dx * kx + dy * ky + dz * kz) / det
                if l < -.01 or g + l > 1.01:
                    continue
                d = (e2[0] * kx + e2[1] * ky + e2[2] * kz) / det
                if least < d < far:
                    hit = True; last = t; break
            out[0, i] += not hit; out[1, i] += not hit and ways[w, 2] > .5
    return out


def lost(P, t, body, quads, reach=.16):
    """P, t: the garment on a body; body, quads: that body. True for each face nobody sees."""
    P, t = np.asarray(P, float), t.astype(int); q = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]).astype(int); X = np.concatenate([P[t], np.asarray(body, float)[q]])
    A, E1, E2, C = X[:, 0], X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], X.mean(1); n = np.cross(E1, E2)[:len(t)]; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); o = C[:len(t)]; tree = cKDTree(C); out = np.ones(len(t), bool)
    for c0 in range(0, len(t), 1000):
        i = np.arange(c0, min(c0 + 1000, len(t))); order = [np.asarray(l, "i4")[np.argsort(((C[l] - x) ** 2).sum(1))] for l, x in zip(tree.query_ball_point(o[i], reach), o[i])]; near, start = np.concatenate(order), np.r_[0, np.cumsum([len(x) for x in order])]
        for side in (1.0, -1.0):
            k = shut(o[i], n[i] * side, WAYS, A, E1, E2, near, start, i, .0004, .30); out[i] &= (k[1] == 0) & (k[0] <= GRAZING)
    e = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1)[t]; seen = (~out).astype(float)  # along the cloth, not through it to the next layer
    for _ in range(3):  # single faces from which one ray slips out are not seen for that
        many = np.maximum(np.bincount(e.reshape(-1), minlength=e.max() + 1), 1); point = np.bincount(e.reshape(-1), np.repeat(seen, 3), minlength=e.max() + 1) / many; seen = point[e].mean(1)
    seen = seen > .35
    for _ in range(RINGS):
        point = np.zeros(e.max() + 1, bool); point[e[seen]] = True; seen = point[e].any(1)
    return ~seen
