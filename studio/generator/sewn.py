"""What is sewn onto cloth goes with that cloth. Buttons, the pull of a zip and narrow strips are pieces of their own in a garment: left to themselves each is a small cloth of its own, and a button stays in the air when the hem beneath it lies down on a lap.
`sewn`: rows of four points: a point of such a piece, and the three corners of the face of the garment it rides on. A piece smaller than SMALL is stiff, all of it rides on one face; a longer one rides point by point.
Read by studio/src/cloth.js, people_cloth.gd and people_cloth.glsl. Called by build_levels.py: faces are taken from the second level, whose points both simulated levels have."""
import igl
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

SMALL, FACES, NEAR = .026, 150, .009


def rows(P, T, coarse, layer=None):
    one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); n = one.max() + 1; Q = np.zeros((n, 3)); Q[one] = P; t = one[T]; g = sp.coo_matrix((np.ones(2 * len(t)), np.concatenate([t[:, :2], t[:, 1:]]).T), (n, n)); of = connected_components(g, False)[1]; count = np.bincount(of[t[:, 0]], minlength=n); lay = np.zeros(len(P), int) if layer is None else layer.astype(int); C = coarse.astype(int)
    ride = {}
    for k in np.flatnonzero((count > 0) & (count < FACES)):
        p = np.flatnonzero(of[one] == k); p = p[np.isin(p, T)]
        if lay[p].max(initial=0) == 0 and len(p):
            ride[k] = p
    base = C[~np.isin(of[one[C[:, 0]]], list(ride)) & (lay[C].max(1) == 0)]; out = []
    if not len(base) or not ride:
        return np.zeros((0, 4), "u2")
    for k, p in ride.items():
        q = P[p]; stiff = (q.max(0) - q.min(0)).max() < SMALL; d, f, _ = igl.point_mesh_squared_distance(q.mean(0)[None] if stiff else q, P, base)
        if np.sqrt(np.max(d)) < NEAR:
            out.append(np.c_[p, np.broadcast_to(base[np.atleast_1d(f)], (len(p), 3))])
    return np.concatenate(out).astype("u2") if out else np.zeros((0, 4), "u2")
