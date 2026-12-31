"""solid.py : the body as clothes feel it, for studio/src/solid.js and people_cloth.gd, written into library/core. The whole surface, closed, also where skin is never drawn because clothes always cover it:
solid (points of the core), solid_part (0 the trunk, 1 to 8: thigh and shin, left then right, upper arm and forearm with its hand, left then right, 9 the head), solid_faces (three of them a face).
Cloth lies over the groove between the buttocks, never in it: groove (point, left, right: places in `solid`) and groove_at (share of the right one, of 255) say where a thread goes straight across, from the mean of all bodies."""
import os

import numpy as np

import compose
import pack
import paths

PARTS = [[43], [3, 1, 7], [44], [4, 2, 8], [51], [18, 9, 12, 14, 16, 20, 22, 24, 34, 36, 38, 28, 30, 32, 46, 48, 50], [52], [19, 10, 13, 15, 17, 21, 23, 25, 35, 37, 39, 29, 31, 33, 45, 47, 49], [11]]


def main():
    f = os.path.join(paths.PEOPLE, "library", "core.people"); h, a = pack.read(f); a = dict(a); bodies = [compose.Body(c["appearance"]) for c in compose.cast()]; n = bodies[0].b; P = np.zeros((n, 3)); J = bodies[0].joints
    for b in bodies:  # all as tall as the first
        P += np.asarray(b.p[:n]) * (J[43][1] / b.joints[43][1]) / len(bodies)
    q = a["body_quads"].astype(int); tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); tri = tri[(tri < n).all(1)]; tri = tri[np.linalg.norm(P[tri] - P[np.roll(tri, 1, 1)], axis=2).max(1) < .15]; use = np.unique(tri);  # the back of the mouth has points without a place, down at the feet: their faces would sweep through a collar
    no = np.full(n, -1); no[use] = np.arange(len(use)); t = no[tri]; t = t[(t >= 0).all(1) & (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    of = np.zeros(53, int)
    for k, l in enumerate(PARTS):
        of[l] = k + 1
    part = of[a["bones"].astype(int)[np.arange(len(a["bones"])), a["shares"].argmax(1)]][use]; p = P[use]; hip, wide = J[43][1], .012; on = (np.abs(p[:, 1] - hip + .02) < .14) & (p[:, 2] < J[27][2]) & (part < 5); out, at, deep = [], [], 0
    for k in np.flatnonzero(on & (np.abs(p[:, 0]) < .07)):
        x, y, z = p[k]; row = np.flatnonzero(on & (np.abs(p[:, 1] - y) < wide)); L, R = row[p[row, 0] < x], row[p[row, 0] > x]
        if len(L) and len(R):
            s = (x - p[L, 0])[:, None] / (p[R, 0][None] - p[L, 0][:, None]); v = p[L, 2][:, None] * (1 - s) + p[R, 2][None] * s; i, j = np.unravel_index(v.argmin(), v.shape)
            if v[i, j] < z - .0005:
                out.append((k, L[i], R[j])); at.append(round(s[i, j] * 255)); deep = max(deep, z - v[i, j])
    a.update(solid=use.astype(np.uint16), solid_part=part.astype(np.uint8), solid_faces=t.astype(np.uint16), groove=np.array(out, np.uint16), groove_at=np.array(at, np.uint8)); h.pop("arrays", None); pack.write(f, a, **h); print(len(use), "points", len(t), "faces;", len(out), "points in the groove, at most", round(deep * 1000), "mm deep")


if __name__ == "__main__":
    main()
