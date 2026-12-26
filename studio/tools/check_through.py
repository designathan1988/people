"""Does skin come through the clothes of the coarser levels? For the sixteen people, in the stance.
Usage: python3 check_through.py [person ...]     prints square centimetres of skin that lies outside cloth it should lie under"""
import json
import os
import sys

import numba as nb
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "generator"))
import build_people
import compose
import paths


@nb.njit(parallel=True, cache=True)
def reach(O, D, A, E1, E2, far):
    """How far from each point, along its direction, the first face is; `far` when there is none."""
    out = np.full(len(O), far); low = A[:, 1].min() - .1; rows = int((A[:, 1].max() + .1 - low) / .02) + 1; lo = np.empty(len(A), np.int64); hi = np.empty(len(A), np.int64)  # only .06 are of interest: faces by height
    for k in range(len(A)):
        a, b, c = A[k, 1], A[k, 1] + E1[k, 1], A[k, 1] + E2[k, 1]; lo[k] = max(0, int((min(a, b, c) - .06 - low) / .02)); hi[k] = min(rows - 1, int((max(a, b, c) + .06 - low) / .02))
    count = np.zeros(rows + 1, np.int64)
    for k in range(len(A)):
        for r in range(lo[k], hi[k] + 1):
            count[r + 1] += 1
    at = np.cumsum(count); fill = at.copy(); of = np.empty(at[-1], np.int64)
    for k in range(len(A)):
        for r in range(lo[k], hi[k] + 1):
            of[fill[r]] = k; fill[r] += 1
    for i in nb.prange(len(O)):
        r = min(rows - 1, max(0, int((O[i, 1] - low) / .02)))
        for m in range(at[r], at[r + 1]):
            k = of[m]
            h0 = D[i, 1] * E2[k, 2] - D[i, 2] * E2[k, 1]; h1 = D[i, 2] * E2[k, 0] - D[i, 0] * E2[k, 2]; h2 = D[i, 0] * E2[k, 1] - D[i, 1] * E2[k, 0]
            a = E1[k, 0] * h0 + E1[k, 1] * h1 + E1[k, 2] * h2
            if abs(a) < 1e-14:
                continue
            s0, s1, s2 = O[i, 0] - A[k, 0], O[i, 1] - A[k, 1], O[i, 2] - A[k, 2]; u = (s0 * h0 + s1 * h1 + s2 * h2) / a
            if u < 0 or u > 1:
                continue
            q0 = s1 * E1[k, 2] - s2 * E1[k, 1]; q1 = s2 * E1[k, 0] - s0 * E1[k, 2]; q2 = s0 * E1[k, 1] - s1 * E1[k, 0]; v = (D[i, 0] * q0 + D[i, 1] * q1 + D[i, 2] * q2) / a
            if v < 0 or u + v > 1:
                continue
            t = (E2[k, 0] * q0 + E2[k, 1] * q1 + E2[k, 2] * q2) / a
            if 0 < t < out[i]:
                out[i] = t
    return out


def through(b, level):
    parts = build_people.pieces(b, level); skin = next(p for p in parts if p["material"] == "skin_body"); cloth = [p for p in parts if "worn" in p]
    if not len(skin["tri"]):
        return 0.0, np.zeros((0, 3))
    T = np.concatenate([np.stack([p["P"][p["tri"][:, k]] for k in range(3)], 1) for p in cloth]).astype(float); A, E1, E2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    q = np.stack([skin["P"][skin["tri"][:, k]] for k in range(3)], 1).astype(float); n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); area = np.linalg.norm(n, axis=1) / 2; ok = area > 1e-9; q, n, area = q[ok], n[ok], area[ok]; n /= 2 * area[:, None]
    k = np.maximum(1, np.round(area / 2e-6)).astype(int); f = np.repeat(np.arange(len(q)), k); r = np.random.default_rng(1).random((len(f), 2)); m = r.sum(1) > 1; r[m] = 1 - r[m]; w = np.stack([1 - r.sum(1), r[:, 0], r[:, 1]], 1); O = (q[f] * w[:, :, None]).sum(1); D = n[f]
    out = reach(O + D * 1e-5, D, A, E1, E2, 9.0); inn = reach(O - D * 1e-5, -D, A, E1, E2, 9.0); bad = (inn < .012) & (out > .05)
    return float((area / k)[f][bad].sum() * 1e4), O[bad]


if __name__ == "__main__":
    cast = json.load(open(os.path.join(paths.PEOPLE, "library", "cast.json")))["cast"]
    for i in [int(x) for x in sys.argv[1:]] or range(len(cast)):
        b = compose.Body(cast[i]["appearance"]); b.worn = compose.outfit(b); row = []
        for level in (0, 1, 2, 3):
            a, O = through(b, level); row.append("%5.1f" % a + (" at %s" % np.round(np.median(O, 0), 2) if a > 1 else ""))
        print(i, cast[i].get("id", ""), " | ".join(row), flush=True)
