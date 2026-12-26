"""Few faces for cloth seen from afar: what nobody sees goes first (linings, the inner side of collars), then edges are
drawn together one by one, cheapest first (Garland and Heckbert's quadrics). Unlike most reducers it does not stop at
open borders and layers, and it never turns a face over. The points stay where they were: only an index list comes out."""
import heapq

import numba as nb
import numpy as np


@nb.njit(cache=True)
def _seen(p, t, size, seen):
    zb = np.full((size, size), 1e9); who = np.full((size, size), -1)
    for f in range(len(t)):
        a, b, c = p[t[f, 0]], p[t[f, 1]], p[t[f, 2]]; d = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(d) < 1e-9:
            continue
        for y in range(max(0, int(min(a[1], b[1], c[1]))), min(size - 1, int(max(a[1], b[1], c[1])) + 1) + 1):
            for x in range(max(0, int(min(a[0], b[0], c[0]))), min(size - 1, int(max(a[0], b[0], c[0])) + 1) + 1):
                k1 = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / d; k2 = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / d
                if k1 < 0 or k2 < 0 or k1 + k2 > 1:
                    continue
                z = a[2] + k1 * (b[2] - a[2]) + k2 * (c[2] - a[2])
                if z < zb[y, x]:
                    zb[y, x] = z; who[y, x] = f
    for y in range(size):
        for x in range(size):
            if who[y, x] >= 0:
                seen[who[y, x]] += 1


def outer(p, n, t, size=700):
    """The faces met first when looking from all around, with their outside turned to the eye."""
    seen = np.zeros(len(t), "i8"); mid = (p.min(0) + p.max(0)) / 2; s = (size - 4) / np.linalg.norm(p.max(0) - p.min(0)); fn = n[t].mean(1)
    for up in (.03, .2, .5):  # not from below: that shows the turned-in hems
        for a in np.arange(12) * np.pi / 6 + up:
            z = np.array([np.sin(a) * np.cos(up), np.sin(up), np.cos(a) * np.cos(up)]); x = np.array([np.cos(a), 0, -np.sin(a)]); y = np.cross(z, x); front = fn @ z > .05; k = np.zeros(int(front.sum()), "i8")
            _seen(np.stack([(p - mid) @ x * s + size / 2, (p - mid) @ y * s + size / 2, -(p - mid) @ z], 1), t[front], size, k); seen[front] += k
    from scipy.spatial import cKDTree
    m = p[t].mean(1); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12; area = np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1) * s * s / 2; often = seen / (area + 3)
    pair = cKDTree(m).query_pairs(.014, output_type="ndarray"); i, j = np.concatenate([pair, pair[:, ::-1]]).T; back = ((fn[i] * fn[j]).sum(1) < -.3) & (((m[j] - m[i]) * fn[i]).sum(1) < .002)
    best = np.zeros(len(t)); np.maximum.at(best, i[back], often[j[back]]); return (seen > 6) & (often > best)  # of two sides of one cloth the one seen more


def hollow(p, t):
    """Skin without its hollows: nostrils, ears' depth, the lips' inner side. A short look outwards that meets skin again means a hollow."""
    from scipy.spatial import cKDTree
    m = p[t].mean(1); n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12; tree = cKDTree(m); ok = np.ones(len(t), bool)
    for k in np.linspace(.002, .02, 10):
        d, i = tree.query(m + n * k); ok &= ~((d < .0022) & ((n[i] * n).sum(1) < -.2) & (np.linalg.norm(m[i] - m, axis=1) > .0015))
    return ok


def tidy(w, seen):
    """Lone faces go with those around them, so that no ragged border comes about."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.sort(np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]]), 1); f = np.tile(np.arange(len(w)), 3); _, r = np.unique(e, axis=0, return_inverse=True); r = r.reshape(-1); o = np.argsort(r, kind="stable"); two = np.flatnonzero(r[o][1:] == r[o][:-1]); a, b = f[o][two], f[o][two + 1]; seen = seen.copy()
    for _ in range(4):  # two of three neighbours decide
        k = np.zeros(len(w)); m = np.zeros(len(w)); np.add.at(k, a, seen[b] * 1.0); np.add.at(k, b, seen[a] * 1.0); np.add.at(m, a, 1); np.add.at(m, b, 1); seen = np.where(k >= 2, True, np.where((k <= m - 2) & (m >= 2), False, seen))
    for now, few in ((False, 8), (True, 40)):
        s = (seen[a] == seen[b]); _, l = connected_components(coo_matrix((np.ones(s.sum()), (a[s], b[s])), (len(w), len(w))), False); n = np.bincount(l); seen = np.where((seen == now) & (n[l] < few) & (np.bincount(l[a], minlength=len(n)) > 0)[l], ~seen, seen)
    return seen


def wider(w, seen, rings=3):
    """The cloth goes on some way under what covers it (a collar, a lapel), or gaps open there once both have few faces."""
    for _ in range(rings):
        v = np.zeros(w.max() + 1, bool); v[w[seen]] = True; seen = seen | v[w].any(1)
    return seen


def collapse(p, t, want, part=None, parts_at=None, hold=None):
    """Draws points together until at most `want` faces are left. Returns faces and the original face of each."""
    t = t.copy(); fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]); area = np.linalg.norm(fn, axis=1); alive = area > 1e-12; u = fn / np.maximum(area, 1e-12)[:, None]
    Q = np.zeros((len(p), 4, 4)); pl = np.concatenate([u, -(u * p[t[:, 0]]).sum(1, keepdims=True)], 1); K = pl[:, :, None] * pl[:, None] * area[:, None, None]
    for k in range(3):
        np.add.at(Q, t[alive, k], K[alive])
    e = np.sort(np.concatenate([t[alive][:, [0, 1]], t[alive][:, [1, 2]], t[alive][:, [2, 0]]]), 1); ef = np.tile(np.flatnonzero(alive), 3); E, first, count = np.unique(e, axis=0, return_index=True, return_counts=True)
    for (a, b), f in zip(E[count == 1], ef[first[count == 1]]):  # an open border holds its line
        d = p[b] - p[a]; m = np.cross(d, u[f]); m /= np.linalg.norm(m) + 1e-12; q = np.append(m, -m @ p[a]); k = np.outer(q, q) * (d @ d) * 6; Q[a] += k; Q[b] += k
    border = np.zeros(len(p), bool); border[E[count == 1].reshape(-1)] = True
    of = [set() for _ in p]
    for f in np.flatnonzero(alive):
        for v in t[f]:
            of[v].add(int(f))
    H = np.concatenate([p, np.ones((len(p), 1))], 1); stamp = np.zeros(len(p), int); left = int(alive.sum()); heap = []

    def push(a, b):
        q = Q[a] + Q[b]; far = ((p[a] - p[b]) ** 2).sum() * 1e-5
        for x, y in ((a, b), (b, a)):  # x goes to y
            lost = 0 if part is None else sum(part[f] not in parts_at[y] for f in of[x] - of[y])  # a face that would leave its part of the picture takes another part's colour
            heapq.heappush(heap, (float(H[y] @ q @ H[y]) + far * len(of[x]) * .1 + lost * 1e-4, x, y, stamp[x], stamp[y]))
    for a, b in E:
        push(int(a), int(b))
    while left > want and heap:
        c, x, y, sx, sy = heapq.heappop(heap)
        if stamp[x] != sx or stamp[y] != sy or not of[x]:
            continue
        both = of[x] & of[y]; ok = (not border[x] or len(both) == 1) and not (hold is not None and hold[x])  # a border point only goes along the border
        for f in of[x] - both:
            q = [y if v == x else v for v in t[f]]; m = np.cross(p[q[1]] - p[q[0]], p[q[2]] - p[q[0]]); l = np.linalg.norm(m)
            if l < 1e-9 or m @ u[f] < .25 * l:
                ok = False; break
        if not ok:
            continue
        for f in of[x] - both:
            t[f][t[f] == x] = y; of[y].add(f)
        for f in both:
            alive[f] = False; left -= 1
            for v in t[f]:
                of[v].discard(f)
        of[x] = set(); Q[y] += Q[x]; stamp[x] += 1; stamp[y] += 1
        for v in {int(v) for f in of[y] for v in t[f]} - {y}:
            push(v, y)
    keep = np.flatnonzero(alive); return t[keep], keep


def fewer(p, n, uv, t, want, whole=False, hold=None):
    """p, n, uv by point; points at one place count as one and get apart again by the part of the picture they lay in.
    whole: skin, which another piece carries on; its open borders stay as they are."""
    t = t.astype("i8"); _, first, home = np.unique(np.round(p, 5), axis=0, return_index=True, return_inverse=True); home = home.reshape(-1); P = p[first].astype(float); w = home[t]; t = t[(w[:, 0] != w[:, 1]) & (w[:, 1] != w[:, 2]) & (w[:, 0] != w[:, 2])]; s = t[tidy(home[t], hollow(p, t))] if whole else t[wider(home[t], tidy(home[t], outer(p, n, t)))]
    isle = islands(t, len(p)); parts_at = [set() for _ in P]
    for a in np.unique(t):
        parts_at[home[a]].add(int(isle[a]))
    f, src = collapse(P, home[s], want, isle[s[:, 0]].tolist(), parts_at, None if hold is None else hold[first]); order = np.argsort(home, kind="stable"); start = np.searchsorted(home[order], np.arange(len(P) + 1)); out = np.zeros(f.shape, "u4")
    for i in range(len(f)):
        c = uv[s[src[i]]].mean(0); part = isle[s[src[i], 0]]; can = []
        for k in range(3):
            q = order[start[f[i, k]]:start[f[i, k] + 1]]; same = q[isle[q] == part]; can.append(same if len(same) else q)
        best = 1e9
        for x in np.concatenate([uv[q] for q in can]):  # the three corners from one place of the picture, near where the face came from
            pick = [q[((uv[q] - x) ** 2).sum(1).argmin()] for q in can]; u = uv[pick]; cost = np.abs(u - u.mean(0)).sum() + .3 * np.abs(u.mean(0) - c).sum()
            if cost < best:
                best = cost; out[i] = pick
    return out


def islands(t, count):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    return connected_components(coo_matrix((np.ones(len(t) * 2), (t[:, [0, 1]].reshape(-1), t[:, [1, 2]].reshape(-1))), (count, count)), False)[1]
