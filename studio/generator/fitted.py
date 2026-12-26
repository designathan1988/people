"""fitted.py [garment ...] : the cut that shows a figure. What a pattern takes out of a tube at its side seams and darts is taken out here of the cloth that has already fallen, and every top and dress is
tied anew: finely, and to the form cloth feels (compose.worn), so that the bust, the waist and the hips of each person show in it.

The trunk of a garment is looked at as a radius by height and direction. Its slow part goes to where a garment of that kind lies: that form and the ease of the kind. Its folds stay, shallower where cloth
is taken in. Cloth taken out is taken out of the picture too: the flat pieces grow narrower there, and prints and weave keep their size. Garments that men and children share keep one picture. Sleeves,
collars and what lies on a leg keep their shape. A body may change later: nothing here has to run again, the form is worked out from the person. Once a file."""
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import compose
import covers
import pack
import paths
from compose import step

REF = dict(f=0, m=8, g=6, b=14)
# how steeply it may come in below the bust (metres in for a metre down); ease, metres off the form: bust, waist, hips; how much of its folds stays; whether only women wear it
KIND = dict(
    tee_fitted=(.55, .003, .005, .005, .15, True), tank=(.55, .002, .005, .006, .15, True), blouse=(.27, .006, .012, .012, .35, True), shirt_fitted=(.40, .005, .009, .011, .25, True),
    blazer_fitted=(.42, .013, .015, .018, .22, True), dress_office=(.50, .004, .005, .008, .20, True), dress_summer=(.50, .004, .005, .010, .25, True), dress_long=(.50, .003, .005, .010, .20, True),
    tee_long=(.34, .005, .010, .010, .35, False), tee=(.16, .007, .014, .014, .60, False), tee_wide=(.10, .016, .026, .022, .80, False), sweater=(.20, .010, .017, .016, .55, False), track_jacket=(.22, .013, .017, .016, .45, False),
    denim_jacket=(.24, .014, .017, .016, .40, False), hoodie=(.12, .018, .026, .020, .70, False), shirt=(.18, .010, .018, .016, .55, False), shirt_short=(.16, .010, .020, .018, .60, False), polo=(.18, .007, .016, .015, .55, False),
    jersey=(.14, .010, .020, .018, .65, False), coat=(.22, .020, .022, .026, .45, False), blazer=(.30, .013, .018, .018, .40, False))

LOOK = dict(blouse=dict(weave="poplin", rough=.76, fuzz=.10))  # what a garment is of now, where it was of something else when it was hung


def read_off(R, y0, dy, y, t):
    N, A = R.shape; f = (t / np.pi + 1) * A / 2 - .5; a = np.floor(f).astype(int); k = f - a; a %= A; c = (a + 1) % A; h = np.clip((y - y0) / dy, 0, N - 1.001); g = h.astype(int); u = h - g; return (R[g, a] * (1 - k) + R[g, c] * k) * (1 - u) + (R[g + 1, a] * (1 - k) + R[g + 1, c] * k) * u


def panels(uv, T, trunk, P):
    """The large flat pieces of the trunk."""
    n = len(uv); c = connected_components(coo_matrix((np.ones(3 * len(T)), (T.ravel(), np.roll(T, -1, 1).ravel())), (n, n)), directed=False)[1]; used = np.zeros(n, bool); used[T] = True
    return [m for m in (np.flatnonzero((c == k) & used) for k in np.unique(c[used & trunk])) if len(m) > 250 and trunk[m].mean() > .6 and np.ptp(P[m, 1]) > .25 and np.ptp(P[m, 0]) > .25]


def nearest(P, X, tri):
    """For each place the face of the skin beneath it, and where on it."""
    mid = X[tri].mean(1); _, near = cKDTree(mid).query(P, k=10); A, B, C = (X[tri[near, j]] for j in range(3)); u, v, w = B - A, C - A, P[:, None] - A; d00, d01, d11 = (u * u).sum(2), (u * v).sum(2), (v * v).sum(2); d20, d21 = (w * u).sum(2), (w * v).sum(2); q = np.maximum(d00 * d11 - d01 * d01, 1e-14); b = (d11 * d20 - d01 * d21) / q; c = (d00 * d21 - d01 * d20) / q
    s = np.clip(np.stack([1 - b - c, b, c], 2), 0, None); s /= s.sum(2, keepdims=True); at = s[..., :1] * A + s[..., 1:2] * B + s[..., 2:] * C; best = np.linalg.norm(at - P[:, None], axis=2).argmin(1); n = np.arange(len(P)); return tri[near[n, best]], s[n, best]


def take_in(name, folder=None):
    f = os.path.join(folder or os.path.join(paths.PEOPLE, "outfits"), name + ".people"); h, a = pack.read(f); a = {k: np.array(v) for k, v in a.items()}
    if "hang" in h:
        return
    hang, bust, waist, hip, keep, own = KIND[name]; bodies = {k: compose.Body(compose.cast()[w]["appearance"]) for k, w in REF.items() if "fit_" + k in a}; places = {k: np.asarray(compose.garment_points(a, h, k, b)).copy() for k, b in bodies.items()}
    T = a["index"].astype(int); W = a["shares"] / a["shares"].sum(1, keepdims=True); arm = np.where(np.isin(a["bones"], compose.ARMS), W, 0).sum(1); used = np.zeros(len(arm), bool); used[T] = True; dress = name.startswith("dress")
    if "f" in bodies:  # the women's cut
        b = bodies["f"]; J = b.joints; S = J[43, 1] / .84; P = places["f"]; U = a["uv"] / 65535 * h["metres"]
        for much in ([1 - keep, 1, 1 - keep], [0, 1, 0]):
            even = P.copy(); settle(even, T, U, arm, 1.0); P += (even - P) * much
        R, y0, dy, z0 = compose.outline(b, hang); x, y, z = P.T; r = np.hypot(x, z - z0); t = np.arctan2(x, z - z0); y_bust = J[27, 1] + (J[51, 1] - J[27, 1]) * .735; y_waist = J[27, 1] + .185 * S; y_hip = J[43, 1] - .02 * S
        e = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); c = connected_components(coo_matrix((np.ones(3 * len(T)), (e[T].ravel(), np.roll(e[T], -1, 1).ravel())), (e.max() + 1,) * 2), directed=False)[1][e]; shell = c == np.bincount(c[used]).argmax()  # what is sewn on it goes along
        src = np.flatnonzero(used & shell & (arm < .25)); q = np.stack([np.sin(t) * .15, np.cos(t) * .15, y], 1); near, i = cKDTree(q[src]).query(q, k=min(160, len(src))); w = np.exp(-(near / .034) ** 2) + 1e-9; slow = (w * r[src][i]).sum(1) / w.sum(1); fold = r - slow
        on = step(J[51, 1] + .015 * S, J[51, 1] - .070 * S, y) * (1 - step(.10, .45, arm)) * step(y0 + .02 * S, y0 + .09 * S, y); on *= (1 - step(y_waist - .012, y_waist - .035, y)) if dress else 1.0; goal = read_off(R, y0, dy, y, t) + np.interp(y, [y_hip, y_waist, y_bust - .04 * S, y_bust], [hip, waist, (waist + bust) / 2, bust])
        new = slow + (goal - slow) * on + fold * (1 - (1 - keep) * on); more = new - r; near, i = cKDTree(q[src]).query(q, k=12); w = np.exp(-(near / .012) ** 2) + 1e-9; new = np.where(shell, new, r + (w * more[src][i]).sum(1) / w.sum(1) * (1 - step(.10, .45, arm))); was = P.copy(); P[:, 0] = np.sin(t) * new; P[:, 2] = z0 + np.cos(t) * new; print("taken in", name, "up to %.0f mm" % (np.linalg.norm(P - was, axis=1).max() * 1000), flush=True)
        if name not in ("blazer", "blazer_fitted", "coat"):  # their fronts have corners
            for k, Q in places.items():
                if k != "f":  # the cloth of the others keeps its folds, but no longer lies askew in itself: stripes run even
                    for much in ([.45, 1, .45], [0, 1, 0]):
                        even = Q.copy(); settle(even, T, a["uv"] / 65535 * h["metres"], arm, 1.0); Q += (even - Q) * much
                rims(Q, T)
                if k != "f":
                    out_of_skin(Q, T, bodies[k], arm)
        out_of_skin(P, T, b, arm)
        if name in ("tank", "dress_long"):
            bare(P, T, arm, b, (R, y0, dy, z0), a["uv"] / 65535 * h["metres"] if name == "tank" else None)
        if own:
            keep = 0 if name in ("tank", "dress_long") else keep
            narrower(f, h, a, T, P, r, slow, goal, on, keep, arm < .5)
        if name in ("blazer", "blazer_fitted", "coat"):  # a stiff sleeve and the shirt's cuff stay with the forearm and do not turn with the hand
            B = a["bones"]; left = P[:, 0] > 0
            for i in range(4):
                hand = np.isin(B[:, i], [9, 10, *range(12, 18), *range(20, 26), *range(28, 40), *range(45, 51)]); B[hand, i] = np.where(left, 18, 19)[hand]
    # tied to the skin right beneath, on the form cloth feels
    k0 = "f" if "f" in bodies else next(iter(bodies)); b = bodies[k0]; n = b.b; X = b.worn(hang); tri = b.c["skin_triangles"].astype(int).reshape(-1, 3); tri = tri[(tri < n).all(1)]; sw = b.c["shares"][:n] / 65535; sa = np.where(np.isin(b.c["bones"][:n], compose.ARMS), sw, 0).sum(1); tri = tri[sa[tri].mean(1) < .4]; q = X[tri]; look = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); mid = q.mean(1); mid[:, 2] -= b.joints[27, 2] + .01; mid[:, 1] = 0; tri = tri[((look * mid).sum(1) > .3 * np.linalg.norm(look, axis=1) * np.linalg.norm(mid, axis=1)) | (q[:, :, 1].mean(1) > b.joints[51, 1] - .03)]  # none of those between the legs
    at = np.flatnonzero(arm < .35); idx, s = nearest(places[k0][at], X, tri); tie = a["tie"].astype(int); share = a["tie_share"] / 65535.0; tie[at] = np.c_[idx, idx[:, :1]]; share[at] = np.c_[s, np.zeros(len(at))]
    one = np.unique(np.round(places[k0], 5), axis=0, return_inverse=True)[1].reshape(-1); comp = connected_components(coo_matrix((np.ones(3 * len(T)), (one[T].ravel(), np.roll(one[T], -1, 1).ravel())), (one.max() + 1,) * 2), directed=False)[1][one]; main = np.flatnonzero(used & (comp == np.bincount(comp[used]).argmax()) & (arm < .35)); beneath = cKDTree(places[k0][main])
    for z in np.unique(comp[used]):  # a button goes with the cloth right under it and keeps its shape
        m = np.flatnonzero(used & (comp == z))
        if len(m) < 90 and np.ptp(places[k0][m], axis=0).max() < .05 and arm[m].max() < .35:
            i = main[beneath.query(places[k0][m].mean(0))[1]]; tie[m] = tie[i]; share[m] = share[i]
    on = np.flatnonzero(used & (comp == comp[main[0]]) & (arm > .8)); m = np.flatnonzero(used & (comp != comp[main[0]]) & (arm > .8))
    if len(on) and len(m):  # what is sewn to a sleeve is tied to the arm as the sleeve is, not to the hip it hung beside
        i = on[cKDTree(places[k0][on]).query(places[k0][m])[1]]; tie[m] = tie[i]; share[m] = share[i]
    first = np.unique(one, return_index=True)[1][one]; near = np.abs(places[k0][first] - places[k0]).max(1) < 2e-5; first = np.where(near, first, np.arange(len(one))); tie, share = tie[first], share[first]  # points that share a place share all of it
    share = np.round(share * 65535); share[:, 0] += 65535 - share.sum(1); share = np.clip(share, 0, 65535); a["tie"], a["tie_share"] = tie.astype("u2"), share.astype("u2")
    off = {k: places[k] - (b.worn(hang)[tie] * (share / 65535)[..., None]).sum(1) for k, b in bodies.items()}; h["step"] = float(max(np.abs(v).max() for v in off.values()) / 32700)
    for k in off:  # necks differ: on everybody who wears it the part at the collar lies outside of the skin, under a jacket so far that lowered shoulders do not bring it through the shirt
        for w in covers.WEARERS[k]:
            b = compose.Body(compose.cast()[w]["appearance"]); Q = (b.worn(hang)[tie] * (share / 65535)[..., None]).sum(1) + off[k]; new = Q.copy(); out_of_skin(new, T, b, arm, .0095 if name in ("blazer", "blazer_fitted", "coat") else .0045, True); off[k] = off[k] + new - Q
    h["step"] = float(max(np.abs(v).max() for v in off.values()) / 32700)
    for k, v in off.items():
        v = np.where((np.abs(places[k][first] - places[k]).max(1) < 1e-4)[:, None], v[first], v); a["fit_" + k] = np.round(v / h["step"]).astype("i2")
    h.pop("arrays"); h.pop("figure", None); h["look"] = {**h["look"], **LOOK.get(name, {})}; pack.write(f, a, hang=hang, **h)


def settle(P, T, uv, arm, much):
    """Where a cloth is taken in its crumples go: each place comes to where the places round it on the flat piece say it is, `much` of the way. Hems become even lines by it."""
    one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); go = np.zeros((one.max() + 1, 3)); many = np.zeros(one.max() + 1)
    for k in panels(uv, T, arm < .5, P):
        near, i = cKDTree(uv[k]).query(uv[k], k=min(len(k), 130)); w = np.exp(-(near / .032) ** 2) * (near < .085); M = np.concatenate([np.ones((*near.shape, 1)), uv[k][i] - uv[k][:, None]], 2); N = np.einsum("pi,pia,pib->pab", w, M, M) + np.eye(3) * 1e-7; q = np.linalg.solve(N, np.einsum("pi,pia,pic->pac", w, M, P[k][i]))[:, 0]; on = (1 - step(.40, .75, arm[k]))[:, None]; np.add.at(go, one[k], (q - P[k]) * on * much); np.add.at(many, one[k], 1)
    have = many[one] > 0; move = go[one] / np.maximum(many[one], 1)[:, None]; near, i = cKDTree(P[have]).query(P[~have], k=6); w = 1 / (near + 1e-3) ** 2; move[~have] = (w[..., None] * move[have][i]).sum(1) / w.sum(1, keepdims=True) * step(.05, .015, near[:, 0])[:, None]; P += move


def rims(P, T, rounds=8, which=None):
    """Hems, necklines and armholes are even lines: every border is smoothed along itself, without growing shorter, and the cloth beside it goes along."""
    one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); n = one.max() + 1; X = np.zeros((n, 3)); X[one] = P; e = np.stack([one[T], np.roll(one[T], -1, 1)], 2).reshape(-1, 2); e = e[e[:, 0] != e[:, 1]]; s, inv, c = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True); e = s[c == 1]; deg = np.bincount(e.ravel(), minlength=n); line = (deg == 2) & (True if which is None else which(X))
    if not len(e):
        return
    A = coo_matrix((np.ones(2 * len(e)), (e.ravel(), e[:, ::-1].ravel())), (n, n)).tocsr(); Y = X.copy()
    for _ in range(rounds):
        for k in (.5, -.52):
            Y[line] += k * ((A @ Y)[line] / 2 - Y[line])
    at = np.flatnonzero(line); near, i = cKDTree(X[at]).query(X, k=4); w = 1 / (near + 5e-4) ** 2; go = (w[..., None] * (Y - X)[at][i]).sum(1) / w.sum(1, keepdims=True) * step(.018 if which is None else .045, .002, near[:, 0])[:, None]; go[at] = (Y - X)[at]; P += go[one]


def out_of_skin(P, T, b, arm, least=.0035, collar=False):
    """No cloth in the skin: what lies in it comes out, and the cloth round it a little."""
    n = b.b; tri = b.c["skin_triangles"].astype(int).reshape(-1, 3); neck = tri[(tri >= n).all(1)]; neck = neck[b.p[neck][:, :, 1].mean(1) < b.joints[26, 1] + .06]; tri = tri[(tri < n).all(1)]; N = b.normals(b.p); at = np.unique(T); sleeve = arm[at] > .3; own = tri[np.where(np.isin(b.c["bones"][:n], compose.ARMS), b.c["shares"][:n] / 65535, 0).sum(1)[tri].mean(1) < .45]; own = np.concatenate([own, neck])  # neck and upper chest are the scanned head's, which no garment can hide
    if collar:
        at = at[(arm[at] < .5) & (P[at, 1] > b.joints[51, 1] - .13)]; sleeve = np.zeros(len(at), bool); own = neck
    for _ in range(2):
        idx, s = nearest(P[at], b.p, own); sleeve.any() and (idx.__setitem__(sleeve, (more := nearest(P[at][sleeve], b.p, tri))[0]), s.__setitem__(sleeve, more[1]))  # the arm says nothing about the trunk's cloth
        skin = (b.p[idx] * s[..., None]).sum(1); out = (N[idx] * s[..., None]).sum(1); out /= np.linalg.norm(out, axis=1, keepdims=True); g = ((P[at] - skin) * out).sum(1); near, i = cKDTree(P[at]).query(P[at], k=16); under = np.where(near < .006, g[i], -9).max(1) > g + .0004; want = np.where(under, least - .0022, least)  # of two layers the inner one stays the inner one
        lack = np.where((g < want) & (g > -.020), want - g, 0); move = out * lack[:, None]; w = np.exp(-(near / .012) ** 2); soft = (w[..., None] * move[i]).sum(1) / w.sum(1, keepdims=True); P[at] += np.where((lack > 0)[:, None], move, soft)


def bare(P, T, arm, b, form, uv):
    """Without sleeves: the armhole ends a finger below the armpit, its border and the straps lie on the skin."""
    J = b.joints; n = b.b; X = b.p[:n]; w = np.where(np.isin(b.c["bones"][:n], compose.ARMS), b.c["shares"][:n] / 65535, 0).sum(1); pit = X[(w > .35) & (w < .65) & (np.abs(X[:, 0]) > .08) & (X[:, 1] < J[51, 1])][:, 1].min(); one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); e = np.sort(np.stack([one[T], np.roll(one[T], -1, 1)], 2).reshape(-1, 2), 1); _, inv, c = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    rim = np.isin(one, e[c[inv.reshape(-1)] == 1]) & (np.abs(P[:, 0]) > .075) & (P[:, 1] > J[51, 1] - .26) & (P[:, 1] < J[51, 1] + .09); tri = b.c["skin_triangles"].astype(int).reshape(-1, 3); tri = tri[(tri < n).all(1)]; N = b.normals(b.p)
    for s in (1, -1):
        r = np.flatnonzero(rim & (P[:, 0] * s > 0)); y = P[r, 1]; up = max(0, pit - .026 - y.min()); lift = up * step(y.min() + .16, y.min(), y); d, i = cKDTree(P[r]).query(P, k=4); k = 1 / (d + 1e-3) ** 2; P[:, 1] += (k * lift[i]).sum(1) / k.sum(1) * step(.17, .0, d[:, 0]) * (P[:, 0] * s > 0)
        R, y0, dy, z0 = form; t = np.arctan2(P[:, 0], P[:, 2] - z0); far = np.hypot(P[:, 0], P[:, 2] - z0); m = step(.12, .07, d[:, 0]) * (P[:, 0] * s > 0) * step(J[51, 1] - .045, J[51, 1] - .090, P[:, 1]); need = far + np.maximum(read_off(R, y0, dy, P[:, 1], t) + .004 - far, 0) * m; P[:, 0] = np.sin(t) * need; P[:, 2] = z0 + np.cos(t) * need
        d = cKDTree(P[r]).query(P)[0]; m = np.flatnonzero((P[:, 0] * s > 0) & ((d < .05) | (P[:, 1] > J[51, 1] - .02))); idx, q = nearest(P[m], b.p, tri); skin = (b.p[idx] * q[..., None]).sum(1); out = (N[idx] * q[..., None]).sum(1); out /= np.linalg.norm(out, axis=1, keepdims=True); g = ((P[m] - skin) * out).sum(1); k = np.maximum(step(.05, .012, d[m]), step(J[51, 1] - .02, J[51, 1] + .03, P[m, 1])); near, j = cKDTree(P[m]).query(P[m], k=16); level = np.where(near < .012, g[j], -9).max(1)  # of its two layers the outer one lies at 5 mm, the turned one stays beneath it
        want = .0055 + np.clip(g - level, -.0030, 0); P[m] += out * ((np.minimum(g, want) - g) * k + np.maximum(0, want - .0008 - g))[:, None]
    near = (step(.13, .07, cKDTree(P[np.flatnonzero(rim)]).query(P)[0]) * step(J[51, 1] - .01, J[51, 1] - .05, P[:, 1]))[:, None]
    for _ in range(5 if uv is not None else 0):  # what was pushed together beside it lies flat again
        Q = P.copy(); settle(Q, T, uv, arm, 1.0); P += (Q - P) * near
    hole = lambda X: (np.abs(X[:, 0]) > .075) & (X[:, 1] > J[51, 1] - .26) & (X[:, 1] < J[51, 1] + .09); rims(P, T, 60, hole); keep = near * (cKDTree(P[np.flatnonzero(rim)]).query(P)[0] > 1e-4)[:, None]  # one curve all round, before and behind
    for _ in range(4 if uv is not None else 0):
        Q = P.copy(); settle(Q, T, uv, arm, 1.0); P += (Q - P) * keep
    Q = P.copy(); out_of_skin(Q, T, b, arm); P += (Q - P) * step(.004, .030, cKDTree(P[np.flatnonzero(rim)]).query(P)[0])[:, None]


LEGS = dict(trousers=.007, trousers_wide=.003, jeans=.008, jeans_slim=.004, joggers=.007)  # how deep the one soft break over the shoe is


def falls(name, folder=None):
    """A leg falls straight from the knee, breaks softly once over the shoe and ends level. What was too long of it had piled up in hard ledges when it was hung; that length is laid even, along the cloth's own thread, and
    the folds it had left in the picture go. A wide leg comes down to the sole."""
    f = os.path.join(folder or os.path.join(paths.PEOPLE, "outfits"), name + ".people"); h, a = pack.read(f); a = {k: np.array(v) for k, v in a.items()}
    if h.get("falls"):
        return
    T = a["index"].astype(int); used = np.zeros(len(a["uv"]), bool); used[T] = True; uv = a["uv"] / 65535; deep = LEGS[name]; laid = []  # behind it ends a finger over the ground, before on the instep, joggers at the ankle bone; the rest is settled on each person's shoe (compose.rest)
    for k, w in REF.items():
        if "fit_" + k not in a:
            continue
        b = compose.Body(compose.cast()[w]["appearance"]); P = np.asarray(compose.garment_points(a, h, k, b)).copy(); was = P.copy(); S = b.joints[43, 1] / .84; one = np.unique(np.round(P, 5), axis=0, return_inverse=True)[1].reshape(-1); comp = connected_components(coo_matrix((np.ones(3 * len(T)), (T.ravel(), np.roll(T, -1, 1).ravel())), (len(P),) * 2), directed=False)[1]
        for s, knee in ((1, 3), (-1, 4)):
            y1 = b.joints[knee, 1] - .015 * S; leg = np.flatnonzero(used & (P[:, 0] * s > 0) & (P[:, 1] < y1 + .06 * S)); y = P[leg, 1]; low = y.min(); at_top = leg[np.abs(y - y1) < .03 * S]; ends = leg[y < low + .05 * S]; c1, c0 = P[at_top][:, [0, 2]].mean(0), P[ends][:, [0, 2]].mean(0); line = lambda q: c0 + (c1 - c0) * np.clip((q - low) / (y1 - low), 0, 1)[:, None]
            goal = b.joints[knee + 4, 1] + .016 * S if name == "joggers" else {"trousers_wide": .016, "jeans_slim": .045}.get(name, .026) * S; y_new = np.full(len(P), np.nan)
            for z in np.unique(comp[leg]):  # each flat piece: where it lies along the thread
                m = leg[comp[leg] == z]; t = m[np.abs(P[m, 1] - y1) < .03 * S]
                if len(t) < 4 or np.ptp(P[m, 1]) < .15 * S:
                    continue
                v = uv[m, 1]; e = m[P[m, 1] < P[m, 1].min() + .04 * S]; up = np.sign(uv[t, 1].mean() - uv[e, 1].mean()); v_end = v.min() if up > 0 else v.max(); v_top = np.polyval(np.polyfit(P[t, 1], uv[t, 1], 1), y1); y_new[m] = goal + (v - v_end) / (v_top - v_end) * (y1 - goal)
            known = leg[np.isfinite(y_new[leg])]; rest = leg[~np.isfinite(y_new[leg])]; near, i = cKDTree(P[known]).query(P[rest], k=4); wt = 1 / (near + 1e-3) ** 2; y_new[rest] = P[rest, 1] + (wt * (y_new[known][i] - P[known, 1][i])).sum(1) / wt.sum(1)
            ring = P[:, [0, 2]] - line(P[:, 1]); t = np.arctan2(ring[:, 0], ring[:, 1]); r = np.hypot(*ring.T); near, i = cKDTree(P[leg]).query(P[leg], k=12); inner = np.where(near < .009, r[leg][i], 0).max(1) - r[leg]; layer = np.where((P[leg, 1] < low + .06 * S) & np.isin(leg, rest) & (inner > .0004), .0022, 0)
            q = np.stack([np.sin(t) * .10, np.cos(t) * .10, y_new], 1); outer = leg[layer < .0010]; near, i = cKDTree(q[outer]).query(q[leg], k=min(260, len(outer))); wt = np.exp(-(near / .042) ** 2) + 1e-9; even = (wt * r[outer][i]).sum(1) / wt.sum(1)
            up = (y_new[leg] - goal) / S; front = np.cos(t[leg]); soft = np.maximum(front, 0) ** 1.5 if name != "joggers" else .6 + .4 * front; even = even + deep * S * soft * (np.exp(-((up - .050) / .020) ** 2) - .7 * np.exp(-((up - .092) / .022) ** 2)); on = step(y1 + .01 * S, y1 - .09 * S, P[leg, 1]); new_r = even - layer; new_r = new_r + (np.minimum(r[leg], .056 * S) - new_r) * step(.080, .055, up) if name == "joggers" else new_r; y_ = y_new[leg] + dict(joggers=0, trousers_wide=.022, jeans_slim=.018).get(name, .040) * (front + 1) / 2 * step(.18, .0, up) * S; c = line(y_); X = np.stack([c[:, 0] + np.sin(t[leg]) * new_r, y_, c[:, 1] + np.cos(t[leg]) * new_r], 1); P[leg] += (X - P[leg]) * on[:, None]; laid.append(leg[on > .5])
            if name == "jeans_slim":  # tight cloth: the creases behind the thigh stay in the picture, its outline is even
                hip = b.joints[knee + 40]; k1 = b.joints[knee]; m = np.flatnonzero(used & (P[:, 0] * s > 0) & (P[:, 1] < hip[1] + .02 * S) & (P[:, 1] > k1[1] - .14 * S)); e = np.clip((P[m, 1] - k1[1]) / (hip[1] - k1[1]), -.4, 1)[:, None]; c = (k1 + (hip - k1) * e)[:, [0, 2]]; ring = P[m][:, [0, 2]] - c; t = np.arctan2(ring[:, 0], ring[:, 1]); r = np.hypot(*ring.T); q = np.stack([np.sin(t) * .08, np.cos(t) * .08, P[m, 1]], 1); near, i = cKDTree(q).query(q, k=90); wt = np.exp(-(near / .024) ** 2); even = (wt * r[i]).sum(1) / wt.sum(1); wt = wt * (np.abs(r[i] - even[:, None]) < .010) + 1e-9; even = (wt * r[i]).sum(1) / wt.sum(1)
                move = np.clip(even - r, -.008, .008) * step(hip[1] - .01 * S, hip[1] - .07 * S, P[m, 1]) * step(k1[1] - .14 * S, k1[1] - .09 * S, P[m, 1]); P[m, 0] += np.sin(t) * move; P[m, 2] += np.cos(t) * move
        rims(P, T, 12, lambda X: X[:, 1] < X[:, 1].min() + .10 * S)
        first = np.unique(one, return_index=True)[1][one]; P = np.where(np.isfinite(P[first]).all(1)[:, None], P[first], P); a["fit_" + k] = a["fit_" + k] * h["step"] + P - was; print(name, k, "laid even below the knee, up to %.0f mm" % (np.linalg.norm(P - was, axis=1).max() * 1000), flush=True)
    fits = [k for k in REF if "fit_" + k in a]; h["step"] = float(max(np.abs(a["fit_" + k]).max() for k in fits) / 32700)
    for k in fits:
        a["fit_" + k] = np.round(a["fit_" + k] / h["step"]).astype("i2")
    # the picture there keeps its seams and no folds
    under = np.zeros(len(uv), bool); under[np.concatenate(laid)] = True; I, D = (cv2.imread(f[:-7] + e, cv2.IMREAD_UNCHANGED).astype("f4") for e in ("_fold.png", "_info.png")); size = I.shape[0]; px = h["metres"] / size; M = np.zeros((size, size), "u1")
    for q in np.round(np.stack([uv[T[under[T].all(1)]][..., 0], 1 - uv[T[under[T].all(1)]][..., 1]], 2) * size).astype("i4"):
        cv2.fillConvexPoly(M, q, 255)
    M = cv2.GaussianBlur(cv2.dilate(M, np.ones((5, 5))).astype("f4") / 255, (0, 0), .010 / px)[..., None]; far = np.clip((D[..., 1] / 255 * .025 - .004) / .006, 0, 1)[..., None]; v = I[..., 1:3] / 127.5 - 1; v *= 1 - .92 * M * far; v -= cv2.GaussianBlur(v, (0, 0), .006 / px) * .9 * M * (1 - far); I[..., 1:3] = v * 127.5 + 127.5; I[..., 0] = np.sqrt(np.maximum(1 - (v ** 2).sum(2), .05)) * 127.5 + 127.5; D[..., 2:3] += (np.maximum(D[..., 2:3], 236) - D[..., 2:3]) * M
    cv2.imwrite(f[:-7] + "_fold.png", np.clip(np.round(I), 0, 255).astype("u1")); cv2.imwrite(f[:-7] + "_info.png", np.clip(np.round(D), 0, 255).astype("u1")); h.pop("arrays"); pack.write(f, a, falls=True, **h)


def narrower(f, h, a, T, P, r, slow, goal, on, keep, trunk):
    """The pieces grow narrower where cloth was taken out, and their picture with them."""
    uv = a["uv"].astype(float) / 65535; m = h["metres"]; pics = {e: cv2.imread(f[:-7] + e, cv2.IMREAD_UNCHANGED) for e in ("_fold.png", "_info.png")}; size = pics["_fold.png"].shape[0]; row = 1 - (np.arange(size) + .5) / size
    for k in panels(uv, T, trunk, P):
        v = uv[k, 1]; lo, hi = uv[k, 0].min(), uv[k, 0].max(); mid = (lo + hi) / 2; bins = np.linspace(v.min(), v.max(), 41); g = np.clip(np.digitize(v, bins) - 1, 0, 39); ratio = (slow[k] + (goal[k] - slow[k]) * on[k]) / np.maximum(slow[k], 1e-3); mean = np.array([ratio[g == e].mean() if (g == e).any() else np.nan for e in range(40)]); ok = np.isfinite(mean); at = (bins[1:] + bins[:-1]) / 2; mean = np.minimum(1, gaussian_filter1d(np.interp(at, at[ok], mean[ok]), 1.2, mode="nearest"))
        narrow = lambda q_: np.interp(q_, at, mean); uv[k, 0] = mid + (uv[k, 0] - mid) * narrow(v); rows = np.flatnonzero((row > v.min() - .004 / m) & (row < v.max() + .004 / m)); c0, c1 = max(0, int((lo - .004 / m) * size)), min(size - 1, int((hi + .004 / m) * size)); X = np.arange(c0, c1 + 1); s = narrow(row[rows])[:, None]; from_x = np.clip(mid * size + (X[None] + .5 - mid * size) / s - .5, c0, c1).astype("f4"); from_y = np.repeat(rows[:, None], len(X), 1).astype("f4")
        for I in pics.values():
            I[rows[0]:rows[-1] + 1, c0:c1 + 1] = cv2.remap(I.copy(), from_x, from_y, cv2.INTER_LINEAR)
        # folds that became shallower turn the light less
        o = np.argsort(v); calm = 1 - .8 * (1 - keep) * np.interp(row[rows], v[o], gaussian_filter1d(on[k][o], 9)) if keep else np.full(len(rows), .05); part = pics["_fold.png"][rows[0]:rows[-1] + 1, c0:c1 + 1]; part[..., 1:3] = np.clip(np.round(127.5 + (part[..., 1:3].astype(float) - 127.5) * calm[:, None, None]), 0, 255)
    a["uv"] = np.clip(np.round(uv * 65535), 0, 65535).astype("u2")
    for e, I in pics.items():
        cv2.imwrite(f[:-7] + e, I)


if __name__ == "__main__":
    for name in sys.argv[1:] or [*KIND, *LEGS]:
        falls(name) if name in LEGS else take_in(name)
