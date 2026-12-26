"""A small software renderer, only for looking at meshes while building them."""
import numba as nb
import numpy as np


@nb.njit(cache=True, fastmath=True)
def _fill(p, tri, uv, nor, tex, col, w, h, light):
    img = np.full((h, w, 3), 0.32); zb = np.full((h, w), 1e9)
    for t in range(len(tri)):
        a, b, c = tri[t]
        x0, y0, x1, y1, x2, y2 = p[a, 0], p[a, 1], p[b, 0], p[b, 1], p[c, 0], p[c, 1]
        d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(d) < 1e-9: continue
        lx, hx = max(0, int(np.floor(min(x0, x1, x2)))), min(w - 1, int(np.ceil(max(x0, x1, x2))))
        ly, hy = max(0, int(np.floor(min(y0, y1, y2)))), min(h - 1, int(np.ceil(max(y0, y1, y2))))
        for y in range(ly, hy + 1):
            for x in range(lx, hx + 1):
                k1 = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / d
                k2 = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / d
                k0 = 1 - k1 - k2
                if k0 < -1e-6 or k1 < -1e-6 or k2 < -1e-6: continue
                z = k0 * p[a, 2] + k1 * p[b, 2] + k2 * p[c, 2]
                if z >= zb[y, x]: continue
                r, g, bl, al = col[t, 0], col[t, 1], col[t, 2], 1.0
                if tex.shape[0] > 1 and col[t, 3] > 0:
                    u = (k0 * uv[t, 0, 0] + k1 * uv[t, 1, 0] + k2 * uv[t, 2, 0]) % 1.0
                    v = (1 - (k0 * uv[t, 0, 1] + k1 * uv[t, 1, 1] + k2 * uv[t, 2, 1])) % 1.0
                    q = tex[min(int(v * tex.shape[0]), tex.shape[0] - 1), min(int(u * tex.shape[1]), tex.shape[1] - 1)]
                    r *= q[0]; g *= q[1]; bl *= q[2]; al = q[3]
                if al < 0.4: continue
                n0 = k0 * nor[a, 0] + k1 * nor[b, 0] + k2 * nor[c, 0]
                n1 = k0 * nor[a, 1] + k1 * nor[b, 1] + k2 * nor[c, 1]
                n2 = k0 * nor[a, 2] + k1 * nor[b, 2] + k2 * nor[c, 2]
                m = 1 / (np.sqrt(n0 * n0 + n1 * n1 + n2 * n2) + 1e-9)
                if n2 < 0: m = -m
                s = max(0.0, (n0 * light[0] + n1 * light[1] + n2 * light[2]) * m) * 0.85 + 0.12 + 0.12 * (n1 * m * .5 + .5)
                zb[y, x] = z; img[y, x, 0] = r * s; img[y, x, 1] = g * s; img[y, x, 2] = bl * s
    return img


def normals(v, tri):
    n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    out = np.zeros_like(v)
    for k in range(3):
        np.add.at(out, tri[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def triangles(quads):
    a, b = quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]
    keep = quads[:, 2] != quads[:, 3]
    return np.concatenate([a, b[keep]]), np.concatenate([np.arange(len(quads)), np.flatnonzero(keep)])


def render(parts, yaw=0.0, pitch=0.0, center=(0, 0.9, 0), span=1.9, size=(500, 900), aa=2, light=(0.45, 0.55, 0.7)):
    """parts: list of dict(v, tri, color, and maybe uv per corner (t,3,2) with tex float rgba). Colours are linear-ish; returns uint8."""
    w, h = size[0] * aa, size[1] * aa
    c, s, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    r = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    out, depth = None, None
    texs = [p for p in parts if p.get("tex") is not None]
    light = np.array(light, float); light /= np.linalg.norm(light)
    allp, allt, allc, alln, alluv, off = [], [], [], [], [], 0
    # one texture at a time would need a shared z-buffer: textures are stacked into one tall picture instead
    size_t = 1024
    stack = np.ones((max(1, len(texs)) * size_t if texs else 1, size_t if texs else 1, 4), "f4")
    import cv2
    slot = 0
    for p in parts:
        v, tri = np.asarray(p["v"], float), np.asarray(p["tri"])
        n = p.get("n"); n = normals(v, tri) if n is None else n
        uv = np.zeros((len(tri), 3, 2)); flag = 0
        if p.get("tex") is not None:
            t = cv2.resize(p["tex"], (size_t, size_t), interpolation=cv2.INTER_AREA)
            stack[slot * size_t:(slot + 1) * size_t] = t
            uv = p["uv"].copy(); uv[..., 0] = np.clip(uv[..., 0], 0, .999)
            uv[..., 1] = 1 - ((1 - np.clip(uv[..., 1], .001, 1)) + slot) / len(texs)
            slot += 1; flag = 1
        allp.append((v - center) @ r.T); alln.append(n @ r.T); allt.append(tri + off); off += len(v)
        col = np.broadcast_to(np.asarray(p.get("color", (.75, .6, .52)), float), (len(tri), 3)); allc.append(np.concatenate([col, np.full((len(tri), 1), flag)], 1)); alluv.append(uv)
    q = np.concatenate(allp); k = h / span
    scr = np.stack([w / 2 + q[:, 0] * k, h / 2 - q[:, 1] * k, -q[:, 2]], 1)
    img = _fill(scr, np.concatenate(allt), np.concatenate(alluv), np.concatenate(alln), stack, np.concatenate(allc), w, h, light)
    img = img.reshape(h // aa, aa, w // aa, aa, 3).mean((1, 3))
    return (np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype("u1")
