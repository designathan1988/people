"""From flat pieces to a garment that has hung on a standing person: sewn, draped on the measuring pose, tied to the body, then hung again with the arms down.

What people see all day is somebody standing or walking with the arms down, so that is where the cloth falls; the measuring pose gets what the bones make of it going back."""
import numpy as np
from scipy.spatial import cKDTree

import core
import drape
import sewing as sw
from cloth import adjacency, evened, unit
from tailor import Piece, step

CLOTH = dict(jersey=dict(bend=.050, soft=.45, mu=.35, gap=.0028), poplin=dict(bend=.06, soft=.75, mu=.30, gap=.0030), denim=dict(bend=.30, soft=.85, mu=.45, gap=.0040), wool=dict(bend=.14, soft=.7, mu=.40, gap=.0040), knit=dict(bend=.12, soft=.45, mu=.5, gap=.0060), fleece=dict(bend=.18, soft=.55, mu=.45, gap=.0060), satin=dict(bend=.012, soft=.6, mu=.15, gap=.0046), coat=dict(bend=.42, soft=.85, mu=.40, gap=.0125), lined=dict(bend=.10, soft=.65, mu=.35, gap=.0075, rim=.0040), bare=dict(bend=.02, soft=.45, mu=.35, gap=.0050, rim=.0065), sport=dict(bend=.055, soft=.55, mu=.25, gap=.0030))


def few(W):
    """At most four bones a point, as the files keep them."""
    o = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, o, 1); w = np.where(w < .02, 0, w); w = np.round(w / w.sum(1, keepdims=True) * 255); w[:, 0] += 255 - w.sum(1); out = np.zeros_like(W); np.put_along_axis(out, o, w / 255, 1); return out


def broad(p, t, x, wave):
    """Evened twice: once leaves a point where the field is highest."""
    return evened(p, t, evened(p, t, x, wave * .7), wave * .7)


def chest(d, p, child):
    """Where cloth lies on the front of the chest, 0 to 1."""
    S = d.S; tip = d.body[8441:8466].mean(0); front = step(d.J["neck"][2] - .01 * S, d.J["neck"][2] + .03 * S, p[:, 2]); side = np.abs(p[:, 0])
    if not child:
        return step(.110 * S, .025 * S, np.hypot(side - abs(tip[0]), p[:, 1] - tip[1])) * front
    return step(abs(tip[0]) + .085 * S, abs(tip[0]) + .040 * S, side) * step(tip[1] - .150 * S, tip[1] - .080 * S, p[:, 1]) * step(tip[1] + .110 * S, tip[1] + .060 * S, p[:, 1]) * front


def calm(d, p, t, own=None):
    """Over the chest cloth shows only cloth. On adults the peak where it is pulled over the bust becomes a broad form; `own` is a child's own fall: the whole front lies plain, nothing of the first body's shape comes along."""
    k = chest(d, p, own is not None); x = p + (broad(p, t, p if own is None else own, (.13 if own is None else .30) * d.S) - p) * k[:, None]
    # then it stands off the body again, all of the front together, as over a lining
    S = d.S; tip = d.body[8441:8466].mean(0); h, m = d.off(x); lack = float(np.clip(.0065 - h, 0, .04)[k > .25].max(initial=0)); away = np.hypot(np.maximum(np.abs(p[:, 0]) - abs(tip[0]), 0), np.where(p[:, 1] > tip[1], 1.5, .8) * (p[:, 1] - tip[1]))
    wide = step(.200 * S, .050 * S, away) * step(d.J["neck"][2] - .03 * S, d.J["neck"][2] + .03 * S, p[:, 2]); return x + unit(broad(p, t, m, .20 * S)) * (lack * wide)[:, None]


class Worn(drape.Sewn):
    """A sewn garment on a dummy, with what sewing.Garment asks of a piece."""

    def __init__(self, d, pieces, seams, cloth, slot, h=.0150, fine=1, weights=None, stiff=None, pins=None, waves=(300, 500, 500, 350, 700), wide=1.0, soft=6, calf=True, arms=1.0, pad=None):
        super().__init__(pieces, seams, h); self.d, self.cloth, self.slot, self.fine, self.pins, self.weights_, self.waves, self.wide, self.soft_, self.calf_ = d, dict(cloth), slot, fine, pins, weights, waves, wide, soft, calf
        self.arms_, self.pad = arms, pad
        if stiff:
            names = {n: v for n, v in stiff.items()}
            def zone(s):
                k = np.zeros(len(s.p)); v = np.array([names.get(s.names[i].rsplit("_", 1)[0] if s.names[i] not in names else s.names[i], 0.0) for i in s.piece]); np.maximum.at(k, s.t.reshape(-1), np.repeat(v, 3)); return k
            self.cloth["stiff"] = zone
        if pad:  # canvas and wadding: the shoulder and the head of the sleeve do not fold
            def canvas(s):
                line = np.concatenate([v for k, v in s.edge.items() if k[0] == "front" and k[1].startswith("sh_")]); far = cKDTree(s.p[line]).query(s.p)[0]; return 1.4 * step(.085 * d.S, .035 * d.S, far)
            self.cloth["stiff"] = canvas
        if cloth is CLOTH["bare"] or cloth is CLOTH["lined"]:  # straps lie on the shoulder blades and move with them
            self.soft_ = 2
        self.first()

    def pin(self):
        return (None, None) if self.pins is None else self.pins(self)

    def first(self):
        a = self.waves; B = drape.Body(self.d, 0.0, self.pad); one = dict(self.cloth, gap=max(self.cloth["gap"], .004))
        drape.settle(self, B, a[0], dict(one, mu=.1), g=0, thick=False, most=.004, damp=.96); k, h = self.pin(); drape.settle(self, B, a[1], one, pin=k, home=h, most=.0025)
        self.finer(); self.v = None; k, h = self.pin(); drape.settle(self, B, a[2], self.cloth, pin=k, home=h); self.bind()
        for _ in range(self.fine - 1):
            self.finer()
        self.fall(self.p.copy(), a[3], a[4])
        if self.slot != "bottom":
            self.p = calm(self.d, self.p, self.t)

    def bind(self):
        """Which places of the body each point follows, and which bones."""
        class o: pass
        g = o(); g.slot = self.slot; q = o(); q.d, q.p, q.t, q.arm, q.shell, q.extra = self.d, self.p, self.t, (self.arm > .5) * 1.0, self.p, np.zeros(len(self.p), bool)
        if self.weights_:
            q.weights = self.weights_
        sw.Garment.tie(g, q, self.soft_, self.calf_); self.M, self.W = g.M, g.W

    def fall(self, p, mid, end):
        """From the measuring pose to the stance, the cloth going along; self.p ends in the measuring pose again."""
        W = self.W = few(self.W); self.shell = p.copy(); d = self.d; last = None
        down = getattr(self, "arms_", 1.0)  # how far the arms come down: under a long coat's hem sleeves that press on its sides would fold them
        for k, n in ((.35 * down, mid), (.70 * down, mid), (down, end)):
            m = drape.matrices(d.ref, k); self.p = drape.bent(p if last is None else drape.straight(self.p, W, last), W, m); self.v = None; a, h = self.pin(); drape.settle(self, drape.Body(d, k, self.pad), n, self.cloth, pin=a, home=h, g=1.0 if k < down else 1.15); last = m
        self.hung = self.p.copy(); self.p = drape.straight(self.p, W, last); return self

    def dress(self, turn=.008, zones=None, marks=None):
        """Ready for sewing.Garment. zones: piece -> which of the three colours; marks(piece, places on it) -> (distance to a sewn line, how far the cloth stands out[, colour])."""
        n = len(self.p); self.arm = (self.arm > .5) * 1.0; self.w = np.zeros((n, 1)); self.shell = self.p.copy(); self.extra = np.zeros(n, bool); self.marks = marks
        if zones:
            z = np.zeros(n)
            for i, name in enumerate(self.names):
                z[np.unique(self.t[self.piece == i])] = np.maximum(z[np.unique(self.t[self.piece == i])], next((v for k, v in zones.items() if name.startswith(k)), 0))
            self.zone = z
        sw.hems(self, turn=min(turn, .007), inside=.0042)
        if zones:
            self.zone = np.r_[self.zone, self.zone[self.turned_from]]
        return self

    def graded(self, p, size):
        """The flat pieces and the first places for the body now in self.d. A child's size is not a small adult's: its neck line ends at the collar bones and its armholes sit high, whatever the adult's cut."""
        flat = self.flat * size; d, S = self.d, self.d.S
        if d.ref not in (6, 7, 14, 15) or self.slot == "bottom":
            return flat, p
        t = self.t[self.hem_of < 0]; rise = np.zeros(len(p)); names = np.array(self.names)[self.piece]; bare = not any(n.startswith("sleeve") for n in self.names); quads, _ = sw.headfit_quads(); never = d.body[quads[core.always_clothed()]].mean(1); flat = flat.copy()
        for part in ("front", "back"):
            f = np.flatnonzero(names == part); at = np.full((len(p), 2), np.nan); at[t[f]] = flat[f]; field = np.zeros((len(p), 2)); done = []
            neck = np.unique(np.concatenate([v for k, v in self.edge.items() if k[0] == part and k[1].startswith("neck")] or [np.zeros(0, int)])); high = d.J["clavicle_l"][1] + (.010 if part == "front" else .035) * S
            if len(neck):
                y = at[neck, 1]; up = high - p[neck, 1].min()
                if up > .004 and np.ptp(y) < .20:
                    done.append((neck, np.minimum(up, .90 * np.ptp(y)) * (y.max() - y) / np.ptp(y)))
            if bare:
                side = never[np.abs(never[:, 0]) > .100 * S][:, 1].max() + .004; pit = d.body[:len(d.arm0)][(d.arm0 > .35) & (d.arm0 < .65)]; side = min(side, pit[np.abs(pit[:, 0]) > .08 * S][:, 1].min() - .010)  # never up into the armpit
                for e in ("arm_a", "arm_b"):
                    a = np.unique(self.edge[part, e]); y = at[a, 1]; up = side - p[a, 1].min()
                    if up > .002:
                        low_ = (y.max() - y) / np.ptp(y); done.append((a, np.minimum(up, .28 * np.ptp(y)) * low_ * (2 - low_)))  # the whole lower bow rises, not its corner at the side seam
            mine = np.flatnonzero(~np.isnan(at[:, 0])); go = np.zeros(len(mine)); sure = np.zeros(len(mine))
            for ids, v in done:
                dd, i = cKDTree(at[ids]).query(at[mine], k=4); w = 1 / (dd + 1e-4) ** 2; k = step(.170 * S, 0, dd[:, 0]); near = 1 / (dd[:, 0] + .004); go += (w * v[i]).sum(1) / w.sum(1) * k * near; sure += near
            if done:
                field[mine, 1] = go / np.maximum(sure, 1e-9); flat[f] += field[t[f]]; rise = np.maximum(rise, field[:, 1])
        if not rise.any():
            return self.flat * size, p
        rib = np.array([n in ("rib",) for n in names])
        if rib.any():  # the band round the neck goes along and is as much shorter
            old = np.unique(np.concatenate([v for k, v in self.edge.items() if k[0] in ("front", "back") and k[1].startswith("neck")])); b = np.unique(t[rib]); rise[b] = np.maximum(rise[b], rise[old][cKDTree(p[old]).query(p[b])[1]])
            long = lambda F: np.linalg.norm(F[:, 0] - F[:, 1], axis=1); e = np.isin(t, old); one = ~rib & (e[:, 0] & e[:, 1]); flat[rib, :, 0] *= long(flat[one]).sum() / max(long(self.flat[one] * size).sum(), 1e-9)
        _, m = d.off(p); up = unit(np.array([0, 1.0, 0]) - m * m[:, 1:2]); return flat, p + up * rise[:, None]

    def clear(self, x, p, t):
        """Off the skin everywhere: let out as a whole over a chest that is fuller than the first body's, then place by place."""
        n, S = len(x), self.d.S; need = np.full(n, self.cloth["gap"] * 1.05)
        if self.cloth.get("rim"):
            hole = np.concatenate([v for k, v in self.edge.items() if k[1] in ("arm_a", "arm_b")]); need += self.cloth["rim"] * .7 * np.clip(1 - cKDTree(p[hole]).query(p)[0] / .055, 0, 1)
        e = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0); reach = int(np.ceil(.040 * S / np.linalg.norm(p[e[:, 0]] - p[e[:, 1]], axis=1).mean()))
        for _ in range(2):  # widened first, then rounded: a lift that follows the shortfall itself would copy the form beneath
            h, m = self.d.off(x); lift = np.clip(need + .001 - h, 0, .05) * (h > -.05)
            for _ in range(reach):
                a = lift[e[:, 0]].copy(); np.maximum.at(lift, e[:, 0], lift[e[:, 1]]); np.maximum.at(lift, e[:, 1], a)
            x = x + unit(broad(p, t, m, .20 * S)) * broad(p, t, lift[:, None], .13 * S)
        A = adjacency(t, n); child = self.d.ref in (6, 7, 14, 15); free = 1.0
        if self.slot != "bottom":  # over the chest only as a whole: place by place the cloth would take on what lies beneath
            k = chest(self.d, x, child); free = 1 - k; h, m = self.d.off(x); deep = np.clip((need - h)[k > .5].max(initial=0), 0, .012); wide = broad(p, t, np.minimum(k * 1.6, 1)[:, None], .10 * S); x = x + unit(broad(p, t, m, .20 * S)) * wide * deep
        for _ in range(4):
            h, m = self.d.off(x); low = np.clip(need - h, 0, .02) * (h > -.03) * free
            for _ in range(3):
                low = np.maximum(low, .8 * (A @ low) * free)
            x = x + m * low[:, None]
        return x

    def hang_on(self, size):
        """The same garment graded to the body now in self.d: it hangs there from its places in the measuring pose; the turned edges go along."""
        n = len(self.W); p, turned = self.p, self.turned_from; way = p[n:] - p[turned]; bare = Worn.__new__(Worn); bare.__dict__.update({k: v for k, v in self.__dict__.items() if k not in ("pull", "v")})
        flat, first = self.graded(p[:n], size); bare.t, bare.p, bare.flat, bare.pull, bare.v = self.t[self.hem_of < 0], first.copy(), flat, None, None; bare.fall(first.copy(), 250, 600)
        # its folds stay those of the first body, for the picture shows them; from the new fall comes only how it hangs as a whole
        x = first + evened(p[:n], bare.t, bare.p - first, .17 * self.d.S)
        x = self.clear(x, p[:n], bare.t)
        if self.slot != "bottom":
            x = calm(self.d, x, bare.t, self.clear(bare.p, bare.p, bare.t) if self.d.ref in (6, 7, 14, 15) else None)
        self.p = np.concatenate([x, x[turned] + way]); self.shell = self.p

    loop = Piece.loop
