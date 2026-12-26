"""The sixteen bodies on real measures. The game keeps every joint where it is; what lies round the joints is ours, and MakeHuman's limbs, hands and heads
are smaller than those of people: compared with ANSUR II (6,068 adults) and Snyder 1977 (children) by studio/tools/measure_people.py.

Every factor below is real / ours, for people of that height and weight, as that program printed it before the correction."""
import functools

import numpy as np

import bodies
import core
import mh

# along the bone: share of its length -> how much wider round its axis
ROUND = dict(
    m=dict(upperarm=[(0, 1), (.6, 1), (1, 1.07)], forearm=[(0, 1.07), (.25, 1.12), (.6, 1.15), (1, 1.17)], hand=[(0, 1.15), (.35, 1.05), (1, 1.02)], calf=[(0, 1), (.3, .95), (.7, .97), (1, .98)], neck=[(0, 1.02), (.5, 1.04), (1, 1.02)]),
    f=dict(upperarm=[(0, 1), (.6, 1.02), (1, 1.07)], forearm=[(0, 1.07), (.25, 1.10), (.6, 1.15), (1, 1.20)], hand=[(0, 1.18), (.35, 1.12), (1, 1.10)], finger=[(0, 1.10), (1, 1.10)], calf=[(0, 1), (.45, .99), (.75, 1.09), (1, 1.15)], neck=[(0, 1.01), (.5, 1.03), (1, 1.01)]),
    b=dict(upperarm=[(0, 1), (.6, .98), (1, 1.06)], forearm=[(0, 1.06), (.25, 1.08), (.6, 1.13), (1, 1.18)], hand=[(0, 1.16), (.35, 1.04), (1, 1.02)], calf=[(0, 1), (.3, .97), (1, 1)]),
    g=dict(upperarm=[(0, 1), (.6, 1.02), (1, 1.08)], forearm=[(0, 1.08), (.25, 1.12), (.6, 1.18), (1, 1.26)], hand=[(0, 1.22), (.35, 1.12), (1, 1.10)], finger=[(0, 1.10), (1, 1.10)], calf=[(0, 1), (.45, 1), (.75, 1.06), (1, 1.12)]))
HEAD = dict(m=1.01, f=1.05, b=1.02, g=1.065)
FOOT = dict(m=(1.02, 1.02), f=(1.135, 1.05), b=(1.06, 1.03), g=(1.14, 1.06))  # long, wide
TIP = dict(m=1.0, f=1.30, b=1.0, g=1.30)  # what stands before the last joint of a finger
CHEST = dict(m=.97, f=1.0, b=.93, g=1.0)  # half of the excess: the rest is the build of these bodies
ENDS = dict(upperarm="forearm", forearm="hand", hand="middle_01", calf="foot", neck="head")


def kind(ref):
    b = mh.skeleton()["bodies"][ref]; return {"m": "b", "f": "g"}[b["sex"]] if b["age"] == "child" else b["sex"]


@functools.lru_cache(None)
def field(ref, key):
    """For each point: a matrix and a shift, so that every shape of this body changes alike."""
    base = _base[ref]; k = kind(ref); J = {n: np.array(v, float) for n, v in mh.skeleton()["bodies"][ref]["joints_m"].items()}; names = mh.bone_names(); bones, share = core.point_weights(); n = len(base); W = np.zeros((n, len(names))); np.put_along_axis(W, bones[:n].astype(int), share[:n], 1)
    A = np.tile(np.eye(3), (n, 1, 1)); b = np.zeros((n, 3)); one = np.eye(3); S = J["neck"][1] / 1.367

    def add(w, M, o):  # w * (M - 1) about o
        D = (M - one) * w[:, None, None]; A[:] += D; b[:] -= np.einsum("nij,j->ni", D, o)

    for bone, f in ROUND[k].items():
        for c in ("",) if bone == "neck" else ("_l", "_r"):
            if bone == "finger":
                for g in ("thumb", "index", "middle", "ring", "pinky"):
                    for i in (1, 2, 3):
                        o = J[f"{g}_0{i}{c}"]; e = J[f"{g}_0{min(i + 1, 3)}{c}"] if i < 3 else 2 * o - J[f"{g}_02{c}"]; u = (e - o) / np.linalg.norm(e - o); r = one - np.outer(u, u); x = 0 if i < 3 else TIP[k] - 1; add(W[:, names.index(f"{g}_0{i}{c}")], (np.outer(u, u) * (1 + x) + r * f[0][1])[None], o)
                continue
            o, e = J[bone + c], J[ENDS[bone] + c]; l = np.linalg.norm(e - o); u = (e - o) / l; t = (base - o) @ u / l; g = np.interp(t, *zip(*f)); r = one - np.outer(u, u); add(W[:, names.index(bone + c)], np.outer(u, u)[None] + r[None] * g[:, None, None], o)
    for c in ("_l", "_r"):
        o = J["foot" + c]; way = J["toe" + c] - o; way[1] = 0; way /= np.linalg.norm(way); side = np.cross([0, 1.0, 0], way); up = np.array([0, 1.0, 0]); long, wide = FOOT[k]; M = np.outer(way, way) * long + np.outer(side, side) * wide + np.outer(up, up); low = np.clip((o[1] + .01 * S - base[:, 1]) / (.05 * S), 0, 1); w = W[:, names.index("foot" + c)] * low + W[:, names.index("toe" + c)]; add(w, M[None], o * [1, 0, 1])
    if CHEST[k] != 1:
        w = sum(W[:, names.index(x)] for x in ("spine_02", "spine_03")); o = (J["spine_03"] + J["neck"]) / 2; M = np.diag([CHEST[k], 1, CHEST[k]]); add(w, M[None], np.array([0, 0, J["spine_03"][2] + .02 * S]))
    return A, b


_base = {}


def head(ref, face):
    """The scanned head, larger about the joint it turns on; where it yields to the neck it stays."""
    o = np.array(mh.skeleton()["bodies"][ref]["joints_m"]["head"], float); g = core.grow(bodies.neck_tie()["give"][:, None]); return o + (face - o) * (1 + (HEAD[kind(ref)] - 1) * (1 - g))


def measured(ref, p):
    """The points of any shape of body `ref`, on real measures."""
    A, b = field(ref, 0); return np.einsum("nij,nj->ni", A, p) + b


def begin(ref, p):
    _base[ref] = p.copy()
