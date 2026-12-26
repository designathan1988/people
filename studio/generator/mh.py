"""The MakeHuman base mesh (hm08, CC0 data of MPFB): shape targets, joints, weights and proxies bound to its surface.

Metres, Y up, the person looks to +Z, its left is +X."""
import functools
import gzip
import json
import os

import numpy as np

import paths

BODY_VERTS = 13380
TARGETS = os.path.join(paths.MPFB, "targets")
RACES = ("african", "asian", "caucasian")


def read_obj(path):
    """Points, texture points, faces (quads, a triangle repeats its last corner), texture faces, group of each face."""
    v, vt, fv, ft, groups, group = [], [], [], [], [], ""
    for line in open(path, encoding="utf8", errors="replace"):
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("g "):
            group = line[2:].strip()
        elif line.startswith("f "):
            corners = [c.split("/") for c in line.split()[1:]]
            pairs = [(int(c[0]) - 1, int(c[1]) - 1 if len(c) > 1 and c[1] else 0) for c in corners]
            if len(pairs) > 4:
                fans = [[pairs[0], pairs[i], pairs[i + 1]] for i in range(1, len(pairs) - 1)]
            else:
                fans = [pairs]
            for p in fans:
                p = p + [p[-1]] * (4 - len(p))
                fv.append([a for a, _ in p])
                ft.append([b for _, b in p])
                groups.append(group)
    return np.array(v), np.array(vt or [[0, 0]]), np.array(fv), np.array(ft), np.array(groups)


@functools.lru_cache(None)
def base():
    v, vt, fv, ft, groups = read_obj(os.path.join(paths.MPFB, "3dobjs", "base.obj"))
    return dict(v=v / 10, vt=vt, fv=fv, ft=ft, groups=groups)


@functools.lru_cache(4096)
def target(name):
    path = os.path.join(TARGETS, name + ".target.gz")
    out = np.zeros((len(base()["v"]), 3))
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    rows = [l.split() for l in gzip.open(path, "rt") if l.strip() and not l.startswith("#")]
    if rows:
        a = np.array(rows, float)
        out[a[:, 0].astype(int)] = a[:, 1:4] / 10
    return out


def _mix(value, stops):
    """Linear weights of `value` among named stops."""
    for (a, na), (b, nb) in zip(stops, stops[1:]):
        if value <= b:
            t = np.clip((value - a) / (b - a), 0, 1)
            return [(n, w) for n, w in ((na, 1 - t), (nb, t)) if w > 1e-4]
    return [(stops[-1][1], 1.0)]


def macro(gender=0.5, age=0.5, muscle=0.5, weight=0.5, height=0.5, proportions=0.5, african=0.0, asian=0.0, caucasian=1.0):
    """The stack of macro targets of MakeHuman: a list of (target, weight). gender 0 is a woman, age .1875 a child of 11, .5 a youth, 1 an elder."""
    g = _mix(gender, [(0, "female"), (1, "male")])
    a = _mix(age, [(0, "baby"), (0.1875, "child"), (0.5, "young"), (1, "old")])
    m = _mix(muscle, [(0, "minmuscle"), (0.5, "averagemuscle"), (1, "maxmuscle")])
    w = _mix(weight, [(0, "minweight"), (0.5, "averageweight"), (1, "maxweight")])
    race = np.array([african, asian, caucasian], float)
    race /= race.sum()
    stack = []
    for gn, gw in g:
        for an, aw in a:
            for r, rw in zip(RACES, race):
                if rw > 1e-4:
                    stack.append((f"macrodetails/{r}-{gn}-{an}", rw * gw * aw))
            for mn, mw in m:
                for wn, ww in w:
                    k = gw * aw * mw * ww
                    stack.append((f"macrodetails/universal-{gn}-{an}-{mn}-{wn}", k))
                    if abs(height - 0.5) > 1e-4:
                        end = "maxheight" if height > 0.5 else "minheight"
                        stack.append((f"macrodetails/height/{gn}-{an}-{mn}-{wn}-{end}", k * abs(height - 0.5) * 2))
                    if abs(proportions - 0.5) > 1e-4:
                        end = "idealproportions" if proportions > 0.5 else "uncommonproportions"
                        stack.append((f"macrodetails/proportions/{gn}-{an}-{mn}-{wn}-{end}", k * abs(proportions - 0.5) * 2))
    return stack


def shape(extra=(), **parameters):
    v = base()["v"].copy()
    for name, w in list(macro(**parameters)) + list(extra):
        try:
            v += target(name) * w
        except FileNotFoundError:
            if "/universal" in name or name in dict(extra):
                raise
    return v


@functools.lru_cache(None)
def _joint_groups():
    b, rig = base(), json.load(open(os.path.join(paths.MPFB, "rigs", "standard", "rig.game_engine.json")))
    rig = rig.get("bones", rig)
    out = {}
    for bone, info in rig.items():
        rows = b["fv"][b["groups"] == info["head"]["cube_name"]]
        out[to_game(bone)] = np.unique(rows)
    return out


def to_game(name):
    """MPFB's game rig and the game's skeleton name a few bones differently."""
    name = name.replace("lowerarm", "forearm").replace("ball_", "toe_").replace("neck_01", "neck")
    return "root" if name == "Root" else name


def joints(v):
    out = {k: v[g].mean(0) for k, g in _joint_groups().items()}
    out["root"] = np.zeros(3)
    return out


@functools.lru_cache(None)
def skeleton():
    return json.load(open(os.path.join(paths.KIT, "reference", "skeleton.json"), encoding="utf8"))


def bone_names():
    return [b["name"] for b in skeleton()["bones"]]


def bone_parents():
    return [b["parent"] for b in skeleton()["bones"]]


@functools.lru_cache(None)
def weights():
    """Weights of every base point (helpers too) on the 53 bones, whole matrix."""
    raw = json.load(open(os.path.join(paths.MPFB, "rigs", "standard", "weights.game_engine.json")))["weights"]
    names = bone_names()
    w = np.zeros((len(base()["v"]), len(names)))
    for bone, rows in raw.items():
        if rows:
            a = np.array(rows, float)
            w[a[:, 0].astype(int), names.index(to_game(bone))] += a[:, 1]
    s = w.sum(1, keepdims=True)
    lost = s[:, 0] < 1e-6
    w[lost, names.index("root")] = 1
    return w / np.maximum(w.sum(1, keepdims=True), 1e-9)


def read_mhclo(path):
    """A proxy bound to the base mesh: three base points, their parts and an offset for each of its points."""
    refs, parts, offs, scale, name, on, delete, removing = [], [], [], {}, None, False, [], False
    for line in open(path, encoding="utf8", errors="replace"):
        s = line.split()
        if not s or s[0].startswith("#"):
            continue
        if s[0] == "obj_file":
            name = s[1]
        elif s[0] in ("x_scale", "y_scale", "z_scale"):
            scale["xyz".index(s[0][0])] = (int(s[1]), int(s[2]), float(s[3]))
        elif s[0] == "verts":
            on = True
        elif s[0] == "delete_verts":
            on, removing = False, True
        elif on and s[0].lstrip("-").isdigit():
            if len(s) == 1:
                refs.append([int(s[0])] * 3); parts.append([1, 0, 0]); offs.append([0, 0, 0])
            elif len(s) >= 9:
                refs.append([int(x) for x in s[:3]]); parts.append([float(x) for x in s[3:6]]); offs.append([float(x) for x in s[6:9]])
        elif removing:
            text = line.replace(" - ", "-").split()
            for t in text:
                if "-" in t:
                    a, b = t.split("-"); delete += range(int(a), int(b) + 1)
                elif t.isdigit():
                    delete.append(int(t))
        else:
            on = False
    v, vt, fv, ft, _ = read_obj(os.path.join(os.path.dirname(path), name))
    return dict(refs=np.array(refs), parts=np.array(parts), offsets=np.array(offs), scale=scale, vt=vt, fv=fv, ft=ft, delete=np.array(delete, int))


def fit_proxy(p, v):
    out = (v[p["refs"]] * p["parts"][:, :, None]).sum(1)
    s = np.ones(3) * 0.1
    for axis, (a, b, size) in p["scale"].items():
        s[axis] = abs(v[a, axis] - v[b, axis]) / size
    return out + p["offsets"] * s
