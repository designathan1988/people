"""Is anybody bald? Dyes the hair green, takes pictures of every cut from the front, the side, above and behind, and measures where the hair
is seen to begin (centimetres of the scan, the pictures of real faces say 10.3 to 11.3 over the forehead) and how much scalp shines through behind the line.
Usage: python3 check_hairline.py [cut ...]   (a cut may be written cut:side, cut:fringe)"""
import copy
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "generator"))
import build_hair as bh
import compose
import pack
import paths

W, H, FAR, FOV = 520, 600, .86, 22
VIEWS = {"front": (0, 0), "side": (62, 0), "above": (0, 55), "behind": (180, 10)}
OUT = os.environ.get("OUT", os.path.join(paths.CACHE, "hairline"))


def shots(jobs):
    n, ps = 3, []
    for k in range(n):
        part = jobs[len(jobs) * k // n:len(jobs) * (k + 1) // n]
        if part:
            f = os.path.join(OUT, f"job{k}.json"); json.dump(dict(width=W, height=H, shots=part), open(f, "w")); ps.append(subprocess.Popen(["node", os.path.join(HERE, "shots.cjs"), f], stdout=subprocess.DEVNULL))
    for p in ps:
        p.wait()


def project(P, b, yaw, pitch, zoom):
    """Where points of the resting person fall on the picture, and which way they lie (camera of studio.js, view 'face')."""
    k = b.sh["head_scale"]; c = b.joints[11] + np.array([0, .040, .05]) * k; a, e = np.radians(yaw), np.radians(pitch); d = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]); eye = c + d * FAR * zoom * k
    x = np.array([np.cos(a), 0, -np.sin(a)]); y = np.cross(d, x); q = P - eye; z = -(q @ d); f = H / 2 / np.tan(np.radians(FOV) / 2)
    return np.stack([W / 2 + f * (q @ x) / z, H / 2 - f * (q @ y) / z], 1), d


def main():
    os.makedirs(OUT, exist_ok=True); book = json.load(open(os.path.join(bh.OUT, "hair.json"))); cast = json.load(open(os.path.join(paths.PEOPLE, "library", "cast.json")))["cast"]
    asked = sys.argv[1:] or [k + v for k, c in book.items() for v in ("", ":side", ":fringe") if not v or v[1:] in c]
    who = {"m": 8, "f": 0}; jobs, todo = [], []
    for name in asked:
        cut, _, kind = name.partition(":"); sex = "m" if book[cut].get("kind") == "short" or cut in ("side_part", "slick_back", "quiff", "fade", "buzz", "curtains", "mop", "curly_top") else "f"; p = copy.deepcopy(cast[who[sex]]["appearance"])
        p["hair"] = dict(style=cut, color="#00ff00", tip_color="#00ff00", grey=0, streaks=0, part="left" if kind == "side" else "middle", fringe=1 if kind == "fringe" else 0); p.setdefault("beard", {})["style"] = "none"; p["skin"] = dict(p.get("skin", {}), melanin=.35)
        for v, (yaw, pitch) in VIEWS.items():
            f = os.path.join(OUT, f"{cut}_{kind or 'plain'}_{v}.png"); jobs.append(dict(person=p, file=f, set=dict(yaw=yaw, pitch=pitch, zoom=1.1, view="face", clip=None, t=0, light="studio"))); todo.append((name, v, f, p, yaw, pitch))
    shots(jobs); own = pack.read(os.path.join(paths.PEOPLE, "library", "core.people"))[1]["own"].astype(float); bodies, said = {}, {}
    inside, skin = bh.inside(own), (own[:, 1] > -3)
    for name, v, f, p, yaw, pitch in todo:
        key = p["body"]
        if key not in bodies:
            bodies[key] = compose.Body(p)
        b = bodies[key]; P = b.p[:len(own)]; N = bh.unit(P - (b.joints[11] + np.array([0, .055, .0]))); q, d = project(P, b, yaw, pitch, 1.1); a = np.asarray(Image.open(f).convert("RGB")).astype(float); facing = N @ d
        green = lambda x, y: (a[y, x, 1] > 1.12 * a[y, x, 0]) & (a[y, x, 1] > 1.05 * a[y, x, 2])
        ok = (q[:, 0] > 2) & (q[:, 0] < W - 3) & (q[:, 1] > 2) & (q[:, 1] < H - 3) & (facing > .25) & skin; i = np.flatnonzero(ok); g = green(q[i, 0].astype(int), q[i, 1].astype(int)); r = said.setdefault(name, {})
        if v == "front" and not name.endswith("fringe"):
            line = []
            for x in (-4, -2, 0, 2, 4):
                m = (np.abs(own[i, 0] - x) < .45) & (own[i, 2] > 2); h = own[i, 1][m]; w = g[m]; best = 14.5
                for y in np.arange(8.5, 14.5, .1):
                    n = (h > y - .3) & (h < y + .3)
                    if n.sum() > 2 and w[n].mean() >= .5:
                        best = y; break
                line.append(round(float(best), 1))
            r["line"] = line
        full = (bh.scalp(own[i]) > .9) & (np.where(own[i, 2] > 0, inside[i], 9) > 1.0); r[v] = round(100 * float(1 - g[full].mean()), 1) if full.any() else 0
    bad = 0
    for name, r in said.items():
        # lower than the line is only hair that falls over the forehead
        line = r.get("line"); wrong = bool(line) and max(line) > 11.2; hole = max(r.get(k, 0) for k in VIEWS) > 6; bad += wrong or hole
        print(f"{name:22s} line {line or '-'}  scalp seen % " + "  ".join(f"{k} {r.get(k, 0)}" for k in VIEWS) + ("   LINE" if wrong else "") + ("   BALD" if hole else ""))
    print("faults", bad)


if __name__ == "__main__":
    main()
