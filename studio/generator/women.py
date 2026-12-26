"""women.py : the builds of the women, out of the anatomical shapes that come with the body model, each person her own. Once a file; `python3 women.py again` starts over from what build_core.py makes.

The plain body of the model is a woman of no build in particular: hardly any bust, a swimmer's shoulders and back. Joints never move."""
import os
import sys

import numpy as np

import build_core
import core
import pack
import paths

BOTH = lambda n, w: [("arms/l-" + n, w), ("arms/r-" + n, w)]
CUP = "breast/female-%s-averagemuscle-averageweight-%s-%s"


def bust(size, firm, age="young"):
    """size 0 to 1 between the model's middle and largest; firm -1 to 1."""
    return [(CUP % (age, "maxcup", "averagefirmness"), size * (1 - abs(firm))), (CUP % (age, "maxcup", "maxfirmness" if firm > 0 else "minfirmness"), size * abs(firm)), (CUP % (age, "averagecup", "maxfirmness" if firm > 0 else "minfirmness"), abs(firm) * .5)]


def build(cup, firm=.2, shoulders=.7, back=.7, arms=.6, waist=0, hips=0, seat=.2, thighs=0, calves=0, belly=0, neck=0, age="young"):
    """shoulders, back, arms: how much muscle goes; waist, hips, thighs, calves: plus fuller, minus slimmer."""
    way = lambda name, v, up="incr", down="decr": [("%s-%s" % (name, up if v > 0 else down), abs(v))] if v else []
    return (bust(cup, firm, age) + BOTH("upperarm-shoulder-muscle-decr", shoulders) + BOTH("upperarm-muscle-decr", arms) + BOTH("lowerarm-muscle-decr", arms) + [("torso/torso-muscle-dorsi-decr", back), ("torso/torso-muscle-pectoral-decr", .8), ("torso/torso-vshape-decr", back * .5)]
            + way("torso/measure-waist-circ", waist) + way("torso/measure-hips-circ", hips) + way("buttocks/buttocks-volume", seat) + way("legs/measure-thigh-circ", thighs) + way("legs/measure-calf-circ", calves) + way("stomach/stomach-tone", -belly) + way("neck/measure-neck-circ", neck))


WOMEN = {
    0: build(.68, waist=.05, hips=.12, seat=.25),                                                                   # everyday middle
    1: build(.60, firm=.6, shoulders=.35, arms=.25, back=.4, waist=-.05, hips=.05, seat=.45, thighs=.12, calves=.1),   # trained
    2: build(.95, firm=.1, waist=.30, hips=.45, seat=.45, thighs=.35, calves=.2, arms=.4, belly=.2),                  # full
    3: build(.58, firm=.3, waist=-.15, hips=-.10, seat=.10, thighs=-.15, calves=-.1, neck=-.1),                       # slender
    4: BOTH("upperarm-shoulder-muscle-decr", .5) + BOTH("upperarm-muscle-decr", .5) + BOTH("lowerarm-muscle-decr", .5) + [("torso/torso-muscle-dorsi-decr", .5)],  # young, not grown up: the model's own plain body, only less of the swimmer's muscle
    5: build(.85, firm=-.7, shoulders=.9, back=.8, arms=.8, waist=.75, hips=.40, seat=-.10, thighs=.1, belly=.7, age="old"),  # about seventy
}


def main():
    only = [int(x) for x in sys.argv[1:] if x.isdigit()]
    for ref, extra in WOMEN.items():
        if only and ref not in only:
            continue
        f = os.path.join(paths.PEOPLE, "library", "shapes", "shape_%02d.people" % ref); h, a = pack.read(f)
        if h.get("build") and "again" not in sys.argv:
            continue
        plain = build_core.points_of(ref)[0]; own = build_core.points_of(ref, extra=extra)[0]; a = {k: np.array(v) for k, v in a.items()}; n = core.BODY
        a["points"] = plain.astype("f4"); a["points"][:n] = own[:n]; a.pop("lining", None); h.pop("lining_step", None); h.pop("arrays"); h.pop("figure", None); h.pop("limbs", None); h.pop("fingers", None); h["build"] = True; pack.write(f, a, **h); print("woman", ref, "moved up to %.0f mm" % (np.linalg.norm(own[:n] - plain[:n], axis=1).max() * 1000))


if __name__ == "__main__":
    main()
