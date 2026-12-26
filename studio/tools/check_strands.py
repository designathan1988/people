"""python3 check_strands.py : each measured haircut holds its strands twice, for the page and for the game. Fails if the two are not the same hair."""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../generator"))
import build_crowd  # noqa: E402
import pack  # noqa: E402
import paths  # noqa: E402

bad = many = 0
for f in sorted(glob.glob(os.path.join(paths.PEOPLE, "hair", "*.people"))):
    a = pack.read(f)[1]
    if "strands_game" in a:
        many += 1; t = build_crowd.pack_strands(a["strand_guide"], a["strand_share"] / 65535, a["strand_normal"] / 127, a["strand_seed"] / 255, a["big_seed"] / 255)
        if not np.array_equal(t, a["strands_game"]):
            bad += 1; print("FAULT", os.path.basename(f), "the game would draw other hair than the page")
print(many, "haircuts,", bad, "faults"); sys.exit(bad > 0)
