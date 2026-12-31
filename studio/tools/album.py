"""album.py [who ...] [only=05,07] : ten large pictures of each person, one file each, in pictures/people. A picture that came out as the one already there is left as it is, and so is what was said of it: only pictures that
changed have to be looked at again. album.py ok 0:01,02 8:all : these were opened, looked at and found good. album.py left : which still have to be looked at."""
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "../.."); OUT = os.path.join(ROOT, "pictures", "people"); BOOK = os.path.join(OUT, "looked_at.json"); SAME = 1.0  # of 255, in the cell of 10 x 10 points that changed most: the page draws the same picture twice to the point, so what is left is a real change
VIEWS = [("01_face", "face", 0, "idle", 1, 1, "studio", {}), ("02_three_quarters", "face", 35, "idle", 1.6, 1, "studio", {}), ("03_eye", "eyes", 12, "idle", 1, 1, "studio", {}), ("04_smile", "face", 10, "idle", 1, 1, "day", dict(joy=1, open=.12)), ("05_hair_against_light", "bust", 165, "idle", 1, 1, "backlight", {}), ("06_walking", "body", 28, "walkN1", .4, 1, "day", {}), ("07_sitting", "body", -40, "sitIdle", 1, 1, "day", {}), ("08_hand", "hands", 60, "idle", 1, 1, "day", {}), ("09_back", "body", 180, "idle", 1, 1, "day", {}), ("10_running", "body", 20, "run", .3, 1, "day", {})]
CAST = json.load(open(os.path.join(ROOT, "people/library/cast.json")))["cast"]; folder = lambda i: "%02d_%s_%s_%s" % (i, CAST[i]["sex"], CAST[i]["age"], CAST[i]["wear"]); mark = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()


def cells(image):
    return np.asarray(image.convert("RGB").resize((140, 170), Image.BOX), "f4")


def shoot(i, views):
    c = CAST[i]; out = os.path.join(OUT, folder(i)); os.makedirs(out, exist_ok=True); told = []
    with tempfile.TemporaryDirectory() as d:
        still = lambda v: {"gaze": [0, 0]} if v[3] == "idle" and "light" not in v[0] and v[1] in ("face", "bust", "eyes") and abs(v[2]) < 60 else {}
        shots = [dict(file=f"{d}/{v[0]}.png", person=c["appearance"], settle=70, face=v[7], set=dict(view=v[1], yaw=v[2], pitch=2, clip=v[3], t=v[4], zoom=v[5], light=v[6], blinks=False, **still(v))) for v in views]
        json.dump(dict(width=1400, height=1700, shots=shots), open(d + "/job.json", "w")); r = subprocess.run(["node", os.path.join(HERE, "shots.cjs"), d + "/job.json"], capture_output=True, text=True); told += [x for x in (r.stdout + r.stderr).splitlines() if " ms" not in x and x.strip()][:3]
        if not all(os.path.exists(f"{d}/{v[0]}.png") for v in views):
            sys.exit("the page stopped: " + (r.stderr or r.stdout)[:900])
        for v in views:
            new = Image.open(f"{d}/{v[0]}.png").convert("RGB"); f = os.path.join(out, v[0] + ".jpg"); far = 999.0
            b = io.BytesIO(); new.save(b, "JPEG", quality=88)
            if os.path.exists(f):
                far = float(np.abs(cells(Image.open(b)) - cells(Image.open(f))).max())
            if far > SAME:
                open(f, "wb").write(b.getvalue())
            told.append("%s %s %.1f" % (v[0][:2], "CHANGED" if far > SAME else "same", min(far, 999)))
    return folder(i), told


if __name__ == "__main__":
    book = json.load(open(BOOK)) if os.path.exists(BOOK) else {}; words = sys.argv[1:]; every = [(i, v) for i in range(16) for v in VIEWS]; path = lambda i, v: os.path.join(OUT, folder(i), v[0] + ".jpg")
    if words[:1] == ["ok"]:
        for w in words[1:]:
            i, n = w.split(":"); i = int(i)
            for v in VIEWS:
                if n == "all" or v[0][:2] in n.split(","):
                    book[f"{i:02d}/{v[0]}"] = mark(path(i, v))
        json.dump(book, open(BOOK, "w"), indent=0, sort_keys=True)
    elif words[:1] != ["left"]:
        only = [w[5:].split(",") for w in words if w.startswith("only=")]; views = [v for v in VIEWS if not only or v[0][:2] in only[0]]; who = [int(w) for w in words if w.isdigit()] or list(range(16))
        for i in who:
            print(*shoot(i, views), flush=True)
    left = [f"{i:02d}/{v[0]}" for i, v in every if not os.path.exists(path(i, v)) or book.get(f"{i:02d}/{v[0]}") != mark(path(i, v))]; print(len(left), "of 160 to look at:", " ".join(left) if words[:1] == ["left"] else "")
