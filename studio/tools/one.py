"""One person, one big picture: python3 one.py who view yaw zoom pan_x pan_y clip second light name [slot=garment[,colour] | hair=cut] ...
Views: face bust eyes mouth hair hands feet body. Lights: studio window day sunset backlight. Example: python3 one.py 8 body 25 .55 0 .2 idle 1 day man8 top=coat bottom=trousers,#39355a
Writes <PEOPLE_OUT or ./shots>/<name>.jpg, 1400 x 1700. Never judge a person on a sheet of many small pictures."""
import json
import os
import subprocess
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); OUT = os.path.abspath(os.environ.get("PEOPLE_OUT", "shots")); os.makedirs(OUT, exist_ok=True)
who, view, yaw, zoom, x, y, clip, second, light, name = sys.argv[1:11]; person = json.load(open(os.path.join(ROOT, "people/library/cast.json")))["cast"][int(who)]["appearance"]; f = os.path.join(OUT, name + ".png")
for a in sys.argv[11:]:
    slot, what = a.split("=")
    if slot == "hair":
        person["hair"]["style"] = what; continue
    p = what.split(","); person["outfit"][slot] = None if what == "none" else dict(name=p[0], **({"colour": p[1]} if len(p) > 1 else {}))
json.dump(dict(width=1400, height=1700, shots=[dict(file=f, person=person, settle=80, face={}, set=dict(view=view, yaw=float(yaw), pitch=0, zoom=float(zoom), pan=[float(x), float(y), 0], clip=clip, t=float(second), light=light))]), open(f[:-4] + ".json", "w"))
subprocess.run(["node", os.path.join(HERE, "shots.cjs"), f[:-4] + ".json"], stdout=subprocess.DEVNULL, check=True); Image.open(f).convert("RGB").save(f[:-4] + ".jpg", quality=93); os.remove(f); os.remove(f[:-4] + ".json"); print(f[:-4] + ".jpg")
