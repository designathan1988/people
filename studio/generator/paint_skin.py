"""Runs the painter page in a browser without a window and keeps the pictures of the skin."""
import http.server
import json
import os
import subprocess
import sys
import threading
import urllib.parse

import cv2
import numpy as np
from PIL import Image

import paths

OUT = os.path.join(paths.PEOPLE, "skins")
FACTOR = float(os.environ.get("PAINT_SCALE", "1"))


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}

    def __init__(self, *a):
        super().__init__(*a, directory=paths.ROOT)

    def log_message(self, *a):
        pass

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        name = os.path.basename(u.path)
        z = int(urllib.parse.parse_qs(u.query)["size"][0])
        a = np.frombuffer(self.rfile.read(int(self.headers["Content-Length"])), "u1").reshape(z, z, 4)[::-1]
        if name.endswith("marks"):
            Image.fromarray(a).save(os.path.join(OUT, name + ".png"), optimize=False, compress_level=7)
        else:
            Image.fromarray(a[..., :3]).save(os.path.join(OUT, name + ".jpg"), quality=93, subsampling=0)
            if name.startswith("face"):  # scan_skin.py goes on from here
                os.makedirs(os.path.join(paths.CACHE, "painted"), exist_ok=True); Image.fromarray(a[..., :3]).save(os.path.join(paths.CACHE, "painted", name + ".png"), compress_level=1)
        self.send_response(204); self.end_headers()


def main():
    os.makedirs(OUT, exist_ok=True)
    tex = os.path.join(paths.MPFB, "textures")
    nails = np.maximum(*[cv2.imread(os.path.join(tex, f"mpfb_{n}.jpg"), 0).astype(int) for n in ("fingernails", "toenails")]).astype("u1")
    cv2.imwrite(os.path.join(paths.STUDIO, "assets", "nails.png"), cv2.resize(nails, (1024, 1024), interpolation=cv2.INTER_AREA))
    s = lambda n: int(n * FACTOR)
    jobs = [dict(name="face_young", piece="skin_face", old=0, size=s(4096), save=["pigment", "relief"]), dict(name="face", piece="skin_face", old=0, size=s(2048), save=["marks"]),
            dict(name="face_old", piece="skin_face", old=1, size=s(4096), save=["pigment", "relief"]),
            dict(name="body_young", piece="skin_body", old=0, size=s(4096), save=["pigment", "relief"]), dict(name="body", piece="skin_body", old=0, size=s(1024), save=["marks"]),
            dict(name="body_old", piece="skin_body", old=1, size=s(4096), save=["pigment", "relief"])]
    if len(sys.argv) > 1:
        jobs = [j for j in jobs if j["name"] in sys.argv[1:]]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    subprocess.run(["node", os.path.join(paths.STUDIO, "tools", "run_page.cjs"), f"http://127.0.0.1:{server.server_port}/studio/paint.html#" + urllib.parse.quote(json.dumps(jobs))], check=True)


if __name__ == "__main__":
    main()
