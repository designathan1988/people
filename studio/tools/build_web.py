"""The studio as a page that can live anywhere: python3 build_web.py out_folder [previous_folder]
Only what the page reads, packs squeezed, big pictures lighter. Prints how the files split into parts of at most 60 MB."""
import gzip
import re
import hashlib
import json
import os
import shutil
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, os.path.join(ROOT, "studio", "generator"))
import numpy as np

import pack
import paths

P = os.path.join(ROOT, "people")
PROGRESS = """<script>{ const get = window.fetch.bind(window); let had = 0; window.fetch = async (u, o) => { const r = await get(u, o); if (!r.ok || !r.body) return r; const all = [], read = r.body.getReader(); for (;;) { const { done, value } = await read.read(); if (done) break; all.push(value); had += value.length; const c = document.querySelector('#cover p'); if (c) c.textContent = 'Carregando… ' + (had / 1048576).toFixed(0) + ' MB de cerca de TOTAL MB'; } return new Response(new Blob(all), { status: 200, headers: r.headers }); }; }</script>"""


def squeezed(src, dst, drop=(), change=None):
    h, a = pack.read(src); a = {k: v for k, v in a.items() if not any(k.startswith(d) for d in drop)}
    if change:
        h, a = change(h, a)
    tmp = dst + ".tmp"; pack.write(tmp, a, **{k: v for k, v in h.items() if k != "arrays"}); open(dst, "wb").write(gzip.compress(open(tmp, "rb").read(), 7, mtime=0)); os.remove(tmp)


def thinner(most):
    """Fewer and a little wider strands: they lie in a drawn order, so the first ones are a fair sample of all."""
    def change(h, a):
        n = h.get("strands", 0); st = h.get("style") or {}
        if "shape" not in a or not n:
            return h, a
        used = int(n * st.get("share", 1)); keep = min(used, most)
        return dict(h, strands=keep, style=dict(st, share=1.0, width=st.get("width", 1) * (used / keep) ** .75)), {k: v[:keep] if len(v) == n else v for k, v in a.items()}
    return change


def performances(who):
    """The six acted movements exactly as their faces were cut."""
    def change(h, a):
        rot, hip, t, clips, at = [], [], [], [], 0
        for c in h["clips"]:
            f = os.path.join(paths.CACHE, "acted", who + "_" + c["name"] + ".npz"); i = slice(c["start"], c["start"] + c["frames"]); q, p, s = a["rotation"][i], a["pelvis"][i], a["time"][i]; c = dict(c)
            if os.path.exists(f):
                z = np.load(f); q, p, s = np.round(z["q"] * 32767).astype("i2"), z["hip"].astype("f4"), (np.arange(len(z["q"])) / float(z["rate"])).astype("f4"); c["seconds"] = float(s[-1]); c["loops"] = True
            c.update(start=at, frames=len(q)); at += len(q); rot.append(q); hip.append(p); t.append(s); clips.append(c)
        return dict(h, clips=clips), dict(a, rotation=np.concatenate(rot), pelvis=np.concatenate(hip), time=np.concatenate(t))
    return change


def main(out):
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out + "/src"); web = lambda s: s.replace("../people/", "people/")
    for f in os.listdir(os.path.join(ROOT, "studio", "src")):
        s = web(open(os.path.join(ROOT, "studio", "src", f)).read())
        if f == "pack.js":
            s = s.replace("const r = await fetch(url);", "const r = await fetch(url.replace(/\\.people$/, '.bin'));").replace("const raw = await r.arrayBuffer(),", "const raw = await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer(),"); assert ".bin" in s and "Decompression" in s
        if f == "gl.js":  # a picture may come out of a pack
            a = "const r = await fetch(url); if (!r.ok) throw Error(`${url}: ${r.status}`);"; assert s.count(a) == 1; s = s.replace(a, "const r = url instanceof Blob ? new Response(url) : await fetch(url); if (!r.ok) throw Error(`${url}: ${r.status}`);")
        if f == "outfit.js":
            for k in ("fold", "info"):
                a = "this.picture(g.name + '_%s.png')" % k; assert s.count(a) == 1; s = s.replace(a, "once('pic ' + g.name + '%s', () => this.L.picture(new Blob([d.%s_png], { type: 'image/png' })))" % (k, k))
        if f in ("paint_page.js", "shot.js"):
            continue
        open(os.path.join(out, "src", f), "w").write(s)
    shutil.copy(os.path.join(ROOT, "studio", "studio.css"), out)
    for d in ("library/shapes", "faces", "skins", "hair", "outfits/weaves"):
        os.makedirs(os.path.join(out, "people", d))
    for n in ("cast.json", "variety.json"):
        shutil.copy(os.path.join(P, "library", n), os.path.join(out, "people", "library"))
    for n in ("core", "acting"):
        squeezed(f"{P}/library/{n}.people", f"{out}/people/library/{n}.bin")
    for w in ("man", "woman", "girl", "boy"):
        squeezed(f"{P}/library/motion_{w}.people", f"{out}/people/library/motion_{w}.bin", change=performances(w))
    for f in sorted(os.listdir(P + "/library/shapes")):
        squeezed(f"{P}/library/shapes/{f}", f"{out}/people/library/shapes/{f[:-7]}.bin")
    squeezed(P + "/faces/faces.people", out + "/people/faces/faces.bin")
    for f in os.listdir(P + "/faces"):
        if f.endswith("_skin.jpg"):
            shutil.copy(f"{P}/faces/{f}", out + "/people/faces")
    for f in os.listdir(P + "/skins"):
        if f.endswith((".jpg", ".png")):
            s = f"{P}/skins/{f}"; d = f"{out}/people/skins/{f}"
            if f.endswith(".jpg") and os.path.getsize(s) > 2.2e6:
                cv2.imwrite(d, cv2.imread(s, -1), [cv2.IMWRITE_JPEG_QUALITY, 86, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
                if os.path.getsize(d) > os.path.getsize(s):
                    shutil.copy(s, d)
            else:
                shutil.copy(s, d)
    for f in sorted(os.listdir(P + "/hair")):
        if f.endswith(".people"):
            squeezed(f"{P}/hair/{f}", f"{out}/people/hair/{f[:-7]}.bin", drop=("hull", "strands_game", "game"), change=None if f.startswith("beard") else thinner(25000 if re.search("_(side|middle|fringe)[.]", f) else 30000))  # one page may hold 256 MB
        elif f.endswith(".json"):
            shutil.copy(f"{P}/hair/{f}", out + "/people/hair")
    for f in sorted(os.listdir(P + "/outfits")):
        if f.endswith(".people"):
            squeezed(f"{P}/outfits/{f}", f"{out}/people/outfits/{f[:-7]}.bin", change=lambda h, a, n=f[:-7]: (h, dict(a, **{k + "_png": np.fromfile(f"{P}/outfits/{n}_{k}.png", "u1") for k in ("fold", "info")})))
        elif f.endswith(".json"):
            shutil.copy(f"{P}/outfits/{f}", out + "/people/outfits")
    for f in os.listdir(P + "/outfits/weaves"):
        if f.endswith((".png", ".json")):
            shutil.copy(f"{P}/outfits/weaves/{f}", out + "/people/outfits/weaves")
    size = lambda f: os.path.getsize(os.path.join(out, f)) / 1048576; first = sum(size("people/library/" + n) for n in ("core.bin", "acting.bin", "motion_man.bin", "motion_woman.bin", "shapes/shape_00.bin")) + size("people/faces/faces.bin") + sum(size("people/skins/" + f) for f in os.listdir(out + "/people/skins")) + 16
    html = open(os.path.join(ROOT, "studio", "index.html")).read(); a = '<link rel="stylesheet"'; assert html.count(a) == 1
    html = html.replace("<!doctype html>", "<!DOCTYPE html>").replace(a, '<meta name="claude:search" content="A live 3D studio in the browser for the people of a game: turn a person around, change body, face, skin, hair, beard, clothes and light, play movements and acted faces, comb and cut hair. Interface in Portuguese. Also known as a character creator.">' + PROGRESS.replace("TOTAL", "%.0f" % first) + a)
    open(os.path.join(out, "index.html"), "w").write(html)
    files = sorted(os.path.relpath(os.path.join(d, f), out) for d, _, l in os.walk(out) for f in l); print(len(files), "files", round(sum(size(f) for f in files)), "MB, first load about %.0f MB" % first)
    for f in files:
        if size(f) > 30:
            print("too big", f, size(f))


if __name__ == "__main__":
    main(sys.argv[1])
