"""Reads the free hair files into arrays of points `p` and starts `s` that build_scan_hair.py takes.

Expects under <PEOPLE_CACHE>/free: ct2hair/x/output/*.bin, yuksel/<name>/<name>.hair, blendhair/f.blend. The last one needs `pip install bpy`.
Usage: python3 -I read_strands.py [folder, default PEOPLE_CACHE/free]"""
import glob
import os
import struct
import sys

import numpy as np

HOME = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("PEOPLE_CACHE", "/home/user/cache"), "free")


def ct2hair(file):
    """A count of strands; then for each its count of points and seven numbers a point, the place first."""
    b = np.fromfile(file, "<i4"); d = b.view("<f4"); at = 1; starts = [0]; parts = []
    for _ in range(b[0]):
        n = b[at]; parts.append(d[at + 1:at + 1 + n * 7].reshape(n, 7)[:, :3]); at += 1 + n * 7; starts.append(starts[-1] + n)
    return np.concatenate(parts), np.array(starts)


def cem_yuksel(file):
    b = open(file, "rb").read(); assert b[:4] == b"HAIR", file
    strands, points, bits, usual = struct.unpack("<4I", b[4:20]); at = 128
    if bits & 1:
        pieces = np.frombuffer(b, "<u2", strands, at).astype(int); at += 2 * strands
    else:
        pieces = np.full(strands, usual)
    return np.frombuffer(b, "<f4", points * 3, at).reshape(-1, 3), np.concatenate([[0], np.cumsum(pieces + 1)])


def blender(file, name="braided hair"):
    import bpy
    bpy.ops.wm.open_mainfile(filepath=file, use_scripts=False, load_ui=False)
    for layer in bpy.context.view_layer.layer_collection.children:
        layer.exclude = False; layer.hide_viewport = False
    for c in bpy.data.collections:
        c.hide_viewport = False
    o = bpy.data.objects[name]; o.hide_viewport = False; bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get(); e = o.evaluated_get(graph); whole = e.evaluated_geometry(); c = whole.curves; m = np.array(e.matrix_world)
    p = np.empty(len(c.points) * 3, "f4"); c.points.foreach_get("position", p); n = np.empty(len(c.curves), "i4"); c.curves.foreach_get("points_length", n)
    return {name: p.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3], name + "_s": np.concatenate([[0], np.cumsum(n)]), name + "_t": np.array(o.parent.matrix_world.translation) if o.parent else np.zeros(3)}


if __name__ == "__main__":
    out = os.path.join(HOME, "np"); os.makedirs(out, exist_ok=True)
    for read, files in ((ct2hair, "ct2hair/x/output/*.bin"), (cem_yuksel, "yuksel/*/*.hair")):
        for f in sorted(glob.glob(os.path.join(HOME, files))):
            p, s = read(f); np.savez(os.path.join(out, os.path.basename(f).split(".")[0]), p=p, s=s); print(os.path.basename(f), len(s) - 1)
    if os.path.exists(os.path.join(HOME, "blendhair", "f.blend")):
        np.savez(os.path.join(out, "blend"), **blender(os.path.join(HOME, "blendhair", "f.blend")))
