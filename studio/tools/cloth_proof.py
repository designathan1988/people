"""cloth_proof.py [page] [godot] [poses] : clothes stay outside of the body in poses nobody has made. Draws poses by lot (chance.js; in Godot the movements themselves), lets the clothes find their place, and asks libigl how many points of cloth lie
inside of the body's closed surface (what it winds round), by more than 1.5 mm. Not counted: where the body lies in itself (a forearm in an elbow), there the cloth is right whatever it does, and shirt and tie of a jacket, which go with the body.
Ends with `0 faults` when no more than LIMIT of them do. cloth_faults.py tells the rest: what is seen, sharp folds."""
import glob
import os
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "generator")]
import igl  # noqa: E402
import numpy as np  # noqa: E402

import check  # noqa: E402
import cloth_faults  # noqa: E402
import compose  # noqa: E402

LIMIT = .5  # of a hundred points
WHO = ["8,4,14,3", "2,10:top=tee+bottom=trousers,1,15", "0,6,12,9"]; WALKS = "idle@1,run@.3,walkN1@.4,sitIdle@1,crouchIdle@1,phone@1,dance@1,carDrive@1"
C = compose.read("library/core")[1]; Q = C["body_quads"].astype(np.int64); T = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]); T = np.ascontiguousarray(T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]); S = C["solid"].astype(np.int64)[C["solid_faces"].astype(np.int64).reshape(-1, 3)]


def judge(f):
    """How many points of each garment lie in the body, and by how much the worst."""
    h = cloth_faults.read(f); told = Counter(); all_ = 0; F = S if h.get("solid") else T
    for _, body, at in h["at"]:
        n, _ = cloth_faults.normals(body, F)
        for g, X in zip(h["garments"], at):
            u = np.unique(g["F"]); u = u[g["limb"][u] != 9]; P = np.ascontiguousarray(X[u]); inside = igl.fast_winding_number(body, F, P) > .5; d, i, c = igl.point_mesh_squared_distance(P, body, F); k = np.flatnonzero(inside & (np.sqrt(d) > .0015)); all_ += len(u)
            if len(k):
                k = k[igl.fast_winding_number(body, F, np.ascontiguousarray(c[k] + n[i[k]] * .0015)) <= .5]
            if len(k):
                told[os.path.basename(f)[:-5] + " " + g["name"]] += len(k)
    return told, all_


def main():
    words = sys.argv[1:]; many = int(next((w for w in words if w.isdigit()), 4)); bad = 0
    for where in [w for w in ("page", "godot") if w in words] or ["page", "godot"]:
        out = os.path.join(check.WORK, "cloth_" + where); shutil.rmtree(out, ignore_errors=True)
        if where == "page":
            runs = [subprocess.Popen(["node", os.path.join(HERE, "cloth_frames.cjs"), out, w, ",".join(f"random{i + 1}@1" for i in range(many))], stdout=subprocess.DEVNULL) for w in WHO]
            for r in runs:
                r.wait()
        else:
            check.copied(False); subprocess.run(["xvfb-run", "-a", check.GODOT, "--audio-driver", "Dummy", "--path", check.EMPTY, "--resolution", "64x64", "-s", os.path.join(HERE, "godot", "cloth_frames.gd"), "--", "dir=" + out, "who=8,4,14,3,2,10,11,0,6,12", "clips=" + WALKS], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900)
        files = sorted(glob.glob(out + "/*.json")); told = Counter(); all_ = 0
        with ProcessPoolExecutor(4) as pool:
            for a, n in pool.map(judge, files):
                told += a; all_ += n
        share = 100 * sum(told.values()) / max(all_, 1); print(f"{where}: {len(files)} poses, {all_} points of cloth, {share:.2f} % inside the body; most: " + ", ".join(f"{k} {v}" for k, v in told.most_common(4)), flush=True); bad += share > LIMIT or not files
    print(bad, "faults")


if __name__ == "__main__":
    main()
