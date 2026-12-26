"""Who only stands or sits there is at rest. Recorded bodies tremble (the capture) and jerk (fifteen pictures a second, joined by straight lines), and the calm faces are those of people who listen to a
conversation: seen alone, their little smiles and pouts look like a tic. Bodies at rest are drawn smooth in time; calm faces keep their blinks, half of their glances and a third of the rest, slowly.
Runs after build_acting.py and build_motion.py, once a file: it marks what it has done. Then build_levels.py body."""
import os

import numpy as np
from scipy.ndimage import gaussian_filter1d

import pack
import paths

REST = ("idle", "sitIdle", "crouchIdle", "chairSit", "phone", "read", "listen", "headphones", "umbrella", "cabRide", "carRide", "carRearRide", "motoStop", "bikeStop", "motoRide", "carDrive", "cabDrive", "photo", "workTable", "bag")
BODY, FACE = .20, .35  # seconds


def keep(h):
    return {k: v for k, v in h.items() if k != "arrays"}


def bodies(name):
    f = os.path.join(paths.PEOPLE, "library", name + ".people"); h, a = pack.read(f)
    if h.get("calm"):
        return
    a = {k: np.array(v) for k, v in a.items()}; q = a["rotation"].astype(float) / 32767
    for c in h["clips"]:
        s = slice(c["start"], c["start"] + c["frames"]); t = a["time"][s]
        if c["name"] not in REST or c["frames"] < 20:
            continue
        w = BODY / np.diff(t).mean(); r = q[s].copy(); r = r[:-1] if c["loops"] else r  # a loop's last picture is its first
        for i in range(1, len(r)):  # the same turn has two names: stay with one
            r[i] *= np.where((r[i] * r[i - 1]).sum(-1, keepdims=True) < 0, -1, 1)
        mode = "wrap" if c["loops"] else "nearest"
        if c["loops"]:  # and come back to it
            flip = (r[0] * r[-1]).sum(-1, keepdims=True) < 0; k = r.shape[0]; r3 = np.concatenate([np.where(flip, -r, r), r, np.where(flip, -r, r)]); r = gaussian_filter1d(r3, w, axis=0, mode="nearest")[k:2 * k]
        else:
            r = gaussian_filter1d(r, w, axis=0, mode=mode)
        r /= np.linalg.norm(r, axis=-1, keepdims=True); p = a["pelvis"][s]; p = gaussian_filter1d(p[:-1] if c["loops"] else p, w, axis=0, mode=mode)
        if c["loops"]:
            r, p = np.concatenate([r, r[:1]]), np.concatenate([p, p[:1]])
        q[s], a["pelvis"][s] = r, p.astype("f4")
    a["rotation"] = np.round(q * 32767).astype("i2"); pack.write(f, a, **keep(h), calm=True); print(name, "calm")


def faces():
    f = os.path.join(paths.PEOPLE, "library", "acting.people"); h, a = pack.read(f)
    if h.get("calm"):
        return
    a = {k: np.array(v) for k, v in a.items()}; B = a["basis"] * h["basis_step"]; C = a["curves"] * h["curve_step"]; back = np.linalg.pinv(B); w = FACE * h["rate"]
    for t in h["tracks"]:
        if not t["name"].startswith("calm"):
            continue
        s = slice(t["start"], t["start"] + t["frames"]); W = C[s] @ B; slow = gaussian_filter1d(W, w, axis=0, mode="wrap"); out = slow * .3
        for i, n in enumerate(h["names"]):
            out[:, i] = W[:, i] if n.startswith("eyeBlink") else gaussian_filter1d(W[:, i], 1.5, mode="wrap") * .5 if n.startswith("eyeLook") else out[:, i]
        C[s] = out @ back; got = C[s] @ B; a["folds"][s] = np.round(gaussian_filter1d(a["folds"][s].astype(float), w, axis=0, mode="wrap") * .3); print(t["name"], "error %.3f" % np.abs(got - out).max())
    q = np.round(C / h["curve_step"]); assert np.abs(q).max() < 32767, np.abs(q).max(); a["curves"] = q.astype("i2"); pack.write(f, a, **keep(h), calm=True)


if __name__ == "__main__":
    faces(); bodies("motion_woman"); bodies("motion_man")
