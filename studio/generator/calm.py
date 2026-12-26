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


def blinks():
    """The camera takes a lowered lid for a small blink, and misses the bottom of a quick one: seen alone, that is a sleepy face. What is less than a third closed is open; at rest every blink is a whole one, as quick as blinks are."""
    f = os.path.join(paths.PEOPLE, "library", "acting.people"); h, a = pack.read(f)
    if h.get("awake"):
        return
    a = {k: np.array(v) for k, v in a.items()}; B = a["basis"] * h["basis_step"]; C = a["curves"] * h["curve_step"]; back = np.linalg.pinv(B); i = [h["names"].index("eyeBlink" + s) for s in ("Left", "Right")]; rate = h["rate"]
    for t in h["tracks"]:
        s = slice(t["start"], t["start"] + t["frames"]); W = C[s] @ B; v = W[:, i].mean(1); n = len(v)
        if t["name"] in ("calm_man", "calm_woman", "warm", "joy", "tense", "sad"):
            out = np.zeros(n); at = [k for k in range(n) if v[k] > .22 and v[k] == max(v[(k + np.arange(-6, 7)) % n])]; at = [k for j, k in enumerate(at) if not j or k - at[j - 1] > 12]; far = np.arange(n)
            while not at or max(np.diff(at + [at[0] + n])) > 6.5 * rate:  # nobody looks for longer than that without a blink
                g = np.diff(at + [at[0] + n]) if at else [n]; k = int(np.argmax(g)); at = sorted(at + [int((at[k] if at else 0) + g[k] * .45) % n])
            for k in at:
                d = ((far - k + n // 2) % n - n // 2) / rate; out = np.maximum(out, np.where(d < 0, np.clip(1 + (d + .017) / .085, 0, 1), np.clip(1 - (d - .017) / .16, 0, 1) ** 1.5))
        else:
            q = np.clip((v - .15) / .25, 0, 1); out = v * q * q * (3 - 2 * q); at = []
        W[:, i] = out[:, None]; C[s] = W @ back; got = C[s] @ B; print(t["name"], "blinks", len(at), "error %.3f" % np.abs(got - W).max())
    q = np.round(C / h["curve_step"]); k = max(1.0, np.abs(q).max() / 32700); a["curves"] = np.round(q / k).astype("i2"); h["curve_step"] *= k; pack.write(f, a, **keep(h), awake=True)


if __name__ == "__main__":
    faces(); blinks(); bodies("motion_woman"); bodies("motion_man")
