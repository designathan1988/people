"""Who only stands or sits there is at rest. Recorded bodies tremble (the capture) and jerk (fifteen pictures a second, joined by straight lines), and the calm faces are those of people who listen to a
conversation: seen alone, their little smiles and pouts look like a tic. Bodies at rest are drawn smooth in time; calm faces keep their blinks, half of their glances and a third of the rest, slowly.
build_motion.py asks `quiet` for the bodies, before it sets the feet on the ground. For the faces this runs after build_acting.py, once a file: it marks what it has done. Then build_levels.py body."""
import os

import numpy as np
from scipy.ndimage import gaussian_filter1d

import pack
import paths

REST = ("idle", "sitIdle", "crouchIdle", "chairSit", "phone", "read", "listen", "headphones", "umbrella", "cabRide", "carRide", "carRearRide", "motoStop", "bikeStop", "motoRide", "carDrive", "cabDrive", "photo", "workTable", "bag")
BODY, FACE = .20, .35  # seconds


def keep(h):
    return {k: v for k, v in h.items() if k != "arrays"}


def quiet(q, p, step, loops):
    """Local turns (frames, 53, 4) and hips of a body at rest, drawn smooth in time. A loop's last picture is its first."""
    w = BODY / step; mode = "wrap" if loops else "nearest"; r = (q[:-1] if loops else q).copy(); p = p[:-1] if loops else p
    for i in range(1, len(r)):  # the same turn has two names: stay with one
        r[i] *= np.where((r[i] * r[i - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    if loops:  # and come back to it
        flip = (r[0] * r[-1]).sum(-1, keepdims=True) < 0; k = len(r); r = gaussian_filter1d(np.concatenate([np.where(flip, -r, r), r, np.where(flip, -r, r)]), w, axis=0, mode="nearest")[k:2 * k]
    else:
        r = gaussian_filter1d(r, w, axis=0, mode=mode)
    r /= np.linalg.norm(r, axis=-1, keepdims=True); p = gaussian_filter1d(p, w, axis=0, mode=mode); return (np.concatenate([r, r[:1]]), np.concatenate([p, p[:1]])) if loops else (r, p)


def even(q, rate, most=600.0):
    """Local turns of a ring without the jerks of a recording in which an arm or a hand is lost for a moment: where a bone turns faster than anyone moves, it is drawn smooth around that moment."""
    q = q.copy(); n = len(q) - 1; x = q[:n]
    for b in range(q.shape[1]):
        v = np.degrees(2 * np.arccos(np.abs((x[:, b] * np.roll(x[:, b], -1, 0)).sum(-1)).clip(0, 1))) * rate; k = np.zeros(n)
        for t in np.flatnonzero(v > most):
            o = np.arange(-6, 8); k[(t + o) % n] = np.maximum(k[(t + o) % n], np.exp(-((o - .5) / 3.0) ** 2))
        if k.any():
            y = np.concatenate([x[:, b]] * 3)
            for t in range(1, len(y)):
                y[t] *= -1 if (y[t] * y[t - 1]).sum() < 0 else 1
            s = gaussian_filter1d(y, 1.7, axis=0)[n:2 * n]; y = y[n:2 * n] * (1 - k[:, None]) + s * k[:, None]; x[:, b] = y / np.linalg.norm(y, axis=1, keepdims=True)
    for t in range(1, n):
        x[t] *= np.where((x[t] * x[t - 1]).sum(-1, keepdims=True) < 0, -1, 1)
    q[n] = x[0] * np.where((x[0] * x[-1]).sum(-1, keepdims=True) < 0, -1, 1); return q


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
    """The camera takes a lowered lid for a small blink, and misses the bottom of a quick one: seen alone, that is a sleepy face. What is less than a third closed is open; every blink is a whole one, as quick as blinks are."""
    f = os.path.join(paths.PEOPLE, "library", "acting.people"); h, a = pack.read(f)
    if h.get("awake"):
        return
    a = {k: np.array(v) for k, v in a.items()}; B = a["basis"] * h["basis_step"]; C = a["curves"] * h["curve_step"]; back = np.linalg.pinv(B); i = [h["names"].index("eyeBlink" + s) for s in ("Left", "Right")]; rate = h["rate"]
    for t in h["tracks"]:
        s = slice(t["start"], t["start"] + t["frames"]); W = C[s] @ B; v = W[:, i].mean(1); n = len(v)
        most = 6.5 if t["name"] in ("calm_man", "calm_woman", "warm", "joy", "tense", "sad") else 4.4; out = np.zeros(n); at = [k for k in range(n) if v[k] > .22 and v[k] == max(v[(k + np.arange(-6, 7)) % n])]; at = [k for j, k in enumerate(at) if not j or k - at[j - 1] > 12]; far = np.arange(n)
        while not at or max(np.diff(at + [at[0] + n])) > most * rate:  # nobody looks for longer than that without a blink, and who talks blinks more often; the camera missed some
            g = np.diff(at + [at[0] + n]) if at else [n]; k = int(np.argmax(g)); at = sorted(at + [int((at[k] if at else 0) + g[k] * (.40 + .17 * (len(at) * .618 % 1))) % n])
        for k in at:
            d = ((far - k + n // 2) % n - n // 2) / rate; out = np.maximum(out, np.where(d < 0, np.clip(1 + (d + .017) / .085, 0, 1), np.clip(1 - (d - .017) / .16, 0, 1) ** 1.5))
        W[:, i] = out[:, None]; C[s] = W @ back; got = C[s] @ B; print(t["name"], "blinks", len(at), "error %.3f" % np.abs(got - W).max())
    q = np.round(C / h["curve_step"]); k = max(1.0, np.abs(q).max() / 32700); a["curves"] = np.round(q / k).astype("i2"); h["curve_step"] *= k; pack.write(f, a, **keep(h), awake=True)


if __name__ == "__main__":
    faces(); blinks()
