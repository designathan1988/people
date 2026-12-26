"""The one binary container of the library: a JSON head and typed arrays, read alike by the page and by Godot.

u32 size of the head, u32 zero, the head (padded to 8 bytes), then the arrays, each on 8 bytes."""
import json

import numpy as np

KINDS = {"f4": "f4", "i4": "i4", "u4": "u4", "i2": "i2", "u2": "u2", "i1": "i1", "u1": "u1"}


def write(path, arrays, **meta):
    blob, book = bytearray(), {}
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        kind = a.dtype.str[1:]
        assert kind in KINDS, (name, kind)
        blob += b"\0" * (-len(blob) % 8)
        book[name] = dict(at=len(blob), count=int(a.size), kind=kind, shape=list(a.shape))
        blob += a.tobytes()
    head = json.dumps(dict(meta, arrays=book), separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    with open(path, "wb") as f:
        f.write(np.array([len(head), 0], "u4").tobytes() + head + bytes(blob))
    return 8 + len(head) + len(blob)


def read(path):
    raw = open(path, "rb").read()
    n = int(np.frombuffer(raw, "u4", 1)[0])
    head = json.loads(raw[8:8 + n])
    return head, {k: np.frombuffer(raw, a["kind"], a["count"], 8 + n + a["at"]).reshape(a["shape"]) for k, a in head["arrays"].items()}


def squeeze(a, step=None):
    """Lengths as int16 with one step (metres a count)."""
    step = step or max(float(np.abs(a).max()), 1e-9) / 32700
    return np.round(a / step).astype("i2"), float(step)
