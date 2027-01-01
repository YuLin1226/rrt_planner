"""Read plans stored by run_legacy.py and judge them with the independent validator."""
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def load(map_name):
    f = RESULTS / f"legacy_{map_name}.json"
    return json.loads(f.read_text()) if f.exists() else []


def commands(nodes, T=2.0):
    """Wheel commands as a function of time, straight from the stored polynomials."""
    P = np.array([[n["df"], n["dr"], n["vf"], n["vr"]] for n in nodes[1:]])  # [N, 4, 2, 3]
    h = T / 2

    def f(t):
        t = np.asarray(t)
        k = np.clip((t / h + 1e-9).astype(int), 0, 2 * len(P) - 1)
        s = t - k * h
        c = P[k // 2, :, k % 2]
        return c[..., 0] * s[:, None] ** 2 + c[..., 1] * s[:, None] + c[..., 2]

    return f, T * len(P)
