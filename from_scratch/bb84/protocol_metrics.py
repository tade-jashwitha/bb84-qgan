"""BB84 finite-sample metrics matching the project's plug-in conventions."""
from __future__ import annotations

import numpy as np


def binary_entropy(p: float) -> float:
    p = float(p)
    if not np.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("p must be finite and in [0, 1]")
    if p in (0.0, 1.0):
        return 0.0
    return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))


def conditional_mutual_information(alice, eve, bases) -> float:
    """Plug-in I(A;E|B) with empirical category counts; no bias correction."""
    alice, eve, bases = list(alice), list(eve), list(bases)
    if len(alice) != len(eve) or len(eve) != len(bases):
        raise ValueError("alice, eve, and bases must have equal lengths")
    if not alice:
        return 0.0
    def scalar(x):
        return x.item() if isinstance(x, np.generic) else x
    total = 0.0
    for basis in set(scalar(x) for x in bases):
        rows = [i for i, x in enumerate(bases) if scalar(x) == basis]
        n, joint, ca, ce = len(rows), {}, {}, {}
        for i in rows:
            a, e = scalar(alice[i]), eve[i]
            if isinstance(e, np.ndarray): e = tuple(e.tolist())
            elif isinstance(e, list): e = tuple(e)
            else: e = scalar(e)
            joint[(a, e)] = joint.get((a, e), 0) + 1
            ca[a] = ca.get(a, 0) + 1
            ce[e] = ce.get(e, 0) + 1
        info = sum((count / n) * np.log2((count * n) / (ca[a] * ce[e]))
                   for (a, e), count in joint.items())
        total += (n / len(alice)) * info
    return float(max(0.0, total))


def theoretical_probe_information(theta_E: float) -> float:
    theta = float(theta_E)
    if not np.isfinite(theta) or not 0.0 <= theta <= np.pi / 2:
        raise ValueError("theta_E must be in [0, pi/2]")
    return float(max(0.0, 1.0 - binary_entropy((1.0 + np.sin(2 * theta)) / 2.0)))
