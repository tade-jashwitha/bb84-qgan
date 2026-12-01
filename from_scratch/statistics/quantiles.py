"""Project-owned sample quantiles using NumPy's default linear convention."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def linear_quantile(values: Any, q: Any):
    """Return quantiles using the default NumPy ``method="linear"`` rule.

    The sample is flattened using the default ``axis=None`` convention. Values must
    form a non-empty, finite, real numeric array. ``q`` may be a finite scalar
    or an array of probabilities in [0, 1]. A scalar q returns a Python float;
    an array q returns a float64 array with the same shape as q.
    """
    try:
        raw_sample = np.asarray(values)
        raw_probabilities = np.asarray(q)
        if np.iscomplexobj(raw_sample) or np.iscomplexobj(raw_probabilities):
            raise ValueError("values and q must be real numeric inputs")
        sample = np.asarray(raw_sample, dtype=np.float64)
        probabilities = np.asarray(raw_probabilities, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("values and q must be real numeric inputs") from exc

    if sample.size == 0:
        raise ValueError("values must contain at least one sample")
    if not np.all(np.isfinite(sample)):
        raise ValueError("values must contain only finite samples")
    if probabilities.ndim > 1:
        raise ValueError("q must be a scalar or one-dimensional sequence")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise ValueError("q probabilities must be finite and within [0, 1]")

    ordered = sorted(float(value) for value in sample.reshape(-1))
    n = len(ordered)

    def at_probability(probability: float) -> float:
        if n == 1:
            return ordered[0]
        position = (n - 1) * probability
        lower_index = math.floor(position)
        upper_index = math.ceil(position)
        lower = ordered[lower_index]
        upper = ordered[upper_index]
        if lower_index == upper_index:
            return lower
        fraction = position - lower_index
        difference = upper - lower
        # This is NumPy's linear interpolation strategy, including its
        # upper-end form for t >= 0.5 to reduce loss of precision.
        if fraction < 0.5:
            return lower + difference * fraction
        return upper - difference * (1.0 - fraction)

    if probabilities.ndim == 0:
        return at_probability(float(probabilities))
    return np.asarray([at_probability(float(probability)) for probability in probabilities], dtype=np.float64)
