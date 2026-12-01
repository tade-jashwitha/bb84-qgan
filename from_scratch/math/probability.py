"""Probability utilities implemented from their defining equations."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def normalize_weights(weights: np.ndarray) -> np.ndarray:
    """Normalize finite nonnegative weights: p_i=w_i/sum_j(w_j)."""
    value = np.asarray(weights, dtype=np.float64)
    if value.ndim != 1 or value.size == 0:
        raise ValueError("weights must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(value)) or np.any(value < 0):
        raise ValueError("weights must be finite and nonnegative")
    total = float(sum(value))
    if total <= 0.0:
        raise ValueError("weights must have a positive sum")
    return value / total


def validate_distribution(
    probabilities: np.ndarray, atol: float = 1e-10
) -> np.ndarray:
    """Validate p_i>=0 and |sum_i p_i-1|<=atol; return float64 p."""
    value = np.asarray(probabilities, dtype=np.float64)
    if value.ndim != 1 or value.size == 0:
        raise ValueError("probabilities must be a nonempty one-dimensional array")
    if atol < 0 or not np.isfinite(atol):
        raise ValueError("atol must be finite and nonnegative")
    if not np.all(np.isfinite(value)) or np.any(value < 0.0):
        raise ValueError("probabilities must be finite and nonnegative")
    if abs(float(sum(value)) - 1.0) > atol:
        raise ValueError("probabilities must sum to one within atol")
    return value


def sample_categorical(weights: np.ndarray, rng: Any) -> int:
    """Sample index k from normalized weights via cumulative probabilities.

    A caller-supplied NumPy-compatible generator is required. The selected index
    is the first k for which u < sum_{i<=k} p_i.
    """
    probabilities = normalize_weights(weights)
    if rng is None or not callable(getattr(rng, "random", None)):
        raise TypeError("rng must provide a random() method")
    u = float(rng.random())
    if not 0.0 <= u < 1.0:
        raise ValueError("rng.random() must return a value in [0, 1)")
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += float(probability)
        if u < cumulative:
            return index
    return len(probabilities) - 1  # Protect against final floating-point roundoff.


def binary_entropy(probability: float, tolerance: float = 1e-12) -> float:
    """Compute H₂(p)=-p log₂p-(1-p)log₂(1-p), with H₂(0)=H₂(1)=0."""
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise TypeError("probability must be a real number")
    p = float(probability)
    if not math.isfinite(p):
        raise ValueError("probability must be finite")
    if p < -tolerance or p > 1.0 + tolerance:
        raise ValueError("probability must lie in [0, 1]")
    p = min(1.0, max(0.0, p))
    if p == 0.0 or p == 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute softmax(x)_i=exp(x_i-max(x))/sum_j exp(x_j-max(x))."""
    value = np.asarray(logits, dtype=np.float64)
    if value.ndim == 0 or value.size == 0 or not np.all(np.isfinite(value)):
        raise ValueError("logits must be a nonempty finite array")
    if not -value.ndim <= axis < value.ndim:
        raise ValueError("axis is out of range")
    shifted = value - np.max(value, axis=axis, keepdims=True)
    exponentials = np.exp(shifted)
    denominator = np.sum(exponentials, axis=axis, keepdims=True)
    return exponentials / denominator
