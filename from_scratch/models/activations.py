"""Elementwise and categorical activations implemented with NumPy."""
import numpy as np


def relu(x):
    x = np.asarray(x)
    return np.maximum(x, 0)


def leaky_relu(x, negative_slope=0.2):
    x = np.asarray(x)
    if not np.isfinite(negative_slope) or negative_slope < 0:
        raise ValueError("negative_slope must be finite and nonnegative")
    return np.where(x >= 0, x, negative_slope * x)


def sigmoid(x):
    x = np.asarray(x)
    out = np.empty_like(x, dtype=np.result_type(x.dtype, np.float32))
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def tanh(x):
    return np.tanh(np.asarray(x))


def softmax(logits, axis=-1):
    x = np.asarray(logits)
    if x.ndim == 0:
        raise ValueError("softmax input must have at least one dimension")
    if not np.all(np.isfinite(x)):
        raise ValueError("softmax logits must be finite")
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)
