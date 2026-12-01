"""Gumbel-Softmax forward sampling; no straight-through gradient is provided."""
import numpy as np
from .activations import softmax


def gumbel_softmax(logits, temperature=1.0, *, rng=None, uniform=None, hard=False, axis=-1, return_intermediates=False):
    x = np.asarray(logits)
    tau = float(temperature)
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("temperature must be positive and finite")
    if not np.all(np.isfinite(x)):
        raise ValueError("logits must be finite")
    if uniform is None:
        rng = rng or np.random.default_rng()
        u = rng.random(x.shape)
    else:
        u = np.asarray(uniform, dtype=np.result_type(x.dtype, np.float32))
        if u.shape != x.shape or np.any(~np.isfinite(u)) or np.any((u <= 0) | (u >= 1)):
            raise ValueError("uniform samples must match logits and lie strictly inside (0,1)")
    g = -np.log(-np.log(u))
    y = softmax((x + g) / tau, axis=axis)
    if hard:
        indices = np.argmax(y, axis=axis)
        onehot = np.zeros_like(y)
        np.put_along_axis(onehot, np.expand_dims(indices, axis=axis), 1, axis=axis)
        result=onehot
    else: result=y
    if return_intermediates:return result,{"soft":y,"gumbel_noise":g,"uniform":u,"temperature":tau,"axis":axis,"hard":bool(hard)}
    return result
