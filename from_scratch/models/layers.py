"""Explicit NumPy linear, layer-normalization, dropout, and spectral layers."""
import numpy as np
from .parameters import linear_parameters


def _matrix_input(x, features, name="input"):
    a = np.asarray(x)
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2 or a.shape[1] != features:
        raise ValueError(f"{name} must have shape (batch, {features}) or ({features},)")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


class Linear:
    def __init__(self, in_features, out_features, *, weight=None, bias=None, rng=None, dtype=np.float32):
        self.in_features, self.out_features = int(in_features), int(out_features)
        rng = rng or np.random.default_rng()
        w, b = linear_parameters(self.in_features, self.out_features, rng, dtype=dtype)
        self.weight = np.asarray(w if weight is None else weight, dtype=dtype).copy()
        self.bias = np.asarray(b if bias is None else bias, dtype=dtype).copy()
        if self.weight.shape != (self.out_features, self.in_features) or self.bias.shape != (self.out_features,):
            raise ValueError("weight/bias shape does not match linear dimensions")
        if not np.all(np.isfinite(self.weight)) or not np.all(np.isfinite(self.bias)):
            raise ValueError("weight and bias must be finite")

    def __call__(self, x):
        a = _matrix_input(x, self.in_features)
        return a @ self.weight.T + self.bias


class LayerNorm:
    def __init__(self, features, *, weight=None, bias=None, eps=1e-5, dtype=np.float32):
        self.features, self.eps = int(features), float(eps)
        if self.features < 1 or not np.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("features and eps must be positive")
        self.weight = np.ones(self.features, dtype=dtype) if weight is None else np.asarray(weight, dtype=dtype).copy()
        self.bias = np.zeros(self.features, dtype=dtype) if bias is None else np.asarray(bias, dtype=dtype).copy()
        if self.weight.shape != (self.features,) or self.bias.shape != (self.features,):
            raise ValueError("LayerNorm parameters must match normalized feature shape")
        if not np.all(np.isfinite(self.weight)) or not np.all(np.isfinite(self.bias)):
            raise ValueError("LayerNorm parameters must be finite")

    def __call__(self, x):
        a = _matrix_input(x, self.features)
        mean = np.mean(a, axis=-1, keepdims=True)
        variance = np.mean((a - mean) ** 2, axis=-1, keepdims=True)
        return ((a - mean) / np.sqrt(variance + self.eps)) * self.weight + self.bias


class Dropout:
    def __init__(self, probability=0.1):
        self.probability = float(probability)
        if not np.isfinite(self.probability) or not 0 <= self.probability < 1:
            raise ValueError("dropout probability must be in [0, 1)")

    def __call__(self, x, *, training=False, rng=None, mask=None):
        a = np.asarray(x)
        if not training or self.probability == 0:
            return a.copy()
        if mask is None:
            rng = rng or np.random.default_rng()
            keep = rng.random(a.shape) >= self.probability
        else:
            keep = np.asarray(mask, dtype=bool)
            if keep.shape != a.shape:
                raise ValueError("dropout mask must match input shape")
        return a * keep.astype(a.dtype) / (1.0 - self.probability)


def _unit(v, eps):
    if not np.all(np.isfinite(v)):
        raise ValueError("spectral-normalization vector must be finite")
    norm = np.sqrt(np.sum(v * v))
    if norm <= eps:
        raise ValueError("spectral-normalization vector has near-zero norm")
    return v / norm


class SpectralNormLinear(Linear):
    """PyTorch parametrizations.spectral_norm linear layer (dim=0, one iteration)."""
    def __init__(self, in_features, out_features, *, weight=None, bias=None, u=None, v=None,
                 n_power_iterations=1, eps=1e-12, rng=None, dtype=np.float32):
        super().__init__(in_features, out_features, weight=weight, bias=bias, rng=rng, dtype=dtype)
        self.u = _unit(np.ones(out_features, dtype=dtype) if u is None else np.asarray(u, dtype=dtype), eps)
        self.v = _unit(np.ones(in_features, dtype=dtype) if v is None else np.asarray(v, dtype=dtype), eps)
        if self.u.shape != (out_features,) or self.v.shape != (in_features,):
            raise ValueError("spectral state vector shape mismatch")
        self.n_power_iterations, self.eps = int(n_power_iterations), float(eps)
        if self.n_power_iterations < 1 or self.eps <= 0:
            raise ValueError("power iterations and epsilon must be positive")

    def effective_weight(self, *, training=False):
        matrix = self.weight
        u, v = self.u.copy(), self.v.copy()
        if training:
            for _ in range(self.n_power_iterations):
                # torch.nn.utils.parametrizations.spectral_norm updates left u,
                # then right v, in-place for each power iteration.
                u = _unit(matrix @ v, self.eps)
                v = _unit(matrix.T @ u, self.eps)
            self.u, self.v = u, v
        sigma = float(u @ matrix @ v)
        if abs(sigma) <= self.eps:
            raise ValueError("estimated spectral norm is near zero")
        return matrix / sigma

    def __call__(self, x, *, training=False):
        a = _matrix_input(x, self.in_features)
        return a @ self.effective_weight(training=training).T + self.bias
