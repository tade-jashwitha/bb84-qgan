"""Named, shape-checked NumPy model parameters."""
from __future__ import annotations
from collections import OrderedDict
import numpy as np


def as_float_array(value, *, dtype=np.float32, name="parameter"):
    array = np.asarray(value, dtype=dtype)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array.copy()


class ParameterCollection:
    """An ordered mapping of parameter names to independently owned arrays."""
    def __init__(self, values=None, *, dtype=np.float32):
        self._values = OrderedDict()
        self.dtype = np.dtype(dtype)
        if values:
            for name, value in values.items():
                self[name] = value

    def __getitem__(self, name):
        return self._values[name]

    def __setitem__(self, name, value):
        if not isinstance(name, str) or not name:
            raise ValueError("parameter names must be nonempty strings")
        self._values[name] = as_float_array(value, dtype=self.dtype, name=name)

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def items(self):
        return self._values.items()

    def state_dict(self):
        return OrderedDict((key, value.copy()) for key, value in self.items())

    def load_state_dict(self, values, *, strict=True):
        missing = set(self._values) - set(values)
        unexpected = set(values) - set(self._values)
        if strict and (missing or unexpected):
            raise ValueError(f"parameter keys mismatch; missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        for key in self._values.keys() & values.keys():
            incoming = np.asarray(values[key])
            if incoming.shape != self._values[key].shape:
                raise ValueError(f"{key} shape {incoming.shape} != {self._values[key].shape}")
            self[key] = incoming
        return {"missing_keys": sorted(missing), "unexpected_keys": sorted(unexpected)}

    @property
    def count(self):
        return sum(value.size for value in self._values.values())


def linear_parameters(in_features, out_features, rng, *, dtype=np.float32):
    """PyTorch Linear default uniform initialization: U(-1/sqrt(fan_in), +...)."""
    if in_features < 1 or out_features < 1:
        raise ValueError("linear dimensions must be positive")
    bound = 1.0 / np.sqrt(in_features)
    return (rng.uniform(-bound, bound, (out_features, in_features)).astype(dtype),
            rng.uniform(-bound, bound, (out_features,)).astype(dtype))
