"""Born-rule BB84 measurement and classical basis reconciliation."""
from __future__ import annotations

import numpy as np

from from_scratch.math.probability import sample_categorical
from from_scratch.quantum.gates import H
from from_scratch.quantum.statevector import probabilities, apply_single_qubit_gate
from from_scratch.quantum.density import measurement_probabilities, evolve_density


def generate_random_bases(n: int, rng=None) -> np.ndarray:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    rng = np.random.default_rng() if rng is None else rng
    return np.where(rng.integers(0, 2, size=int(n)) == 0, "Z", "X")


def born_probabilities(state, basis="Z") -> np.ndarray:
    basis = str(basis).strip().upper()
    if basis not in ("Z", "X"):
        raise ValueError("basis must be 'Z' or 'X'")
    value = np.asarray(state)
    if value.ndim == 1:
        measured = apply_single_qubit_gate(value, H, 0) if basis == "X" else value
        return probabilities(measured)
    measured = evolve_density(value, H) if basis == "X" else value
    return measurement_probabilities(measured)


def measure_state(state, basis: str, rng) -> int:
    return sample_categorical(born_probabilities(state, basis), rng)


def reconcile_bases(alice_bases, bob_bases, alice_bits=None, bob_bits=None):
    a, b = np.asarray(alice_bases), np.asarray(bob_bases)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b):
        raise ValueError("basis sequences must be one-dimensional and equal length")
    a = np.char.upper(np.char.strip(a.astype(str)))
    b = np.char.upper(np.char.strip(b.astype(str)))
    if np.any(~np.isin(a, ["Z", "X"])) or np.any(~np.isin(b, ["Z", "X"])):
        raise ValueError("bases must contain only 'Z' or 'X'")
    indices = np.flatnonzero(a == b).astype(np.int64)
    result = {"sifted_indices": indices, "matching_bases_count": int(indices.size),
              "total_signals": int(a.size),
              "sifting_efficiency": float(indices.size / a.size) if a.size else 0.0}
    for label, bits in (("alice", alice_bits), ("bob", bob_bits)):
        if bits is not None:
            bits = np.asarray(bits)
            if bits.ndim != 1 or len(bits) != len(a) or np.any(~np.isin(bits, [0, 1])):
                raise ValueError(f"{label}_bits must match length and contain only 0/1")
            result[f"{label}_sifted_bits"] = bits[indices].astype(np.int8)
    return result


def error_statistics(alice_sifted_bits, bob_sifted_bits):
    a, b = np.asarray(alice_sifted_bits), np.asarray(bob_sifted_bits)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b):
        raise ValueError("sifted keys must be one-dimensional and equal length")
    if np.any(~np.isin(a, [0, 1])) or np.any(~np.isin(b, [0, 1])):
        raise ValueError("sifted keys must contain only 0/1")
    errors = int(np.count_nonzero(a != b))
    n = int(a.size)
    return {"error_count": errors, "total_bits": n, "qber": float(errors / n) if n else 0.0}
