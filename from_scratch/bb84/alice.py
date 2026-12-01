"""BB84 sender state preparation using only the Phase 1 NumPy engine."""
from __future__ import annotations

import numpy as np

from from_scratch.quantum.gates import H
from from_scratch.quantum.statevector import computational_basis_state, apply_single_qubit_gate
from from_scratch.quantum.density import pure_state_density


def _rng(rng=None):
    return np.random.default_rng() if rng is None else rng


def generate_random_bits(n: int, rng=None) -> np.ndarray:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    return _rng(rng).integers(0, 2, size=int(n), dtype=np.int8)


def generate_random_bases(n: int, rng=None) -> np.ndarray:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    return np.where(_rng(rng).integers(0, 2, size=int(n)) == 0, "Z", "X")


def prepare_bb84_state(bit: int, basis: str) -> np.ndarray:
    if isinstance(bit, bool) or bit not in (0, 1):
        raise ValueError("bit must be 0 or 1")
    basis = str(basis).strip().upper()
    if basis not in ("Z", "X"):
        raise ValueError("basis must be 'Z' or 'X'")
    state = computational_basis_state(int(bit), 1)
    return apply_single_qubit_gate(state, H, 0) if basis == "X" else state


def prepare_bb84_density(bit: int, basis: str) -> np.ndarray:
    return pure_state_density(prepare_bb84_state(bit, basis))


class Alice:
    def __init__(self, seed=None):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.bits = np.empty(0, dtype=np.int8)
        self.bases = np.empty(0, dtype="<U1")

    def generate(self, n: int):
        self.bits = generate_random_bits(n, self.rng)
        self.bases = generate_random_bases(n, self.rng)
        return self.bits.copy(), self.bases.copy()

    def prepare(self):
        return [prepare_bb84_state(int(b), str(x)) for b, x in zip(self.bits, self.bases)]
