"""Explicit density-matrix construction, evolution, validation, and reduction."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from from_scratch.math.linear_algebra import is_hermitian, is_positive_semidefinite, matrix_trace
from from_scratch.math.probability import validate_distribution
from from_scratch.quantum.statevector import validate_statevector


def pure_state_density(state: np.ndarray) -> np.ndarray:
    """Construct rho=|psi><psi| as the outer product psi psi†."""
    psi = validate_statevector(state)
    return np.outer(psi, psi.conj()).astype(np.complex128)


def mixed_state_density(states: Sequence[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Construct rho=sum_k p_k|psi_k><psi_k| for normalized states and weights."""
    if not states:
        raise ValueError("at least one pure state is required")
    probs = validate_distribution(weights)
    if len(states) != probs.size:
        raise ValueError("one mixture weight is required per state")
    vectors = [validate_statevector(state) for state in states]
    if any(vector.shape != vectors[0].shape for vector in vectors):
        raise ValueError("all mixture states must have the same dimension")
    rho = np.zeros((vectors[0].size, vectors[0].size), dtype=np.complex128)
    for probability, vector in zip(probs, vectors):
        rho += float(probability) * np.outer(vector, vector.conj())
    return rho


def evolve_density(rho: np.ndarray, unitary: np.ndarray) -> np.ndarray:
    """Apply rho_new=U rho U† using basic matrix products."""
    density = np.asarray(rho, dtype=np.complex128)
    u = np.asarray(unitary, dtype=np.complex128)
    if density.ndim != 2 or density.shape[0] != density.shape[1]:
        raise ValueError("rho must be a square matrix")
    if u.shape != density.shape or not np.all(np.isfinite(u)):
        raise ValueError("unitary dimensions must match rho and be finite")
    if not is_hermitian(density) or abs(matrix_trace(density) - 1.0) > 1e-10:
        raise ValueError("rho must be Hermitian with unit trace")
    if not np.allclose(u.conj().T @ u, np.eye(u.shape[0]), atol=1e-10, rtol=0.0):
        raise ValueError("U must be unitary")
    return u @ density @ u.conj().T


def validate_density(rho: np.ndarray, n_qubits: int | None = None,
                     atol: float = 1e-10, check_positivity: bool = True) -> np.ndarray:
    """Validate finite square rho, Hermiticity, unit trace, and 2x2 positivity.

    Positivity is validated explicitly up to 4x4 using principal minors; larger
    matrices are rejected as unsupported rather than passed through unchecked.
    """
    value = np.asarray(rho, dtype=np.complex128)
    if value.ndim != 2 or value.shape[0] != value.shape[1] or value.size == 0:
        raise ValueError("rho must be a nonempty square matrix")
    if not np.all(np.isfinite(value)):
        raise ValueError("rho must contain only finite values")
    if n_qubits is not None:
        if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
            raise ValueError("n_qubits must be a positive integer")
        if value.shape != (1 << n_qubits, 1 << n_qubits):
            raise ValueError("rho dimensions do not match n_qubits")
    if not is_hermitian(value, atol=atol):
        raise ValueError("rho must be Hermitian")
    if abs(matrix_trace(value) - 1.0) > atol:
        raise ValueError("rho must have unit trace")
    if check_positivity:
        if value.shape[0] > 4:
            raise NotImplementedError("positivity validation supports dimensions up to 4")
        if not is_positive_semidefinite(value, atol=atol):
            raise ValueError("rho must be positive semidefinite")
    return value


def partial_trace(rho: np.ndarray, n_qubits: int,
                  trace_out: Sequence[int]) -> np.ndarray:
    """Trace out listed qubits: rho_keep[a,b]=sum_e rho[(a,e),(b,e)].

    Wire 0 is the least-significant global basis bit. Kept wires appear in
    ascending wire order, with the first kept wire the least-significant output
    bit. Supports pure or mixed input matrices of dimension 2**n.
    """
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
        raise ValueError("n_qubits must be a positive integer")
    value = np.asarray(rho, dtype=np.complex128)
    dim = 1 << n_qubits
    if value.shape != (dim, dim) or not np.all(np.isfinite(value)):
        raise ValueError("rho must be a finite (2**n_qubits, 2**n_qubits) matrix")
    traced = list(trace_out)
    if any(isinstance(w, bool) or not isinstance(w, (int, np.integer)) for w in traced):
        raise TypeError("trace_out wire indices must be integers")
    traced = [int(w) for w in traced]
    if len(set(traced)) != len(traced) or any(w < 0 or w >= n_qubits for w in traced):
        raise ValueError("trace_out must contain distinct valid wires")
    kept = [wire for wire in range(n_qubits) if wire not in traced]
    if not kept:
        return np.array([[matrix_trace(value)]], dtype=np.complex128)
    out_dim = 1 << len(kept)
    result = np.zeros((out_dim, out_dim), dtype=np.complex128)
    for a in range(dim):
        a_keep = sum(((a >> wire) & 1) << position for position, wire in enumerate(kept))
        a_trace = tuple((a >> wire) & 1 for wire in traced)
        for b in range(dim):
            if tuple((b >> wire) & 1 for wire in traced) == a_trace:
                b_keep = sum(((b >> wire) & 1) << position for position, wire in enumerate(kept))
                result[a_keep, b_keep] += value[a, b]
    return result


def measurement_probabilities(rho: np.ndarray) -> np.ndarray:
    """Return computational-basis probabilities p_i=<i|rho|i>=Re(rho_ii)."""
    value = np.asarray(rho, dtype=np.complex128)
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError("rho must be square")
    if not is_hermitian(value) or abs(matrix_trace(value) - 1.0) > 1e-10:
        raise ValueError("rho must be Hermitian with unit trace")
    diagonal = np.diag(value).real
    if np.any(diagonal < -1e-10):
        raise ValueError("rho has a negative measurement probability")
    return validate_distribution(np.maximum(diagonal, 0.0), atol=1e-9)
