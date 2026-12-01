"""Small-system statevector evolution with qubit 0 as the least-significant bit."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from from_scratch.math.probability import sample_categorical, validate_distribution


def _qubit_count(n_qubits: int) -> int:
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, (int, np.integer)):
        raise TypeError("n_qubits must be an integer")
    if n_qubits < 1:
        raise ValueError("n_qubits must be at least one")
    return int(n_qubits)


def validate_statevector(state: np.ndarray, n_qubits: int | None = None,
                         atol: float = 1e-10) -> np.ndarray:
    """Validate a normalized state |psi>, with sum_j |psi_j|²=1."""
    value = np.asarray(state, dtype=np.complex128)
    if value.ndim != 1 or value.size == 0 or value.size & (value.size - 1):
        raise ValueError("state must be a nonempty power-of-two vector")
    inferred = value.size.bit_length() - 1
    if n_qubits is not None and inferred != _qubit_count(n_qubits):
        raise ValueError("state dimension does not match n_qubits")
    if not np.all(np.isfinite(value)):
        raise ValueError("state amplitudes must be finite")
    if atol < 0 or not np.isfinite(atol):
        raise ValueError("atol must be finite and nonnegative")
    norm_squared = float(np.vdot(value, value).real)
    if abs(norm_squared - 1.0) > atol:
        raise ValueError(f"state must be normalized; squared norm is {norm_squared}")
    return value


def zero_state(n_qubits: int) -> np.ndarray:
    """Initialize |0...0> in C^(2^n), with amplitude 1 at basis index zero."""
    n = _qubit_count(n_qubits)
    state = np.zeros(1 << n, dtype=np.complex128)
    state[0] = 1.0
    return state


def computational_basis_state(index: int, n_qubits: int) -> np.ndarray:
    """Return |index> in C^(2^n); integer bit k is the value of qubit k."""
    n = _qubit_count(n_qubits)
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise TypeError("index must be an integer")
    if not 0 <= int(index) < (1 << n):
        raise ValueError("index must be in [0, 2**n_qubits)")
    state = np.zeros(1 << n, dtype=np.complex128)
    state[int(index)] = 1.0
    return state


def tensor_product(states: Iterable[np.ndarray]) -> np.ndarray:
    """Return the Kronecker product; the first factor is the most-significant wire."""
    factors = [validate_statevector(state) for state in states]
    if not factors:
        raise ValueError("at least one state is required")
    out = factors[0]
    for factor in factors[1:]:
        out = np.kron(out, factor)
    return validate_statevector(out)


def _unitary(matrix: np.ndarray, dimension: int) -> np.ndarray:
    gate = np.asarray(matrix, dtype=np.complex128)
    if gate.shape != (dimension, dimension) or not np.all(np.isfinite(gate)):
        raise ValueError(f"gate must be a finite ({dimension}, {dimension}) matrix")
    if not np.allclose(gate.conj().T @ gate, np.eye(dimension), atol=1e-10, rtol=0.0):
        raise ValueError("gate must be unitary")
    return gate


def apply_single_qubit_gate(state: np.ndarray, gate: np.ndarray, wire: int) -> np.ndarray:
    """Apply |psi_new>=U_wire|psi> by paired amplitudes, preserving norm."""
    psi = validate_statevector(state)
    n = psi.size.bit_length() - 1
    if isinstance(wire, bool) or not isinstance(wire, (int, np.integer)):
        raise TypeError("wire must be an integer")
    if not 0 <= int(wire) < n:
        raise ValueError("wire is outside the state")
    u = _unitary(gate, 2)
    bit = 1 << int(wire)
    out = psi.copy()
    for base in range(psi.size):
        if base & bit == 0:
            i0, i1 = base, base | bit
            out[i0] = u[0, 0] * psi[i0] + u[0, 1] * psi[i1]
            out[i1] = u[1, 0] * psi[i0] + u[1, 1] * psi[i1]
    return validate_statevector(out, atol=1e-9)


def apply_two_qubit_gate(state: np.ndarray, gate: np.ndarray,
                         wires: Sequence[int]) -> np.ndarray:
    """Apply a 4x4 U to ordered ``wires``; ``wires[0]`` is local bit 0.

    For CNOT, pass (control_wire, target_wire). The local basis order is
    |q1 q0> with index q0+2*q1, so its matrix is compatible with Qiskit's
    little-endian statevector convention.
    """
    psi = validate_statevector(state)
    n = psi.size.bit_length() - 1
    if len(wires) != 2:
        raise ValueError("exactly two ordered wires are required")
    if any(isinstance(w, bool) or not isinstance(w, (int, np.integer)) for w in wires):
        raise TypeError("wire indices must be integers")
    w0, w1 = map(int, wires)
    if w0 == w1 or not (0 <= w0 < n and 0 <= w1 < n):
        raise ValueError("two distinct wires inside the state are required")
    u = _unitary(gate, 4)
    b0, b1 = 1 << w0, 1 << w1
    out = psi.copy()
    for base in range(psi.size):
        if base & b0 == 0 and base & b1 == 0:
            indices = (base, base | b0, base | b1, base | b0 | b1)
            local = psi[list(indices)]
            out[list(indices)] = u @ local
    return validate_statevector(out, atol=1e-9)


def probabilities(state: np.ndarray) -> np.ndarray:
    """Return Born probabilities p_j=|<j|psi>|² for a normalized state."""
    psi = validate_statevector(state)
    probs = np.abs(psi) ** 2
    # Guard only rounding-level drift; do not repair a bad input state.
    total = float(sum(probs))
    if abs(total - 1.0) > 1e-10:
        raise ArithmeticError("Born probabilities do not sum to one")
    return probs / total


def measure(state: np.ndarray, rng: Any, collapse: bool = True) -> tuple[int, np.ndarray]:
    """Sample a computational-basis result and optionally return collapsed state.

    Uses cumulative Born probabilities; post-measurement state is
    |k>=|psi_k|^-1 projection_k|psi>. With ``collapse=False`` the returned state
    is a copy of the input.
    """
    psi = validate_statevector(state)
    outcome = sample_categorical(probabilities(psi), rng)
    if not collapse:
        return outcome, psi.copy()
    collapsed = np.zeros_like(psi)
    collapsed[outcome] = 1.0
    return outcome, collapsed
