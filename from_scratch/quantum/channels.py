"""Manual Kraus-channel evolution and explicit channel composition."""

from __future__ import annotations

from itertools import product
from typing import Iterable, Sequence

import numpy as np

from from_scratch.math.linear_algebra import is_hermitian, is_positive_semidefinite, matrix_trace
from from_scratch.math.probability import validate_distribution


def identity_kraus(dimension: int = 2) -> list[np.ndarray]:
    """Return the identity channel {I}; I rho I† = rho."""
    if isinstance(dimension, bool) or not isinstance(dimension, (int, np.integer)) or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    return [np.eye(int(dimension), dtype=np.complex128)]


def _validate_kraus(kraus_ops: Sequence[np.ndarray], dimension: int | None = None) -> list[np.ndarray]:
    if not isinstance(kraus_ops, Sequence) or len(kraus_ops) == 0:
        raise ValueError("kraus_ops must be a nonempty sequence")
    operators = [np.asarray(k, dtype=np.complex128) for k in kraus_ops]
    shape = operators[0].shape
    if len(shape) != 2 or shape[0] != shape[1] or shape[0] == 0:
        raise ValueError("each Kraus operator must be a nonempty square matrix")
    if dimension is not None and shape != (dimension, dimension):
        raise ValueError("Kraus operator dimension does not match the requested local subsystem")
    for operator in operators:
        if operator.shape != shape or not np.all(np.isfinite(operator)):
            raise ValueError("Kraus operators must be finite and have identical square dimensions")
    return operators


def kraus_completeness_matrix(kraus_ops: Sequence[np.ndarray]) -> np.ndarray:
    """Compute S=sum_i K_i† K_i; a trace-preserving channel has S=I."""
    operators = _validate_kraus(kraus_ops)
    total = np.zeros_like(operators[0], dtype=np.complex128)
    for operator in operators:
        total += operator.conj().T @ operator
    return total


def verify_kraus_completeness(kraus_ops: Sequence[np.ndarray], atol: float = 1e-10) -> bool:
    """Return whether sum_i K_i†K_i equals identity within absolute tolerance."""
    if atol < 0 or not np.isfinite(atol):
        raise ValueError("atol must be finite and nonnegative")
    try:
        total = kraus_completeness_matrix(kraus_ops)
    except (TypeError, ValueError):
        return False
    return bool(np.allclose(total, np.eye(total.shape[0]), atol=atol, rtol=0.0))


def _validate_density_input(rho: np.ndarray, atol: float) -> np.ndarray:
    value = np.asarray(rho, dtype=np.complex128)
    if value.ndim != 2 or value.shape[0] != value.shape[1] or value.shape[0] not in (2, 4):
        raise ValueError("rho must be a 2x2 or 4x4 density matrix")
    if not np.all(np.isfinite(value)):
        raise ValueError("rho must contain finite entries")
    if not is_hermitian(value, atol=atol):
        raise ValueError("rho must be Hermitian")
    if abs(matrix_trace(value) - 1.0) > atol:
        raise ValueError("rho must have unit trace")
    if not is_positive_semidefinite(value, atol=atol):
        raise ValueError("rho must be positive semidefinite")
    return value


def _embedded_operator(local_operator: np.ndarray, n_qubits: int,
                       wires: Sequence[int]) -> np.ndarray:
    """Embed an operator on ordered wires; wires[0] is local least-significant."""
    local = np.asarray(local_operator, dtype=np.complex128)
    if len(wires) == 0 or local.shape != (1 << len(wires), 1 << len(wires)):
        raise ValueError("local operator dimension must equal 2**len(wires)")
    full_dimension = 1 << n_qubits
    embedded = np.zeros((full_dimension, full_dimension), dtype=np.complex128)
    for column in range(full_dimension):
        local_column = sum(((column >> wire) & 1) << pos for pos, wire in enumerate(wires))
        untouched_mask = ((1 << n_qubits) - 1) ^ sum(1 << wire for wire in wires)
        untouched = column & untouched_mask
        for local_row in range(1 << len(wires)):
            row = untouched
            for pos, wire in enumerate(wires):
                row |= ((local_row >> pos) & 1) << wire
            embedded[row, column] = local[local_row, local_column]
    return embedded


def apply_kraus_channel(
    rho: np.ndarray,
    kraus_ops: Sequence[np.ndarray],
    wires: Sequence[int] | None = None,
    atol: float = 1e-10,
) -> np.ndarray:
    """Apply E(rho)=sum_i K_i rho K_i† without repairing invalid inputs.

    With ``wires=None`` each K acts on the complete 1- or 2-qubit space. With
    wires supplied, K is embedded on those qubits (first listed wire is local
    least-significant). The result is returned unnormalized only if the input
    maps under a trace-decreasing set; trace-preservation is never imposed by
    silently rescaling the matrix.
    """
    density = _validate_density_input(rho, atol)
    n_qubits = density.shape[0].bit_length() - 1
    if wires is None:
        operators = _validate_kraus(kraus_ops, density.shape[0])
        full_ops = operators
    else:
        wires = list(wires)
        if any(isinstance(w, bool) or not isinstance(w, (int, np.integer)) for w in wires):
            raise TypeError("wire indices must be integers")
        wires = [int(w) for w in wires]
        if len(set(wires)) != len(wires) or any(w < 0 or w >= n_qubits for w in wires):
            raise ValueError("wires must be distinct valid qubit indices")
        operators = _validate_kraus(kraus_ops, 1 << len(wires))
        full_ops = [_embedded_operator(operator, n_qubits, wires) for operator in operators]
    output = np.zeros_like(density, dtype=np.complex128)
    for operator in full_ops:
        output += operator @ density @ operator.conj().T
    return output


def compose_kraus_channels(channels: Sequence[Sequence[np.ndarray]]) -> list[np.ndarray]:
    """Compose channels chronologically; later channel operators left-multiply.

    For channels E1 then E2, the result has Kraus set {L_j K_i}, where K_i are
    E1 operators and L_j are E2 operators, giving E2(E1(rho)).
    """
    if not channels:
        raise ValueError("at least one channel is required")
    first = _validate_kraus(channels[0])
    dimension = first[0].shape[0]
    result = first
    for channel in channels[1:]:
        later = _validate_kraus(channel, dimension)
        result = [left @ right for right, left in product(result, later)]
    return result


def apply_channel_sequence(
    rho: np.ndarray,
    channels: Iterable[Sequence[np.ndarray]],
    wires: Sequence[int] | None = None,
    atol: float = 1e-10,
) -> np.ndarray:
    """Apply each channel in iterable order, preserving the declared chronology."""
    output = _validate_density_input(rho, atol).copy()
    for kraus_ops in channels:
        output = apply_kraus_channel(output, kraus_ops, wires=wires, atol=max(atol, 1e-9))
    return output


def channel_trace_preserving(kraus_ops: Sequence[np.ndarray], atol: float = 1e-10) -> bool:
    """Alias emphasizing that Kraus completeness is the trace-preservation test."""
    return verify_kraus_completeness(kraus_ops, atol=atol)


def validate_channel_output(rho: np.ndarray, atol: float = 1e-9) -> dict[str, bool]:
    """Report trace, Hermiticity, PSD, and diagonal-probability validity for rho."""
    value = np.asarray(rho, dtype=np.complex128)
    if value.ndim != 2 or value.shape[0] != value.shape[1] or value.shape[0] not in (2, 4):
        raise ValueError("rho must be 2x2 or 4x4")
    hermitian = is_hermitian(value, atol=atol)
    trace_one = abs(matrix_trace(value) - 1.0) <= atol
    psd = is_positive_semidefinite(value, atol=atol)
    diagonal = np.diag(value).real
    probabilities_valid = bool(np.all(diagonal >= -atol) and abs(float(sum(diagonal)) - 1.0) <= atol)
    return {"trace_one": trace_one, "hermitian": hermitian,
            "positive_semidefinite": psd, "probabilities_valid": probabilities_valid}
