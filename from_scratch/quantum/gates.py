"""Complex matrix definitions for the single- and two-qubit gates in the project."""

from __future__ import annotations

import math

import numpy as np

_COMPLEX = np.complex128


def _angle(theta: float) -> float:
    if isinstance(theta, bool) or not isinstance(theta, (int, float)):
        raise TypeError("theta must be a real number")
    result = float(theta)
    if not math.isfinite(result):
        raise ValueError("theta must be finite")
    return result


I = np.eye(2, dtype=_COMPLEX)
"""Identity: I|psi>=|psi>. Shape (2,2), acting as no evolution on one qubit."""
X = np.array([[0, 1], [1, 0]], dtype=_COMPLEX)
"""Pauli X: X|0>=|1>, X|1>=|0>. Shape (2,2); bit flip."""
Y = np.array([[0, -1j], [1j, 0]], dtype=_COMPLEX)
"""Pauli Y: Y=iXZ. Shape (2,2); bit and phase flip."""
Z = np.array([[1, 0], [0, -1]], dtype=_COMPLEX)
"""Pauli Z: Z|b>=(-1)^b|b>. Shape (2,2); phase flip."""
H = np.array([[1, 1], [1, -1]], dtype=_COMPLEX) / math.sqrt(2.0)
"""Hadamard: H=(X+Z)/sqrt(2). Shape (2,2); maps Z basis to X basis."""


def RX(theta: float) -> np.ndarray:
    """Return RX(theta)=cos(theta/2)I-i sin(theta/2)X, a (2,2) qubit rotation."""
    t = _angle(theta) / 2.0
    return np.array([[math.cos(t), -1j * math.sin(t)],
                     [-1j * math.sin(t), math.cos(t)]], dtype=_COMPLEX)


def RY(theta: float) -> np.ndarray:
    """Return RY(theta)=cos(theta/2)I-i sin(theta/2)Y, a (2,2) rotation."""
    t = _angle(theta) / 2.0
    return np.array([[math.cos(t), -math.sin(t)],
                     [math.sin(t), math.cos(t)]], dtype=_COMPLEX)


def RZ(theta: float) -> np.ndarray:
    """Return RZ(theta)=diag(exp(-i theta/2),exp(i theta/2)), a (2,2) rotation."""
    t = _angle(theta) / 2.0
    return np.array([[np.exp(-1j * t), 0], [0, np.exp(1j * t)]], dtype=_COMPLEX)


CNOT = np.array([[1, 0, 0, 0], [0, 0, 0, 1],
                 [0, 0, 1, 0], [0, 1, 0, 0]], dtype=_COMPLEX)
"""CNOT in local little-endian order |q1 q0>: q0 controls and q1 is target."""
