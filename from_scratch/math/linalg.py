"""Basic matrix operations used by the explicit quantum implementation."""

from __future__ import annotations

import numpy as np
from itertools import permutations


def _square_matrix(matrix: np.ndarray, name: str = "matrix") -> np.ndarray:
    value = np.asarray(matrix, dtype=np.complex128)
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError(f"{name} must be a square rank-2 matrix")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must contain only finite values")
    return value


def matrix_trace(matrix: np.ndarray) -> complex:
    """Compute Tr(A)=sum_i A_ii for a finite square matrix A."""
    value = _square_matrix(matrix)
    return complex(sum(value[i, i] for i in range(value.shape[0])))


def is_hermitian(matrix: np.ndarray, atol: float = 1e-10) -> bool:
    """Return whether A=A† within absolute tolerance ``atol``."""
    if atol < 0 or not np.isfinite(atol):
        raise ValueError("atol must be finite and nonnegative")
    value = _square_matrix(matrix)
    return bool(np.allclose(value, value.conj().T, atol=atol, rtol=0.0))


def is_positive_semidefinite_2x2(
    matrix: np.ndarray, atol: float = 1e-10
) -> bool:
    """Check positivity of a 2x2 Hermitian A by its closed-form eigenvalues.

    For A=[[a,b],[b*,d]], lambda±=(a+d)/2 ± sqrt(((a-d)/2)^2+|b|^2).
    No general-purpose eigensolver is used.
    """
    if atol < 0 or not np.isfinite(atol):
        raise ValueError("atol must be finite and nonnegative")
    value = _square_matrix(matrix)
    if value.shape != (2, 2):
        raise ValueError("matrix must have shape (2, 2)")
    if not is_hermitian(value, atol=atol):
        return False
    a = float(value[0, 0].real)
    d = float(value[1, 1].real)
    b = value[0, 1]
    radius = float(np.sqrt(((a - d) / 2.0) ** 2 + abs(b) ** 2))
    center = (a + d) / 2.0
    return bool(center - radius >= -atol)


def _determinant_by_permutations(matrix: np.ndarray) -> complex:
    """Compute a small determinant from its Leibniz formula (used only up to 4x4)."""
    size = matrix.shape[0]
    total = 0.0 + 0.0j
    for order in permutations(range(size)):
        inversions = sum(order[i] > order[j] for i in range(size) for j in range(i + 1, size))
        term = -1.0 if inversions % 2 else 1.0
        for row, column in enumerate(order):
            term *= matrix[row, column]
        total += term
    return total


def is_positive_semidefinite(matrix: np.ndarray, atol: float = 1e-10) -> bool:
    """Check PSD for Hermitian matrices up to dimension 4 via principal minors.

    A Hermitian matrix is positive semidefinite iff all its principal minors are
    nonnegative. The determinant is evaluated explicitly by the Leibniz formula;
    this exponential method is intentionally restricted to dimensions <=4 and
    avoids making a claim based on a general eigensolver.
    """
    value = _square_matrix(matrix)
    size = value.shape[0]
    if size > 4:
        raise NotImplementedError("explicit principal-minor PSD check supports dimensions up to 4")
    if atol < 0 or not np.isfinite(atol):
        raise ValueError("atol must be finite and nonnegative")
    if not is_hermitian(value, atol=atol):
        return False
    if size == 2:
        return is_positive_semidefinite_2x2(value, atol=atol)
    for mask in range(1, 1 << size):
        indices = [i for i in range(size) if (mask >> i) & 1]
        minor = value[np.ix_(indices, indices)]
        determinant = _determinant_by_permutations(minor)
        if abs(determinant.imag) > atol or determinant.real < -atol:
            return False
    return True
