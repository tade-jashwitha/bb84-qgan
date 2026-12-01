"""Small explicit numerical routines used by the NumPy quantum engine."""

from .linear_algebra import is_hermitian, is_positive_semidefinite, is_positive_semidefinite_2x2, matrix_trace
from .probability import (
    binary_entropy,
    normalize_weights,
    sample_categorical,
    softmax,
    validate_distribution,
)

__all__ = [
    "binary_entropy",
    "is_hermitian",
    "is_positive_semidefinite",
    "is_positive_semidefinite_2x2",
    "matrix_trace",
    "normalize_weights",
    "sample_categorical",
    "softmax",
    "validate_distribution",
]
