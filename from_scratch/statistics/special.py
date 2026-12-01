"""Project-owned scalar special functions used by statistical routines.

The implementations use Lanczos log-gamma and the series/continued-fraction
forms of the regularized incomplete gamma. Only elementary ``math`` functions
are used; no SciPy, libc erfc/lgamma, or framework implementation is called.
"""
from __future__ import annotations
import math


_LANCZOS = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)


def log_gamma_positive(z: float) -> float:
    """Compute ``log(Gamma(z))`` for positive finite z with Lanczos/reflection."""
    z = float(z)
    if not math.isfinite(z) or z <= 0.0:
        raise ValueError("z must be positive and finite")
    if z < 0.5:
        return math.log(math.pi) - math.log(math.sin(math.pi * z)) - log_gamma_positive(1.0 - z)
    x = _LANCZOS[0]
    shifted = z - 1.0
    for index, coefficient in enumerate(_LANCZOS[1:], start=1):
        x += coefficient / (shifted + index)
    t = shifted + 7.5
    return (0.5 * math.log(2.0 * math.pi) +
            (shifted + 0.5) * math.log(t) - t + math.log(x))


def regularized_gamma_q(a: float, x: float, *, atol: float = 2e-15,
                        max_iter: int = 1000) -> float:
    """Return upper regularized incomplete gamma ``Q(a,x)`` for ``a>0,x>=0``.

    For ``x < a+1``, evaluate the lower-gamma power series and subtract from
    one. Otherwise evaluate the upper-gamma continued fraction with modified
    Lentz iteration. The switch avoids subtractive loss in the upper tail.
    """
    a, x = float(a), float(x)
    if not math.isfinite(a) or a <= 0.0 or math.isnan(x) or x < 0.0:
        raise ValueError("a must be positive finite and x must be nonnegative")
    if (not math.isfinite(atol) or atol <= 0.0 or isinstance(max_iter, bool)
            or not isinstance(max_iter, int) or max_iter < 1):
        raise ValueError("atol and max_iter must be positive")
    if x == 0.0:
        return 1.0
    if x == math.inf:
        return 0.0
    log_prefactor = -x + a * math.log(x) - log_gamma_positive(a)
    if x < a + 1.0:
        term = total = 1.0 / a
        ap = a
        for _ in range(max_iter):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * atol:
                p = total * math.exp(log_prefactor)
                return min(1.0, max(0.0, 1.0 - p))
        raise ArithmeticError("incomplete-gamma series did not converge")

    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / max(abs(b), tiny)
    if b < 0.0:
        d = -d
    h = d
    for i in range(1, max_iter + 1):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= atol:
            q = math.exp(log_prefactor) * h
            return min(1.0, max(0.0, q))
    raise ArithmeticError("incomplete-gamma continued fraction did not converge")


def complementary_error_function(x: float) -> float:
    """Compute ``erfc(x)`` from ``Q(1/2,x²)`` without a library special call."""
    x = float(x)
    if math.isnan(x):
        raise ValueError("x cannot be NaN")
    if x == math.inf:
        return 0.0
    if x == -math.inf:
        return 2.0
    q = regularized_gamma_q(0.5, x * x)
    return q if x >= 0.0 else 2.0 - q
