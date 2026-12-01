"""Standard normal CDF and inverse quantile using project-owned approximations."""
from __future__ import annotations
import math
from from_scratch.statistics.special_functions import complementary_error_function


def normal_cdf(x: float) -> float:
    """Phi(x)=1/2 erfc(-x/sqrt(2)) using the package's own gamma routine."""
    x = float(x)
    if math.isnan(x): raise ValueError("x cannot be NaN")
    if x == math.inf: return 1.0
    if x == -math.inf: return 0.0
    if x <= 0.0: return 0.5 * complementary_error_function(-x / math.sqrt(2.0))
    return 1.0 - 0.5 * complementary_error_function(x / math.sqrt(2.0))


def normal_quantile(p: float, *, atol: float = 2e-15, max_iter: int = 3) -> float:
    """Return Phi^-1(p) via Acklam rational approximation plus Newton refinement.

    Lower and upper tails are evaluated symmetrically. Newton stops when the
    correction is within ``atol``; on extreme tails, where CDF/pdf lose useful
    relative precision, the validated rational approximation is retained.
    """
    p = float(p)
    if not math.isfinite(p) or not 0.0 < p < 1.0:
        raise ValueError("p must be finite and strictly between 0 and 1")
    if not math.isfinite(atol) or atol <= 0 or max_iter < 0:
        raise ValueError("atol must be positive and max_iter nonnegative")
    if p > 0.5: return -normal_quantile(1.0-p, atol=atol, max_iter=max_iter)
    a=(-3.969683028665376e+01,2.209460984245205e+02,-2.759285104469687e+02,
       1.383577518672690e+02,-3.066479806614716e+01,2.506628277459239e+00)
    b=(-5.447609879822406e+01,1.615858368580409e+02,-1.556989798598866e+02,
       6.680131188771972e+01,-1.328068155288572e+01)
    c=(-7.784894002430293e-03,-3.223964580411365e-01,-2.400758277161838e+00,
       -2.549732539343734e+00,4.374664141464968e+00,2.938163982698783e+00)
    d=(7.784695709041462e-03,3.224671290700398e-01,2.445134137142996e+00,
       3.754408661907416e+00)
    cutoff=0.02425
    if p < cutoff:
        q=math.sqrt(-2.0*math.log(p))
        x=(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    else:
        q=p-0.5; r=q*q
        x=(((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    # Newton correction using lower-tail Phi. Avoid unstable tail correction.
    for _ in range(max_iter):
        cdf=0.5*complementary_error_function(-x/math.sqrt(2.0))
        pdf=math.exp(-0.5*x*x)/math.sqrt(2.0*math.pi)
        if pdf == 0.0: break
        delta=(cdf-p)/pdf
        if not math.isfinite(delta) or abs(delta) > 0.5*max(1.0,abs(x)): break
        x_new=x-delta
        if abs(x_new-x) <= atol: x=x_new; break
        x=x_new
    return x
