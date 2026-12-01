"""Wilson score bounds and original BB84 feasibility classifications."""
from __future__ import annotations
from typing import NamedTuple, Sequence
import math
from from_scratch.statistics.normal_distribution import normal_quantile


class WilsonInterval(NamedTuple):
    center: float
    lcb: float
    ucb: float
    margin: float
    confidence: float
    k: int
    n: int


class EmpiricalOutcomeStats(NamedTuple):
    n_trials: int
    n_pass: int
    n_abort: int
    pass_frequency: float
    abort_frequency: float
    pass_lcb: float
    pass_ucb: float
    abort_lcb: float
    abort_ucb: float


def standard_normal_critical(confidence: float) -> float:
    confidence=float(confidence)
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be finite and strictly between 0 and 1")
    return -normal_quantile((1.0-confidence)*0.5)


get_standard_normal_quantile=standard_normal_critical


def wilson_interval(k: int, n: int, confidence: float=0.95) -> WilsonInterval:
    if isinstance(k,bool) or isinstance(n,bool) or not isinstance(k,int) or not isinstance(n,int):
        raise TypeError("k and n must be integers")
    if n < 1: raise ValueError("n must be at least 1")
    if k < 0 or k > n: raise ValueError("k must be between 0 and n")
    z=standard_normal_critical(confidence); z2=z*z; phat=k/n; den=n+z2
    center=(k+0.5*z2)/den
    margin=(z/(1.0+z2/n))*math.sqrt(phat*(1.0-phat)/n+z2/(4.0*n*n))
    lo=max(0.0,center-margin); hi=min(1.0,center+margin)
    if k==0: lo=0.0
    if k==n: hi=1.0
    return WilsonInterval(float(center),float(lo),float(hi),float(margin),float(confidence),k,n)


def classify_feasibility(q_lcb: float,q_ucb: float,q_budget: float) -> str:
    values=(q_lcb,q_ucb,q_budget)
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) for v in values):
        raise TypeError("bounds and budget must be numeric")
    lo,hi,b=map(float,values)
    if any(not math.isfinite(x) or not 0<=x<=1 for x in (lo,hi,b)):
        raise ValueError("bounds and budget must be finite and in [0,1]")
    if lo>hi: raise ValueError("q_lcb cannot exceed q_ucb")
    if hi<=b: return "Feasible"
    if lo>b: return "Infeasible"
    return "Indeterminate"


def protocol_aborted(qber_test:float,q_budget:float)->bool:
    """Preserve the source abort rule: abort iff measured test QBER > budget."""
    vals=(qber_test,q_budget)
    if any(isinstance(x,bool) or not isinstance(x,(int,float)) for x in vals):
        raise TypeError("qber_test and q_budget must be numeric")
    q,b=map(float,vals)
    if any(not math.isfinite(x) or not 0<=x<=1 for x in (q,b)):
        raise ValueError("qber_test and q_budget must be finite and in [0,1]")
    return bool(q>b)


def evaluate_binomial_qber(k:int,n:int,q_budget:float,confidence:float=0.95)->dict:
    """Integrate observed QBER, Wilson bounds, feasibility, and abort decision."""
    if isinstance(k,bool) or not isinstance(k,int) or isinstance(n,bool) or not isinstance(n,int):
        raise TypeError("k and n must be integers")
    interval=wilson_interval(k,n,confidence)
    q=float(k/n)
    return {"qber":q,"interval":interval,
        "feasibility":classify_feasibility(interval.lcb,interval.ucb,q_budget),
        "protocol_abort":protocol_aborted(q,q_budget)}


def empirical_outcome_stats(abort_outcomes: Sequence[bool],confidence:float=0.95) -> EmpiricalOutcomeStats:
    n=len(abort_outcomes)
    if n==0: raise ValueError("outcomes cannot be empty")
    if any(not isinstance(x,(bool,)) for x in abort_outcomes):
        raise TypeError("abort outcomes must be booleans")
    na=sum(abort_outcomes); npass=n-na
    pi=wilson_interval(npass,n,confidence); ai=wilson_interval(na,n,confidence)
    return EmpiricalOutcomeStats(n,npass,na,npass/n,na/n,pi.lcb,pi.ucb,ai.lcb,ai.ucb)
