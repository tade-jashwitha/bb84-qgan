"""Project benchmark paired tests using explicit scalar probability routines."""
from __future__ import annotations
import math
from collections import Counter
from typing import Sequence
import numpy as np
from from_scratch.statistics.normal_distribution import normal_cdf
from from_scratch.statistics.special_functions import complementary_error_function, log_gamma_positive


def _beta_fraction(a,b,x,atol=3e-14,max_iter=300):
    """Modified Lentz continued fraction for the incomplete beta function."""
    qab=a+b; qap=a+1.0; qam=a-1.0; tiny=1e-300
    c=1.0; d=1.0-qab*x/qap
    if abs(d)<tiny:d=tiny
    d=1.0/d; h=d
    for m in range(1,max_iter+1):
        m2=2*m; aa=m*(b-m)*x/((qam+m2)*(a+m2))
        d=1.0+aa*d
        if abs(d)<tiny:d=tiny
        c=1.0+aa/c
        if abs(c)<tiny:c=tiny
        d=1.0/d; h*=d*c
        aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2))
        d=1.0+aa*d
        if abs(d)<tiny:d=tiny
        c=1.0+aa/c
        if abs(c)<tiny:c=tiny
        d=1.0/d; delta=d*c; h*=delta
        if abs(delta-1.0)<=atol:return h
    raise ArithmeticError("incomplete-beta continued fraction did not converge")


def regularized_incomplete_beta(x:float,a:float,b:float)->float:
    x,a,b=map(float,(x,a,b))
    if not all(math.isfinite(v) for v in (x,a,b)) or a<=0 or b<=0 or not 0<=x<=1:
        raise ValueError("x must be in [0,1] and a,b positive finite")
    if x==0:return 0.0
    if x==1:return 1.0
    front=math.exp(log_gamma_positive(a+b)-log_gamma_positive(a)-log_gamma_positive(b)+a*math.log(x)+b*math.log1p(-x))
    if x<(a+1.0)/(a+b+2.0): val=front*_beta_fraction(a,b,x)/a
    else: val=1.0-front*_beta_fraction(b,a,1.0-x)/b
    return min(1.0,max(0.0,val))


def student_t_cdf(t:float,df:int)->float:
    t=float(t)
    if isinstance(df,bool) or not isinstance(df,int) or df<1:raise ValueError("df must be a positive integer")
    if math.isnan(t):raise ValueError("t cannot be NaN")
    if t==0:return 0.5
    if t==math.inf:return 1.0
    if t==-math.inf:return 0.0
    x=df/(df+t*t); tail=0.5*regularized_incomplete_beta(x,df/2.0,0.5)
    return 1.0-tail if t>0 else tail


def student_t_two_sided_pvalue(t:float,df:int)->float:
    """Stable two-sided Student t tail using I_(df/(df+t^2))(df/2,1/2)."""
    t=float(t)
    if math.isnan(t):raise ValueError("t cannot be NaN")
    if isinstance(df,bool) or not isinstance(df,int) or df<1:raise ValueError("df must be a positive integer")
    if math.isinf(t):return 0.0
    x=df/(df+t*t)
    return regularized_incomplete_beta(x,df/2.0,0.5)


def student_t_quantile(p:float,df:int,atol:float=2e-13,max_iter:int=160)->float:
    p=float(p)
    if not math.isfinite(p) or not 0<p<1:raise ValueError("p must be strictly between 0 and 1")
    if isinstance(df,bool) or not isinstance(df,int) or df<1:raise ValueError("df must be positive")
    if not math.isfinite(atol) or atol<=0 or max_iter<1:raise ValueError("invalid tolerance or iteration limit")
    if p==0.5:return 0.0
    if p>0.5:return -student_t_quantile(1.0-p,df,atol,max_iter)
    lo,hi=-1.0,0.0
    while student_t_cdf(lo,df)>p:
        lo*=2.0
        if lo < -1e150:break
    for _ in range(max_iter):
        mid=0.5*(lo+hi)
        if student_t_cdf(mid,df)<p:lo=mid
        else:hi=mid
        if hi-lo<=atol*max(1.0,abs(mid)):break
    return 0.5*(lo+hi)


def wilcoxon_signed_rank(differences:Sequence[float])->tuple[float,float]:
    """Two-sided Wilcoxon signed-rank (zero_method='wilcox', auto method).

    Exact sign-permutation probabilities are used for up to 50 nonzero,
    untied absolute differences. Ties use the untied-rank normal approximation
    with tie-corrected variance, matching the benchmark's SciPy convention.
    """
    vals=np.asarray(differences,dtype=np.float64)
    if vals.ndim!=1 or not np.all(np.isfinite(vals)):raise ValueError("differences must be a finite vector")
    vals=vals[vals!=0.0]; n=vals.size
    if n==0:return 0.0,1.0
    absvals=np.abs(vals); order=np.argsort(absvals,kind="mergesort"); ranks=np.empty(n,float)
    groups=[];i=0
    while i<n:
        j=i+1
        while j<n and absvals[order[j]]==absvals[order[i]]:j+=1
        rank=0.5*((i+1)+j); ranks[order[i:j]]=rank; groups.append(j-i);i=j
    wplus=float(np.sum(ranks[vals>0])); total=float(np.sum(ranks)); stat=min(wplus,total-wplus)
    tied=any(count>1 for count in groups)
    if n<=50:
        # SciPy's exact auto branch uses the observed midranks. Every rank is
        # integer or half-integer; doubling ranks yields an integer subset-sum DP.
        doubled=np.rint(2.0*ranks).astype(np.int64)
        sums=int(np.sum(doubled));ways=[0]*(sums+1);ways[0]=1
        for rank in doubled:
            for s in range(len(ways)-1,int(rank)-1,-1):ways[s]+=ways[s-int(rank)]
        observed=int(round(2.0*wplus)); totalways=2**n
        left=sum(ways[:observed+1]); right=sum(ways[observed:])
        return stat,float(min(1.0,2.0*min(left,right)/totalways))
    mean=n*(n+1)/4.0
    tie_correct=sum(t**3-t for t in groups)
    var=(n*(n+1)*(2*n+1)-tie_correct/2.0)/24.0
    if var<=0:return stat,1.0
    z=(wplus-mean)/math.sqrt(var)
    return stat,float(complementary_error_function(abs(z)/math.sqrt(2.0)))


def paired_statistical_comparison(cgan_episodes,baseline_episodes,alpha:float=0.05):
    """Reproduce benchmark's paired mean/t/CI/Wilcoxon summary schema."""
    alpha=float(alpha)
    if not math.isfinite(alpha) or not 0<alpha<1:raise ValueError("alpha must be in (0,1)")
    n=len(cgan_episodes)
    if n!=len(baseline_episodes):raise ValueError("paired episode lists must have equal lengths")
    names=("eve_info_gain","confirmation_abort_rate","confirmation_feasibility_rate","confirmation_mean_qber")
    keymap={"eve_info_gain":"eve_info_gain","confirmation_abort_rate":"abort_rate",
            "confirmation_feasibility_rate":"feasibility_rate","confirmation_mean_qber":"mean_qber"}
    result={}
    for name,key in keymap.items():
        a=np.asarray([e["selection_metrics"][key] if name=="eve_info_gain" else e["confirmation_metrics"][key] for e in cgan_episodes],float)
        b=np.asarray([e["selection_metrics"][key] if name=="eve_info_gain" else e["confirmation_metrics"][key] for e in baseline_episodes],float)
        if a.ndim!=1 or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):raise ValueError("paired metrics must be finite scalars")
        d=a-b; mean=float(np.mean(d)) if n else float("nan")
        sd=float(np.std(d,ddof=1)) if n>1 else 0.0; se=sd/math.sqrt(n) if n else 0.0
        if sd>1e-12 and n>1:
            t=mean/se; p=student_t_two_sided_pvalue(t,n-1)
            crit=student_t_quantile(1.0-alpha/2.0,n-1)
            ci=(mean-crit*se,mean+crit*se); dz=mean/sd
            w,wp=wilcoxon_signed_rank(d)
        else:
            t,p=0.0,1.0;ci=(mean,mean);dz=0.0;w,wp=None,1.0
        result[name]={"cgan_mean":round(float(np.mean(a)),5),"baseline_mean":round(float(np.mean(b)),5),
            "mean_difference":round(mean,5),"std_difference":round(sd,5),"se_difference":round(se,5),
            "ci_95":[round(ci[0],5),round(ci[1],5)],"cohen_dz":round(dz,4),
            "paired_t_statistic":round(t,4),"paired_t_pvalue":p,
            "wilcoxon_w_statistic":w,"wilcoxon_pvalue":wp}
    return result
