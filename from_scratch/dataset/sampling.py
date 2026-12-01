"""Dataset filtering, feature arrays and explicit probability-based sampling."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from from_scratch.dataset.schema import record_to_arrays
from from_scratch.dataset.normalization import ConditionNormalizer
from from_scratch.math.probability import softmax, sample_categorical


def normalized_sample_probabilities(weights):
    w=np.asarray(weights,dtype=np.float64)
    if w.ndim!=1 or w.size==0 or not np.all(np.isfinite(w)) or np.any(w<0):
        raise ValueError("weights must be a nonempty finite nonnegative vector")
    if not np.any(w>0):raise ValueError("at least one weight must be positive")
    scaled=w/float(np.max(w))
    return scaled/float(np.sum(scaled))


def sample_indices(weights,num_samples:int,rng,replacement:bool=True):
    w=np.asarray(weights,dtype=np.float64)
    if w.ndim!=1 or not w.size:raise ValueError("weights must be a nonempty vector")
    if isinstance(num_samples,bool) or not isinstance(num_samples,(int,np.integer)) or num_samples<0:
        raise ValueError("num_samples must be a nonnegative integer")
    if rng is None:raise TypeError("an explicit seeded generator is required")
    p=normalized_sample_probabilities(w);out=np.empty(int(num_samples),dtype=np.int64)
    if replacement:
        for i in range(out.size):out[i]=sample_categorical(p,rng)
    else:
        if num_samples>np.count_nonzero(p):raise ValueError("cannot draw more positive-weight items than available without replacement")
        remaining=p.copy()
        for i in range(out.size):
            j=sample_categorical(remaining,rng);out[i]=j;remaining[j]=0.0
            if i+1<out.size:remaining=normalized_sample_probabilities(remaining)
    return out


@dataclass
class PolicyDataset:
    records:tuple
    conditions:np.ndarray
    policies:np.ndarray
    info_gains:np.ndarray
    sample_weights:np.ndarray
    sample_probabilities:np.ndarray
    partition:str|None

    @classmethod
    def from_records(cls,records,partition=None,filter_feasible=True,tau_I=0.10,
                     include_null=None,normalizer:ConditionNormalizer|None=None):
        if partition is not None and partition not in ("train","val","test"):
            raise ValueError("partition must be train, val, test, or None")
        tau=float(tau_I)
        if not math.isfinite(tau):raise ValueError("tau_I must be finite")
        tau=max(1e-4,tau)
        nulls=(partition is None) if include_null is None else bool(include_null)
        kept=[]
        for r in records:
            if partition is not None and r.get("condition",{}).get("partition")!=partition:continue
            if not nulls and r.get("attack_family")=="Null":continue
            if filter_feasible and r.get("derived_evaluation",{}).get("feasibility_category")!="Feasible":continue
            kept.append(r)
        conditions=[];policies=[];infos=[]
        info_values=[]
        for r in kept:
            c,a,i,_=record_to_arrays(r)
            if normalizer is not None:c=normalizer.transform(c)
            conditions.append(c);policies.append(a);infos.append(i)
            info_values.append(float(r["raw_observation"]["eve_info_gain"]))
        n=len(kept)
        c_arr=np.asarray(conditions,dtype=np.float32).reshape((n,2))
        a_arr=np.asarray(policies,dtype=np.float32).reshape((n,5))
        i_arr=np.asarray(infos,dtype=np.float32).reshape((n,1))
        if n:
            # Source weight exp(I_AE/tau); a common log shift leaves its
            # WeightedRandomSampler distribution unchanged and prevents overflow.
            logw=np.asarray(info_values,dtype=np.float64)/tau
            probs=softmax(logw)
            with np.errstate(over="ignore",under="ignore"):
                weights=np.exp(logw)
            if not np.all(np.isfinite(weights)) or not np.any(weights>0):
                weights=np.exp(logw-np.max(logw))
        else:weights=np.empty((0,),np.float64);probs=np.empty((0,),np.float64)
        return cls(tuple(kept),c_arr,a_arr,i_arr,weights,probs,partition)

    def __len__(self):return len(self.records)

    def __getitem__(self,index):
        i=int(index)
        if i<0:i+=len(self)
        if not 0<=i<len(self):raise IndexError(index)
        return {"condition":self.conditions[i],"policy":self.policies[i],
            "info_gain":self.info_gains[i],"weight":self.sample_weights[i]}
