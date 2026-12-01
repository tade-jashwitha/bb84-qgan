"""NumPy implementation of the original two-feature condition normalizer."""
from __future__ import annotations
import math
from typing import Sequence
import numpy as np


TRAIN_C01_C16_Q_BUDGET_MEAN=0.08
TRAIN_C01_C16_Q_BUDGET_STD=0.021213203435596427
TRAIN_C01_C16_Q_BUDGET_MIN=0.05
TRAIN_C01_C16_Q_BUDGET_MAX=0.11
TRAIN_C01_C16_GAMMA_HAT_MEAN=0.013625
TRAIN_C01_C16_GAMMA_HAT_STD=0.010833613779344410
TRAIN_C01_C16_GAMMA_HAT_MIN=0.0
TRAIN_C01_C16_GAMMA_HAT_MAX=0.036


class ConditionNormalizer:
    """Modes raw/identity, zscore and minmax; feature order [budget, gamma_hat].

    Defaults are the frozen C01-C16 training constants used by the reference
    checkpoint path. Fit statistics use only records whose partition is train,
    population standard deviation (ddof=0), and do not clip out-of-range inputs.
    """
    SUPPORTED_MODES={"raw","identity","zscore","minmax"}
    def __init__(self,mode="raw",mean=None,std=None,min_val=None,max_val=None):
        mode=str(mode).strip().lower()
        if mode not in self.SUPPORTED_MODES:raise ValueError(f"unsupported mode: {mode}")
        self.mode="raw" if mode=="identity" else mode
        defaults=([TRAIN_C01_C16_Q_BUDGET_MEAN,TRAIN_C01_C16_GAMMA_HAT_MEAN],
          [TRAIN_C01_C16_Q_BUDGET_STD,TRAIN_C01_C16_GAMMA_HAT_STD],
          [TRAIN_C01_C16_Q_BUDGET_MIN,TRAIN_C01_C16_GAMMA_HAT_MIN],
          [TRAIN_C01_C16_Q_BUDGET_MAX,TRAIN_C01_C16_GAMMA_HAT_MAX])
        self.mean=self._pair(mean if mean is not None else defaults[0],"mean")
        self.std=[max(1e-6,x) for x in self._pair(std if std is not None else defaults[1],"std")]
        self.min_val=self._pair(min_val if min_val is not None else defaults[2],"min_val")
        self.max_val=self._pair(max_val if max_val is not None else defaults[3],"max_val")
        if any(b<a for a,b in zip(self.min_val,self.max_val)):raise ValueError("max_val must be >= min_val")
        self.range=[max(1e-6,b-a) for a,b in zip(self.min_val,self.max_val)]

    @staticmethod
    def _pair(values,name):
        v=np.asarray(values,dtype=np.float64)
        if v.shape!=(2,) or not np.all(np.isfinite(v)):raise ValueError(f"{name} must contain two finite values")
        return [float(x) for x in v]

    @classmethod
    def fit_from_training_records(cls,records:Sequence[dict],mode="zscore"):
        rows=[r["condition"] for r in records if r.get("condition",{}).get("partition")=="train"]
        if not rows:raise ValueError("no training records available")
        x=np.asarray([[r["q_budget"],r["gamma_noise_hat"]] for r in rows],dtype=np.float64)
        return cls(mode,mean=np.mean(x,axis=0),std=np.std(x,axis=0,ddof=0),
          min_val=np.min(x,axis=0),max_val=np.max(x,axis=0))

    def _array(self,x):
        a=np.asarray(x)
        if a.ndim==0 or a.shape[-1]!=2:raise ValueError("condition input must have final dimension 2")
        if not np.issubdtype(a.dtype,np.floating):a=a.astype(np.float32)
        if not np.all(np.isfinite(a)):raise ValueError("condition input must be finite")
        return a

    def transform(self,c):
        a=self._array(c)
        if self.mode=="raw":return a.copy()
        if self.mode=="zscore":return (a-np.asarray(self.mean,dtype=a.dtype))/np.asarray(self.std,dtype=a.dtype)
        return (a-np.asarray(self.min_val,dtype=a.dtype))/np.asarray(self.range,dtype=a.dtype)

    def inverse_transform(self,c_norm):
        a=self._array(c_norm)
        if self.mode=="raw":return a.copy()
        if self.mode=="zscore":return a*np.asarray(self.std,dtype=a.dtype)+np.asarray(self.mean,dtype=a.dtype)
        return a*np.asarray(self.range,dtype=a.dtype)+np.asarray(self.min_val,dtype=a.dtype)

    def to_dict(self):return {"mode":self.mode,"mean":self.mean,"std":self.std,
        "min_val":self.min_val,"max_val":self.max_val,"range":self.range}

    @classmethod
    def from_dict(cls,d):return cls(d["mode"],d.get("mean"),d.get("std"),d.get("min_val"),d.get("max_val"))
