"""Explicit NumPy-only regression baselines for latent benign-channel QBER."""
from __future__ import annotations
import time
import numpy as np

from .dataset import FEATURES, TARGET
from ..statistics.quantiles import linear_quantile


def _arrays(records):
    x=np.asarray([[r["observed"][k] for k in FEATURES] for r in records],dtype=np.float64)
    y=np.asarray([r["ground_truth"][TARGET] for r in records],dtype=np.float64)
    return x,y


def _scale_fit(x):
    mean=x.mean(axis=0); scale=x.std(axis=0); scale[scale<1e-12]=1.0
    return mean,scale


def _linear_train(x,y,epochs=1200,lr=.03,l2=.001):
    # MSE: L=(1/2m)||Xw+b-y||^2 + lambda/2 ||w||^2.
    # Full batch gradient descent with the analytic gradient.
    xb=np.column_stack((x,np.ones(len(x)))); w=np.zeros(xb.shape[1]); m=len(y)
    for _ in range(epochs):
        residual=xb@w-y
        grad=(xb.T@residual)/m
        grad[:-1]+=l2*w[:-1]
        w-=lr*grad
    return w


def _mlp_init(n_features,seed,width=8):
    rng=np.random.default_rng(seed)
    return {"w1":rng.normal(0,np.sqrt(2/n_features),(n_features,width)),"b1":np.zeros(width),
            "w2":rng.normal(0,np.sqrt(2/width),(width,1)),"b2":np.zeros(1)}


def _mlp_forward(x,p):
    z1=x@p["w1"]+p["b1"]; h=np.maximum(z1,0); out=(h@p["w2"]+p["b2"]).reshape(-1)
    return out,(x,z1,h)


def _mlp_train(x,y,seed,epochs,lr=.006,width=8):
    # MSE and exact ReLU backprop; Adam moments are updated explicitly.
    p=_mlp_init(x.shape[1],seed,width); m={k:np.zeros_like(v) for k,v in p.items()}; v={k:np.zeros_like(a) for k,a in p.items()}
    beta1,beta2,eps=.9,.999,1e-8
    for step in range(1,epochs+1):
        pred,(cache_x,z1,h)=_mlp_forward(x,p); delta=(2*(pred-y)/len(y))[:,None]
        grads={"w2":h.T@delta,"b2":delta.sum(axis=0)}
        dh=delta@p["w2"].T; dz=dh*(z1>0)
        grads["w1"]=cache_x.T@dz; grads["b1"]=dz.sum(axis=0)
        for key in p:
            m[key]=beta1*m[key]+(1-beta1)*grads[key]; v[key]=beta2*v[key]+(1-beta2)*grads[key]**2
            mh=m[key]/(1-beta1**step); vh=v[key]/(1-beta2**step)
            p[key]-=lr*mh/(np.sqrt(vh)+eps)
    return p


def _predict(name,model,x):
    if name=="empirical_observed_qber": return x[:,FEATURES.index("observed_qber")].copy()
    if name=="constant_prior": return np.full(len(x),model["mean"])
    if name=="linear_ridge": return np.column_stack((x,np.ones(len(x))))@model["weights"]
    if name=="mlp": return _mlp_forward(x,model)[0]
    raise KeyError(name)


def fit_baselines(train_records,validation_records,seeds=(11,29,47)):
    """Fit transforms on train; select MLP epoch only on validation."""
    xt,yt=_arrays(train_records); xv,yv=_arrays(validation_records)
    mean,scale=_scale_fit(xt); xts=(xt-mean)/scale; xvs=(xv-mean)/scale
    models={"constant_prior":{"mean":float(yt.mean())},"empirical_observed_qber":None}
    t0=time.perf_counter(); weights=_linear_train(xts,yt); linear_seconds=time.perf_counter()-t0
    models["linear_ridge"]={"weights":weights,"feature_mean":mean,"feature_scale":scale,"train_seconds":linear_seconds}
    # Predetermined small grid; validation MAE chooses stopping epoch; ties choose fewer epochs.
    selected=[]
    for seed in seeds:
        best=None
        for epochs in (150,400,900):
            t0=time.perf_counter(); candidate=_mlp_train(xts,yt,seed,epochs); elapsed=time.perf_counter()-t0
            pred=_mlp_forward(xvs,candidate)[0]; mae=float(np.mean(np.abs(pred-yv)))
            key=(mae,epochs,seed)
            if best is None or key<best[0]: best=(key,candidate,elapsed,seed,epochs)
        selected.append(best)
    models["mlp"]={"replicates":[{"parameters":b[1],"train_seconds":b[2],"seed":b[3],
        "selected_epochs":b[4],"validation_mae":b[0][0]} for b in selected],
        "feature_mean":mean,"feature_scale":scale,
        "train_seconds":sum(b[2] for b in selected)}
    return models


def predict_model(name,model,records):
    x,y=_arrays(records)
    if name in ("linear_ridge","mlp"): x=(x-model["feature_mean"])/model["feature_scale"]
    if name=="mlp": pred=np.stack([_mlp_forward(x,r["parameters"])[0] for r in model["replicates"]])
    else: pred=_predict(name,model,x)
    return np.clip(pred,0,1),y


def parameter_count(name,model):
    if name in ("constant_prior","empirical_observed_qber"): return 0
    if name=="linear_ridge": return int(model["weights"].size)
    return int(sum(a.size for a in model["replicates"][0]["parameters"].values()))


def evaluate_regression(pred,target,records,*,seed=73,bootstrap_reps=1000):
    pred=np.asarray(pred,float); target=np.asarray(target,float); err=pred-target
    if pred.shape!=target.shape or len(pred)!=len(records): raise ValueError("prediction/target mismatch")
    groups=sorted(set(r["scenario_group_id"] for r in records))
    group_mae=np.asarray([np.mean(np.abs(err[[r["scenario_group_id"]==g for r in records]])) for g in groups])
    rng=np.random.default_rng(seed); boots=np.empty(bootstrap_reps)
    for i in range(bootstrap_reps): boots[i]=rng.choice(group_mae,len(group_mae),replace=True).mean()
    observed=np.asarray([r["observed"]["observed_qber"] for r in records])
    lo=np.asarray([r["observed"]["wilson_lcb"] for r in records]); hi=np.asarray([r["observed"]["wilson_ucb"] for r in records])
    by_n={}
    for n in sorted(set(r["observed"]["transmitted_count"] for r in records)):
        mask=np.asarray([r["observed"]["transmitted_count"]==n for r in records])
        by_n[str(n)]={"count":int(mask.sum()),"empirical_interval_coverage":float(np.mean((target[mask]>=lo[mask])&(target[mask]<=hi[mask]))),"mean_interval_width":float(np.mean(hi[mask]-lo[mask]))}
    quantiles=linear_quantile(err,[0.0,.05,.25,.5,.75,.95,1.0])
    return {"count":len(pred),"mae":float(np.mean(np.abs(err))),"rmse":float(np.sqrt(np.mean(err**2))),"bias":float(np.mean(err)),
        "signed_error_quantiles":{"min":float(quantiles[0]),"p05":float(quantiles[1]),"p25":float(quantiles[2]),"median":float(quantiles[3]),"p75":float(quantiles[4]),"p95":float(quantiles[5]),"max":float(quantiles[6])},
        "empirical_wilson_coverage_of_ground_truth":float(np.mean((target>=lo)&(target<=hi))),
        "mean_observed_wilson_width":float(np.mean(hi-lo)),"by_transmitted_count":by_n,
        "group_bootstrap_mae_95_percentile_interval":[float(linear_quantile(boots,.025)),float(linear_quantile(boots,.975))],
        "number_of_scenario_groups":len(groups),"direct_observation_mae":float(np.mean(np.abs(observed-target)))}
