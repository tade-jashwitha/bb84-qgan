"""Stable NumPy loss functions and the original V3/V5 physical objectives."""
import numpy as np
from from_scratch.models.activations import sigmoid


def _same_finite(a,b,name):
    x=np.asarray(a);y=np.asarray(b)
    if x.shape!=y.shape:raise ValueError(f"{name} operands must have identical shapes")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):raise ValueError(f"{name} operands must be finite")
    return x,y


def _reduce(value,reduction):
    if reduction=="none":return value
    if reduction=="mean":return float(np.mean(value))
    if reduction=="sum":return float(np.sum(value))
    raise ValueError("reduction must be 'none', 'mean', or 'sum'")


def binary_cross_entropy_with_logits(logits,targets,reduction="mean",*,return_gradient=False):
    """BCEWithLogits using max(x,0)-xy+log1p(exp(-abs(x)))."""
    x,y=_same_finite(logits,targets,"BCE")
    if np.any((y<0)|(y>1)):raise ValueError("targets must lie in [0,1]")
    loss=np.maximum(x,0)-x*y+np.log1p(np.exp(-np.abs(x)))
    result=_reduce(loss,reduction)
    if not return_gradient:return result
    grad=sigmoid(x)-y
    if reduction=="mean":grad=grad/x.size
    return result,grad


def mean_squared_error(prediction,target,reduction="mean",*,return_gradient=False):
    x,y=_same_finite(prediction,target,"MSE")
    loss=(x-y)**2;result=_reduce(loss,reduction)
    if not return_gradient:return result
    grad=2*(x-y)
    if reduction=="mean":grad=grad/x.size
    return result,grad


def _binary_entropy_and_derivative(p):
    """Source entropy with clamp [1e-7,1-1e-7]; clamp derivative outside is zero."""
    p=np.asarray(p);clipped=np.clip(p,1e-7,1-1e-7)
    h=-(clipped*np.log2(clipped)+(1-clipped)*np.log2(1-clipped))
    dh=np.log2((1-clipped)/clipped)
    # torch.clamp routes the derivative through values exactly on either boundary.
    dh=np.where((p>=1e-7)&(p<=1-1e-7),dh,0.0)
    return h,dh


def physical_objective_v5(output,condition,qber_target,*,return_gradients=False):
    """Original V5 ST family-gated information and predicted-QBER penalty."""
    family=np.asarray(output["family_weights"]);alpha=np.asarray(output["alpha"]).reshape(-1,1)
    theta=np.asarray(output["theta_E_rad"]).reshape(-1,1);c=np.asarray(condition);target=np.asarray(qber_target).reshape(-1,1)
    n=family.shape[0]
    if family.shape!=(n,2) or alpha.shape!=(n,1) or theta.shape!=(n,1) or c.shape!=(n,2) or target.shape!=(n,1) or n<1:
        raise ValueError("physical objective batch shapes do not match")
    if not all(np.all(np.isfinite(x)) for x in (family,alpha,theta,c,target)):raise ValueError("physical objective inputs must be finite")
    selected=np.zeros_like(family);selected[np.arange(n),np.argmax(family,axis=1)]=1
    # Forward is hard selected; derivative is identity w.r.t. soft family weights.
    gate=selected
    noise=c[:,1:2];p_error=(1-np.sin(theta))/2;entropy,_=_binary_entropy_and_derivative(p_error)
    info_pir=alpha/2;info_probe=.5*(1-entropy)
    d_pir=alpha/4;d_probe=(1-np.cos(theta))/4
    information=gate[:,0:1]*info_pir+gate[:,1:2]*info_probe
    disturbance=gate[:,0:1]*d_pir+gate[:,1:2]*d_probe
    predicted=noise+disturbance-2*noise*disturbance
    violation=np.maximum(predicted-target,0)
    penalty=((violation/.05)**2).mean()
    result={"information":float(information.mean()),"predicted_qber":float(predicted.mean()),
            "feasibility_penalty":float(penalty),"selected_family":selected}
    if not return_gradients:return result
    # Each returned gradient is for the corresponding output tensor; qber target and conditions are treated as constants by the V5 trainer.
    _,dh=_binary_entropy_and_derivative(p_error)
    dinfo_alpha=gate[:,0:1]*.5
    dp_dtheta=-.5*np.cos(theta)
    dinfo_theta=gate[:,1:2]*(-.5*dh*dp_dtheta)
    dinfo_family=np.concatenate((info_pir,info_probe),axis=1)/n
    # loss combines +2*penalty -2*information; return raw measure derivatives.
    dpred_factor=(2*violation/(.05**2*n))*(1-2*noise)
    dpen_alpha=dpred_factor*(gate[:,0:1]/4)
    ddprobe=np.sin(theta)/4
    dpen_theta=dpred_factor*(gate[:,1:2]*ddprobe)
    dpen_family=np.concatenate((d_pir,d_probe),axis=1)*dpred_factor
    gradients={"family_weights":dinfo_family,"alpha":dinfo_alpha/n,"theta_E_rad":dinfo_theta/n}
    # Physical penalty path is additive; scale later at objective composition.
    gradients["family_weights_penalty"]=dpen_family
    gradients["alpha_penalty"]=dpen_alpha
    gradients["theta_E_rad_penalty"]=dpen_theta
    return result,gradients


def feasibility_loss_v3(output,conditions,*,safety_margin=.015,scale=.05,return_gradients=False):
    """V3 differentiable family-weighted disturbance penalty (not a QBER classifier)."""
    w=np.asarray(output['family_weights']);alpha=np.asarray(output['alpha']).reshape(-1,1);theta=np.asarray(output['theta_E_rad']).reshape(-1,1);c=np.asarray(conditions)
    n=w.shape[0]
    if w.shape!=(n,2) or alpha.shape!=(n,1) or theta.shape!=(n,1) or c.shape!=(n,2) or n<1:raise ValueError("V3 feasibility input shapes are invalid")
    if not np.isfinite(safety_margin) or not np.isfinite(scale) or scale<=0:raise ValueError("invalid feasibility margin or scale")
    budget=c[:,0:1];noise=c[:,1:2];safe=np.maximum(budget-safety_margin,0)
    dp=alpha/4;dq=np.sin(theta)**2
    qp=noise+dp-2*noise*dp;qq=noise+dq-2*noise*dq
    vp=np.maximum(qp-safe,0);vq=np.maximum(qq-safe,0)
    terms=w[:,0:1]*(vp/scale)**2+w[:,1:2]*(vq/scale)**2
    value=float(terms.mean())
    if not return_gradients:return value
    activep=(qp>safe).astype(w.dtype);activeq=(qq>safe).astype(w.dtype)
    coeffp=2*w[:,0:1]*vp/(scale**2*n)*activep;coeffq=2*w[:,1:2]*vq/(scale**2*n)*activeq
    ddp_dalpha=(1-2*noise)/4;ddq_dtheta=(1-2*noise)*np.sin(2*theta)
    grads={"family_weights":np.concatenate(((vp/scale)**2,(vq/scale)**2),axis=1)/n,
           "alpha":coeffp*ddp_dalpha,"theta_E_rad":coeffq*ddq_dtheta}
    return value,grads


def compose_v5_generator_loss(adversarial,matching,physical,*,matching_weight=.1,feasibility_weight=2.,information_weight=-2.):
    """Original V5 generator objective and component scales."""
    total=float(adversarial)+matching_weight*float(matching)+feasibility_weight*physical['feasibility_penalty']+information_weight*physical['information']
    return total,{"adversarial":1.0,"matching":matching_weight,"feasibility_penalty":feasibility_weight,"information":information_weight}
