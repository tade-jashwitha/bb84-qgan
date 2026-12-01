"""Explicit backward pass for Phase 5 conditional generator and discriminator."""
import numpy as np
from .gradient_utilities import linear_backward, layer_norm_backward, softmax_backward, spectral_norm_backward
from .parameter_shift_gradients import parameter_shift_vjp


def conditional_generator_backward(model, z, c, output_cotangents, *, tau=1.0, uniform=None, hard=False, rng=None, dropout_masks=None, forward_result=None, return_input_gradient=False):
    """Return named parameter gradients for the Phase 5 generator.

    Cotangents may be supplied for masked_policy, family_weights, alpha,
    beta, theta_norm, or theta_E_rad. Hard Gumbel samples use the usual
    straight-through softmax surrogate; fixed gumbel_noise makes it repeatable.
    """
    if tau<=0:raise ValueError("tau must be positive")
    out,cache=forward_result if forward_result is not None else model.forward(z,c,tau=tau,hard=hard,use_gumbel=model.training,uniform=uniform,rng=rng,dropout_masks=dropout_masks,return_intermediates=True)
    b=out["family_weights"].shape[0]; grads={}; head_grads={}
    gf=np.zeros_like(out["family_weights"]); ga=np.zeros_like(out["alpha"]); gb=np.zeros_like(out["beta"]); gt=np.zeros_like(out["theta_norm"])
    for key,val in output_cotangents.items():
        v=np.asarray(val)
        if key=="masked_policy":
            if v.shape!=out[key].shape:raise ValueError("masked policy cotangent shape mismatch")
            w=out["family_weights"]; a=out["alpha"]; beta=out["beta"];t=out["theta_norm"]
            gf[:,0:1]+=v[:,0:1]+v[:,2:3]*a+v[:,3:4]*beta
            gf[:,1:2]+=v[:,1:2]+v[:,4:5]*t
            ga+=v[:,2:3]*w[:,0:1];gb+=v[:,3:4]*w[:,0:1];gt+=v[:,4:5]*w[:,1:2]
        elif key=="family_weights":gf+=v
        elif key=="alpha":ga+=v
        elif key=="beta":gb+=v
        elif key=="theta_norm":gt+=v
        elif key=="theta_E_rad":gt+=v*(np.pi/4)
        else:raise ValueError(f"unsupported output cotangent: {key}")
    fam=cache["family_soft"]
    gf_logit=softmax_backward(fam,gf)/tau if model.training else softmax_backward(fam,gf)
    head_grads["family_head"]=gf_logit
    head_grads["pir_head"]=np.concatenate((ga*out["alpha"]*(1-out["alpha"]),gb*out["beta"]*(1-out["beta"])),axis=1)
    head_grads["probe_head"]=gt*out["theta_norm"]*(1-out["theta_norm"])
    dh=np.zeros_like(cache["trunk.7"] if "trunk.7" in cache else cache[f"trunk.{4*(len(model.layers)-1)+3}"])
    for name,g in head_grads.items():
        layer=model.heads[name];dx,dw,db=linear_backward(cache[f"trunk.{4*(len(model.layers)-1)+3}"],layer.weight,g)
        grads[f"{name}.weight"]=dw;grads[f"{name}.bias"]=db;dh+=dx
    for i in reversed(range(len(model.layers))):
        linear,norm,drop=model.layers[i];base=4*i
        saved_mask=cache["dropout_masks"].get(i)
        mask=(np.asarray(saved_mask,dtype=dh.dtype)/(1-drop.probability)) if model.training and drop.probability and saved_mask is not None else (1 if not model.training or drop.probability==0 else None)
        if mask is None:raise ValueError("training dropout requires the exact forward dropout mask for backward")
        dh=dh*mask
        act=cache[f"trunk.{base+2}"];dh=dh*np.where(act>0,1.,.2)
        norm_input=cache[f"trunk.{base}"]
        dh,dgamma,dbeta=layer_norm_backward(norm_input,norm.weight,dh,norm.eps)
        grads[f"trunk.{base+1}.weight"]=dgamma;grads[f"trunk.{base+1}.bias"]=dbeta
        dx,dw,db=linear_backward(cache["input"] if i==0 else cache[f"trunk.{base-1}"],linear.weight,dh)
        grads[f"trunk.{base}.weight"]=dw;grads[f"trunk.{base}.bias"]=db;dh=dx
    if return_input_gradient:return grads,{"latent":dh[:,:model.latent_dim],"condition":dh[:,model.latent_dim:]}
    return grads


def conditional_quantum_generator_backward(model,z,c,output_cotangents):
    """Manual hybrid VJP for Phase 6 QGAN outputs and all trainable parameters."""
    out,cache=model.forward(z,c,return_intermediates=True)
    b=out["family_weights"].shape[0];device_dtype=model.dtype
    gf=np.zeros_like(out["family_weights"]);ga=np.zeros_like(out["alpha"]);gb=np.zeros_like(out["beta"]);gt=np.zeros_like(out["theta_norm"])
    for key,value in output_cotangents.items():
        v=np.asarray(value)
        if key=="masked_policy":
            w=out["family_weights"];a=out["alpha"];beta=out["beta"];t=out["theta_norm"]
            if v.shape!=(b,5):raise ValueError("masked policy cotangent shape mismatch")
            gf[:,0:1]+=v[:,0:1]+v[:,2:3]*a+v[:,3:4]*beta;gf[:,1:2]+=v[:,1:2]+v[:,4:5]*t
            ga+=v[:,2:3]*w[:,0:1];gb+=v[:,3:4]*w[:,0:1];gt+=v[:,4:5]*w[:,1:2]
        elif key=="family_weights":gf+=v
        elif key=="alpha":ga+=v
        elif key=="beta":gb+=v
        elif key=="theta_norm":gt+=v
        elif key=="theta_E_rad":gt+=v*(np.pi/4)
        else:raise ValueError(f"unsupported output cotangent: {key}")
    logits=cache["readout_logits"];hidden=cache["readout_hidden"];features=cache["readout_features"]
    gl=np.concatenate((softmax_backward(out["family_weights"],gf),ga*out["alpha"]*(1-out["alpha"]),gb*out["beta"]*(1-out["beta"]),gt*out["theta_norm"]*(1-out["theta_norm"])),axis=1)
    readout=model.readout;gh,dw2,db2=linear_backward(hidden,readout.linear2.weight,gl)
    gh=gh*(1-hidden*hidden);gfeatures,dw1,db1=linear_backward(features,readout.linear1.weight,gh)
    gp=gfeatures[:,:4];gc_scaled=gfeatures[:,4:]
    qgrad=parameter_shift_vjp(model.circuit,cache["z_angles"],cache["condition_angles"],model.weights,gp)
    grads={"weights":qgrad["weights"]}
    enc=model.encoder
    gz_linear=qgrad["z_angles"]*(np.pi*(1-cache["z_angles"]**2/np.pi**2))
    gc_linear=qgrad["condition_angles"]*(np.pi*(1-cache["condition_angles"]**2/np.pi**2))
    dz,dwz,dbz=linear_backward(np.asarray(z).reshape(-1,enc.latent_dim),enc.latent_encoder.weight,gz_linear)
    dc,dwc,dbc=linear_backward(cache["condition_scaled"],enc.condition_encoder.weight,gc_linear)
    # Condition features also enter the readout directly; clipped normalized inputs have zero derivative outside [-4,4].
    raw=(np.asarray(c).reshape(-1,2)-enc.condition_center)/enc.condition_scale
    dc_total=(dc+gc_scaled)*((raw>=-4)&(raw<=4))/enc.condition_scale
    grads.update({"latent_encoder.weight":dwz,"latent_encoder.bias":dbz,"condition_encoder.weight":dwc,"condition_encoder.bias":dbc,
                  "readout.0.weight":dw1,"readout.0.bias":db1,"readout.2.weight":dw2,"readout.2.bias":db2})
    return grads,{"latent":dz,"condition":dc_total}


def conditional_discriminator_backward(model,policy,condition,logit_cotangent,*,rng=None,dropout_masks=None,forward_result=None,compute_parameter_grads=True):
    """Backpropagate discriminator logits, optionally returning trainable gradients.

    The cache is created by the same forward call, so the exact dropout masks
    and spectral-normalization power-iteration state used by the logits are
    reused. Frozen-discriminator mode returns input cotangents and an empty
    parameter-gradient dictionary, matching requires_grad_(False).
    """
    logits,cache=forward_result if forward_result is not None else model.forward(policy,condition,rng=rng,dropout_masks=dropout_masks,return_intermediates=True)
    g=np.asarray(logit_cotangent,dtype=model.dtype)
    if g.ndim==1:g=g[:,None]
    if g.shape!=logits.shape:raise ValueError("logit cotangent shape mismatch")
    grads={};
    for i in reversed(range(len(model.layers))):
        layer,drop=model.layers[i];base=3*i;x=cache[f"input.{base}"]
        if i<len(model.layers)-1:
            mask=cache["dropout_masks"].get(i)
            if model.training and drop.probability:
                if mask is None:raise RuntimeError("missing exact dropout mask from discriminator forward")
                g=g*mask.astype(g.dtype)/(1-drop.probability)
            activation=cache[f"net.{base+1}"]
            g=g*np.where(activation>0,1.,.2)
        if hasattr(layer,"effective_weight"):
            rec=cache["spectral"][i];effective=rec["effective_weight"]
            dx,dweff,db=linear_backward(x,effective,g)
            if compute_parameter_grads:
                dw=spectral_norm_backward(rec["weight"],rec["u"],rec["v"],rec["sigma"],dweff)
                grads[f"net.{base}.parametrizations.weight.original"]=dw
                grads[f"net.{base}.parametrizations.weight.0._u"]=np.zeros_like(rec["u"])
                grads[f"net.{base}.parametrizations.weight.0._v"]=np.zeros_like(rec["v"])
        else:
            dx,dw,db=linear_backward(x,layer.weight,g)
            if compute_parameter_grads:grads[f"net.{base}.weight"]=dw
        if compute_parameter_grads:grads[f"net.{base}.bias"]=db
        g=dx
    return grads,{"policy":g[:,:model.policy_dim],"condition":g[:,model.policy_dim:]}
