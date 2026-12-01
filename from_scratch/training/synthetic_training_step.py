"""Controlled synthetic V5 GAN update; never opens research data/checkpoints."""
import numpy as np
from from_scratch.training.manual_backpropagation import (conditional_discriminator_backward,
    conditional_generator_backward,conditional_quantum_generator_backward)
from from_scratch.training.gradient_utilities import clip_grad_norm
from from_scratch.training.losses import binary_cross_entropy_with_logits,mean_squared_error,physical_objective_v5
from from_scratch.models.activations import sigmoid


def direct_parameters(model,role):
    """Return named references to trainable arrays, excluding SN buffers."""
    if role=="generator" and hasattr(model,"heads"):
        result={}
        for i,(linear,norm,_) in enumerate(model.layers):
            base=4*i
            result.update({f"trunk.{base}.weight":linear.weight,f"trunk.{base}.bias":linear.bias,
                           f"trunk.{base+1}.weight":norm.weight,f"trunk.{base+1}.bias":norm.bias})
        for n,l in model.heads.items():result.update({f"{n}.weight":l.weight,f"{n}.bias":l.bias})
        return result
    if role=="generator" and hasattr(model,"readout"):
        result={"weights":model.weights}
        for n,l in (("latent_encoder",model.encoder.latent_encoder),("condition_encoder",model.encoder.condition_encoder),
                     ("readout.0",model.readout.linear1),("readout.2",model.readout.linear2)):
            result[n+".weight"]=l.weight;result[n+".bias"]=l.bias
        return result
    if role=="discriminator":
        result={}
        for i,(layer,_) in enumerate(model.layers):
            base=3*i;name=f"net.{base}."
            if hasattr(layer,"effective_weight"):result[name+"parametrizations.weight.original"]=layer.weight
            else:result[name+"weight"]=layer.weight
            result[name+"bias"]=layer.bias
        return result
    raise ValueError("unrecognized model role")


def _add_grads(dst,src):
    for k,v in src.items():dst[k]=dst.get(k,0)+v
    return dst


def controlled_v5_step(generator,discriminator,optimizer_g,optimizer_d,real,condition,latent,*,qber_target,uniform=None,dropout_masks=None,generator_dropout_masks=None,max_grad_norm=1.0):
    """One deterministic G/D update for small synthetic batches.

    This exercises the original V5 objective and update order without touching
    project datasets, checkpoints, or research evaluation routines.
    """
    n=len(condition)
    if n<1 or len(real)!=n or len(latent)!=n:raise ValueError("synthetic batch lengths must match")
    generator.train();discriminator.train()
    # D update: fake policy is detached from the generator graph.
    fake_out,fake_cache=generator.forward(latent,condition,uniform=uniform,dropout_masks=generator_dropout_masks,return_intermediates=True) if hasattr(generator,"heads") else generator.forward(latent,condition,return_intermediates=True)
    fake=fake_out["masked_policy"].copy()
    dr,cr=discriminator.forward(real,condition,dropout_masks=dropout_masks,return_intermediates=True)
    df,cf=discriminator.forward(fake,condition,dropout_masks=dropout_masks,return_intermediates=True)
    ld_r,gd_r=binary_cross_entropy_with_logits(dr,np.ones_like(dr),return_gradient=True)
    ld_f,gd_f=binary_cross_entropy_with_logits(df,np.zeros_like(df),return_gradient=True)
    gr,_=conditional_discriminator_backward(discriminator,real,condition,gd_r,forward_result=(dr,cr))
    gf,_=conditional_discriminator_backward(discriminator,fake,condition,gd_f,forward_result=(df,cf))
    dgrads=_add_grads(gr,gf)
    dgrads={k:v for k,v in dgrads.items() if k in direct_parameters(discriminator,"discriminator")}
    optimizer_d.step(dgrads)

    # Generator update: discriminator parameters are frozen but its input VJP remains live.
    if hasattr(generator,"heads"):
        gen_out,gen_cache=generator.forward(latent,condition,uniform=uniform,dropout_masks=generator_dropout_masks,return_intermediates=True)
    else:gen_out,gen_cache=generator.forward(latent,condition,return_intermediates=True)
    sn_before={i:(layer.u.copy(),layer.v.copy()) for i,(layer,_) in enumerate(discriminator.layers) if hasattr(layer,"u")}
    dlogits,dcache=discriminator.forward(gen_out["masked_policy"],condition,dropout_masks=dropout_masks,return_intermediates=True)
    sn_updated=any(not np.array_equal(layer.u,sn_before[i][0]) or not np.array_equal(layer.v,sn_before[i][1])
                   for i,(layer,_) in enumerate(discriminator.layers) if i in sn_before)
    _,gmask=binary_cross_entropy_with_logits(dlogits,np.ones_like(dlogits),return_gradient=True)
    _,gmask=conditional_discriminator_backward(discriminator,gen_out["masked_policy"],condition,gmask,forward_result=(dlogits,dcache),compute_parameter_grads=False)
    _,gmatch=mean_squared_error(gen_out["masked_policy"],real,return_gradient=True)
    policy_cotangent=gmask["policy"]+0.1*gmatch
    physical,pg=physical_objective_v5(gen_out,condition,qber_target,return_gradients=True)
    cot={"masked_policy":policy_cotangent,
         "family_weights":2*pg["family_weights_penalty"]-2*pg["family_weights"],
         "alpha":2*pg["alpha_penalty"]-2*pg["alpha"],
         "theta_E_rad":2*pg["theta_E_rad_penalty"]-2*pg["theta_E_rad"]}
    if hasattr(generator,"heads"):
        ggrads,gin=conditional_generator_backward(generator,latent,condition,cot,uniform=uniform,forward_result=(gen_out,gen_cache),return_input_gradient=True)
    else:ggrads,gin=conditional_quantum_generator_backward(generator,latent,condition,cot)
    clipped,gnorm=clip_grad_norm(ggrads,max_grad_norm)
    d_before_g={k:v.copy() for k,v in direct_parameters(discriminator,"discriminator").items()}
    optimizer_g.step(clipped)
    d_after_g=direct_parameters(discriminator,"discriminator")
    d_unchanged=all(np.array_equal(d_before_g[k],d_after_g[k]) for k in d_before_g)
    return {"loss_d":ld_r+ld_f,"loss_g":binary_cross_entropy_with_logits(dlogits,np.ones_like(dlogits))+0.1*mean_squared_error(gen_out["masked_policy"],real)+2*physical["feasibility_penalty"]-2*physical["information"],
            "grad_norm_g":gnorm,"generator_input_gradients":gin,"d_gradients":dgrads,"g_gradients":clipped,
            "spectral_state_updated_during_frozen_g_pass":sn_updated,"discriminator_parameters_unchanged_during_g_step":d_unchanged}
