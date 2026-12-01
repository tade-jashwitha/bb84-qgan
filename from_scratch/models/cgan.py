"""Original BB84 conditional generator, expressed as NumPy forward equations."""
import math
import numpy as np
from .layers import Linear, LayerNorm, Dropout
from .activations import leaky_relu, sigmoid, softmax
from .gumbel import gumbel_softmax
from .parameters import ParameterCollection


def canonical_mask_policy(family_weights, alpha, beta, theta_norm):
    w = np.asarray(family_weights)
    if w.ndim == 1: w = w[None, :]
    vals = []
    for x in (alpha, beta, theta_norm):
        v = np.asarray(x)
        if v.ndim == 1: v = v[:, None]
        vals.append(v)
    if w.ndim != 2 or w.shape[1] != 2 or any(v.shape != (w.shape[0], 1) for v in vals):
        raise ValueError("family weights and scalar heads have incompatible batch shapes")
    a,b,t=vals
    return np.concatenate((w[:,0:1],w[:,1:2],w[:,0:1]*a,w[:,0:1]*b,w[:,1:2]*t),axis=1)


class ConditionalGenerator:
    def __init__(self, latent_dim=16, condition_dim=2, hidden_dims=(128,128), dropout=0.1,
                 *, parameters=None, seed=None, dtype=np.float32):
        self.latent_dim,self.condition_dim=int(latent_dim),int(condition_dim)
        self.hidden_dims=tuple(int(h) for h in hidden_dims); self.dropout_p=float(dropout); self.dtype=np.dtype(dtype)
        if self.latent_dim<1 or self.condition_dim<1 or not self.hidden_dims or min(self.hidden_dims)<1:
            raise ValueError("model dimensions must be positive")
        self.training=False; rng=np.random.default_rng(seed); self.layers=[]; dims=[self.latent_dim+self.condition_dim,*self.hidden_dims]
        self.parameters=ParameterCollection(dtype=dtype)
        state=parameters or {}
        for i,(din,dout) in enumerate(zip(dims[:-1],dims[1:])):
            layer=Linear(din,dout,weight=state.get(f"trunk.{4*i}.weight"),bias=state.get(f"trunk.{4*i}.bias"),rng=rng,dtype=dtype)
            norm=LayerNorm(dout,weight=state.get(f"trunk.{4*i+1}.weight"),bias=state.get(f"trunk.{4*i+1}.bias"),dtype=dtype)
            self.layers.append((layer,norm,Dropout(dropout)))
            self.parameters[f"trunk.{4*i}.weight"]=layer.weight;self.parameters[f"trunk.{4*i}.bias"]=layer.bias
            self.parameters[f"trunk.{4*i+1}.weight"]=norm.weight;self.parameters[f"trunk.{4*i+1}.bias"]=norm.bias
        out=self.hidden_dims[-1]
        self.heads={}
        for name,size in (("family_head",2),("pir_head",2),("probe_head",1)):
            layer=Linear(out,size,weight=state.get(f"{name}.weight"),bias=state.get(f"{name}.bias"),rng=rng,dtype=dtype)
            self.heads[name]=layer;self.parameters[f"{name}.weight"]=layer.weight;self.parameters[f"{name}.bias"]=layer.bias
        if parameters is not None:
            expected={k for k in self.parameters}
            if set(state)!=expected: raise ValueError(f"generator parameter keys mismatch: missing={sorted(expected-set(state))}, unexpected={sorted(set(state)-expected)}")
        self.parameter_count=self.parameters.count

    def train(self, mode=True): self.training=bool(mode); return self
    def eval(self): return self.train(False)

    def forward(self,z,c,*,tau=1.0,hard=False,use_gumbel=True,rng=None,uniform=None,dropout_masks=None,return_intermediates=False):
        z=np.asarray(z,dtype=self.dtype); c=np.asarray(c,dtype=self.dtype)
        if z.ndim==1:z=z[None,:]
        if c.ndim==1:c=c[None,:]
        if z.ndim!=2 or z.shape[1]!=self.latent_dim or c.ndim!=2 or c.shape[1]!=self.condition_dim or z.shape[0]!=c.shape[0]:
            raise ValueError("latent and condition inputs have incompatible shapes")
        h=np.concatenate((z,c),axis=1); intermediate={"input":h.copy(),"dropout_masks":{}}; dropout_masks=dropout_masks or {}
        for i,(linear,norm,dropout) in enumerate(self.layers):
            h=linear(h);intermediate[f"trunk.{4*i}"]=h.copy()
            h=norm(h);intermediate[f"trunk.{4*i+1}"]=h.copy()
            h=leaky_relu(h,.2);intermediate[f"trunk.{4*i+2}"]=h.copy()
            mask=dropout_masks.get(i)
            if self.training and dropout.probability and mask is None:
                rng=rng or np.random.default_rng();mask=rng.random(h.shape)>=dropout.probability
            if mask is not None:intermediate["dropout_masks"][i]=np.asarray(mask,dtype=bool).copy()
            h=dropout(h,training=self.training,rng=rng,mask=mask);intermediate[f"trunk.{4*i+3}"]=h.copy()
        fam=self.heads["family_head"](h); pir=self.heads["pir_head"](h); probe=self.heads["probe_head"](h)
        if use_gumbel and self.training:
            fw,gumbel_cache=gumbel_softmax(fam,tau,rng=rng,uniform=uniform,hard=hard,return_intermediates=True)
        else:
            fw=softmax(fam);gumbel_cache={"soft":fw,"gumbel_noise":None,"uniform":None,"temperature":1.0,"axis":-1,"hard":False}
        pp=sigmoid(pir); alpha,beta=pp[:,0:1],pp[:,1:2]; theta=sigmoid(probe); masked=canonical_mask_policy(fw,alpha,beta,theta)
        out={"masked_policy":masked,"family_weights":fw,"alpha":alpha,"beta":beta,"theta_norm":theta,"theta_E_rad":(math.pi/4)*theta,"family_logits":fam}
        intermediate.update({"family_logits":fam.copy(),"pir_logits":pir.copy(),"probe_logits":probe.copy(),"family_soft":gumbel_cache["soft"].copy(),"gumbel_cache":gumbel_cache,**{k:v.copy() for k,v in out.items()}})
        return (out,intermediate) if return_intermediates else out

    __call__=forward
