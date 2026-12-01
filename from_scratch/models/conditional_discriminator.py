"""Original conditional spectral-normalized discriminator with logit output."""
import numpy as np
from .layers import SpectralNormLinear, Linear, Dropout
from .activations import leaky_relu
from .parameters import ParameterCollection


class ConditionalDiscriminator:
    def __init__(self, policy_dim=5, condition_dim=2, hidden_dims=(128,64), dropout=0.1,
                 use_spectral_norm=True, *, parameters=None, seed=None, dtype=np.float32):
        self.policy_dim,self.condition_dim=int(policy_dim),int(condition_dim);self.hidden_dims=tuple(int(h) for h in hidden_dims)
        self.dropout_p=float(dropout);self.use_spectral_norm=bool(use_spectral_norm);self.dtype=np.dtype(dtype);self.training=False
        if min(self.policy_dim,self.condition_dim)<1 or not self.hidden_dims or min(self.hidden_dims)<1:raise ValueError("model dimensions must be positive")
        self.parameters=ParameterCollection(dtype=dtype);self.layers=[];rng=np.random.default_rng(seed);state=parameters or {}
        dims=[self.policy_dim+self.condition_dim,*self.hidden_dims,1]
        for i,(din,dout) in enumerate(zip(dims[:-1],dims[1:])):
            idx=3*i
            wkey=f"net.{idx}.parametrizations.weight.original" if self.use_spectral_norm else f"net.{idx}.weight"
            kw={"weight":state.get(wkey),"bias":state.get(f"net.{idx}.bias"),"rng":rng,"dtype":dtype}
            if self.use_spectral_norm:
                kw.update(u=state.get(f"net.{idx}.parametrizations.weight.0._u"),v=state.get(f"net.{idx}.parametrizations.weight.0._v"))
                layer=SpectralNormLinear(din,dout,**kw)
                for suffix,val in (("parametrizations.weight.original",layer.weight),("parametrizations.weight.0._u",layer.u),("parametrizations.weight.0._v",layer.v)):
                    self.parameters[f"net.{idx}.{suffix}"]=val
            else:layer=Linear(din,dout,**kw);self.parameters[f"net.{idx}.weight"]=layer.weight
            self.parameters[f"net.{idx}.bias"]=layer.bias
            self.layers.append((layer,Dropout(dropout) if i<len(dims)-2 else None))
        if parameters is not None:
            expected=set(self.parameters);actual=set(state)
            if expected!=actual:raise ValueError(f"discriminator parameter keys mismatch: missing={sorted(expected-actual)}, unexpected={sorted(actual-expected)}")
        self.state_value_count=self.parameters.count
        self.parameter_count=sum(value.size for key,value in self.parameters.items() if not key.endswith("._u") and not key.endswith("._v"))

    def train(self,mode=True):self.training=bool(mode);return self
    def eval(self):return self.train(False)

    def forward(self,policy,condition,*,rng=None,dropout_masks=None,return_intermediates=False):
        a=np.asarray(policy,dtype=self.dtype);c=np.asarray(condition,dtype=self.dtype)
        if a.ndim==1:a=a[None,:]
        if c.ndim==1:c=c[None,:]
        if a.ndim!=2 or a.shape[1]!=self.policy_dim or c.ndim!=2 or c.shape[1]!=self.condition_dim or a.shape[0]!=c.shape[0]:
            raise ValueError("policy and condition inputs have incompatible shapes")
        h=np.concatenate((a,c),axis=1);intermediate={"input":h.copy(),"dropout_masks":{},"spectral":{}};dropout_masks=dropout_masks or {}
        for i,(layer,dropout) in enumerate(self.layers):
            layer_input=h
            if isinstance(layer,SpectralNormLinear):
                effective=layer.effective_weight(training=self.training);h=h@effective.T+layer.bias
                u,v=layer.u.copy(),layer.v.copy();sigma=float(u@layer.weight@v)
                intermediate["spectral"][i]={"u":u,"v":v,"sigma":sigma,"weight":layer.weight.copy(),"effective_weight":effective.copy()}
            else:h=layer(h)
            intermediate[f"input.{3*i}"]=layer_input.copy()
            idx=3*i;intermediate[f"net.{idx}"]=h.copy()
            if i<len(self.layers)-1:
                h=leaky_relu(h,.2);intermediate[f"net.{idx+1}"]=h.copy()
                mask=dropout_masks.get(i)
                if self.training and dropout.probability and mask is None:
                    rng=rng or np.random.default_rng();mask=rng.random(h.shape)>=dropout.probability
                if mask is not None:intermediate["dropout_masks"][i]=np.asarray(mask,dtype=bool).copy()
                h=dropout(h,training=self.training,rng=rng,mask=mask);intermediate[f"net.{idx+2}"]=h.copy()
        intermediate["logits"]=h.copy()
        return (h,intermediate) if return_intermediates else h

    __call__=forward
