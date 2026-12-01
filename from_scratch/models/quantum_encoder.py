"""Manual classical encoders for the checkpoint-matched QGAN V4 model."""
import numpy as np
from .layers import Linear
from .activations import tanh
from .parameters import ParameterCollection


class V4QuantumEncoder:
    def __init__(self,latent_dim=16,n_qubits=2,*,parameters=None,seed=None,rng=None,dtype=np.float32):
        if n_qubits!=2:raise ValueError("V4 currently supports exactly two qubits")
        if latent_dim<1:raise ValueError("latent_dim must be positive")
        self.latent_dim,self.n_qubits=int(latent_dim),int(n_qubits);self.dtype=np.dtype(dtype)
        state=parameters or {};rng=rng or np.random.default_rng(seed)
        self.condition_center=np.asarray(state.get("condition_center",[.08,.02]),dtype=dtype).copy()
        self.condition_scale=np.asarray(state.get("condition_scale",[.03,.02]),dtype=dtype).copy()
        if self.condition_center.shape!=(2,) or self.condition_scale.shape!=(2,) or np.any(self.condition_scale<=0):raise ValueError("invalid condition normalization buffers")
        self.latent_encoder=Linear(latent_dim,2,weight=state.get("latent_encoder.weight"),bias=state.get("latent_encoder.bias"),rng=rng,dtype=dtype)
        self.condition_encoder=Linear(2,2,weight=state.get("condition_encoder.weight"),bias=state.get("condition_encoder.bias"),rng=rng,dtype=dtype)
        self.parameters=ParameterCollection(dtype=dtype)
        for key,value in (("condition_center",self.condition_center),("condition_scale",self.condition_scale),
            ("latent_encoder.weight",self.latent_encoder.weight),("latent_encoder.bias",self.latent_encoder.bias),
            ("condition_encoder.weight",self.condition_encoder.weight),("condition_encoder.bias",self.condition_encoder.bias)):
            self.parameters[key]=value
        if parameters is not None:
            expected=set(self.parameters);actual=set(parameters)
            if not expected.issubset(actual):raise ValueError(f"encoder parameters missing keys: {sorted(expected-actual)}")

    def forward(self,z,c):
        z=np.asarray(z,dtype=self.dtype);c=np.asarray(c,dtype=self.dtype)
        if z.ndim==1:z=z[None,:]
        if c.ndim==1:c=c[None,:]
        if z.ndim!=2 or z.shape[1]!=self.latent_dim or c.ndim!=2 or c.shape!=(z.shape[0],2):raise ValueError("latent and condition inputs have invalid shapes")
        if z.shape[0]<1:raise ValueError("at least one input sample is required")
        if not np.all(np.isfinite(z)) or not np.all(np.isfinite(c)):raise ValueError("encoder inputs must be finite")
        c_scaled=np.clip((c-self.condition_center)/self.condition_scale,-4.0,4.0)
        z_linear=self.latent_encoder(z);c_linear=self.condition_encoder(c_scaled)
        z_angles=np.pi*tanh(z_linear);condition_angles=np.pi*tanh(c_linear)
        return {"condition_scaled":c_scaled,"latent_linear":z_linear,"condition_linear":c_linear,
                "z_angles":z_angles,"condition_angles":condition_angles}

    __call__=forward
