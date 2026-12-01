"""Classical readout and canonical policy mapping for the V4 quantum generator."""
import numpy as np
from .layers import Linear
from .activations import tanh,softmax,sigmoid
from .classical_conditional_generator import canonical_mask_policy


class V4QuantumReadout:
    def __init__(self,*,parameters=None,seed=None,rng=None,dtype=np.float32):
        state=parameters or {};rng=rng or np.random.default_rng(seed)
        self.linear1=Linear(6,32,weight=state.get("readout.0.weight"),bias=state.get("readout.0.bias"),rng=rng,dtype=dtype)
        self.linear2=Linear(32,5,weight=state.get("readout.2.weight"),bias=state.get("readout.2.bias"),rng=rng,dtype=dtype)

    def forward(self,probabilities,condition_scaled):
        p=np.asarray(probabilities);c=np.asarray(condition_scaled)
        if p.ndim!=2 or p.shape[1]!=4 or c.shape!=(p.shape[0],2):raise ValueError("V4 readout inputs must have shapes (batch,4) and (batch,2)")
        features=np.concatenate((p,c),axis=1);hidden=tanh(self.linear1(features));logits=self.linear2(hidden)
        family=softmax(logits[:,:2],axis=1);alpha=sigmoid(logits[:,2:3]);beta=sigmoid(logits[:,3:4]);theta=sigmoid(logits[:,4:5])
        output={"family_weights":family,"alpha":alpha,"beta":beta,"theta_norm":theta,"theta_E_rad":(np.pi/4)*theta,
                "masked_policy":canonical_mask_policy(family,alpha,beta,theta)}
        return output,{"readout_features":features,"readout_hidden":hidden,"readout_logits":logits}

    __call__=forward
