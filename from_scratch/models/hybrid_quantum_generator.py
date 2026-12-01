"""Checkpoint-compatible NumPy forward model for the hybrid QGAN V4/V5 generator."""
import numpy as np
from .quantum_input_encoder import V4QuantumEncoder
from .parameterized_quantum_circuit import V4ParameterizedCircuit
from .quantum_probability_readout import V4QuantumReadout
from .parameters import ParameterCollection


class ConditionalQuantumGenerator:
    """Two-qubit, two-layer analytic conditional generator; no gradients/training."""
    def __init__(self,latent_dim=16,n_qubits=2,n_layers=2,*,parameters=None,seed=None,dtype=np.float32,entanglement=True):
        if n_qubits!=2:raise ValueError("V4 model supports exactly two qubits")
        if isinstance(n_layers,bool) or not isinstance(n_layers,int) or n_layers<1:raise ValueError("n_layers must be positive")
        self.latent_dim,self.condition_dim,self.n_qubits,self.n_layers=int(latent_dim),2,2,int(n_layers)
        self.dtype=np.dtype(dtype);self.entanglement=bool(entanglement);state=parameters or {};rng=np.random.default_rng(seed)
        self.encoder=V4QuantumEncoder(latent_dim,n_qubits,parameters=state or None,rng=rng,dtype=dtype)
        weights=np.asarray(state["weights"],dtype=dtype).copy() if "weights" in state else (0.1*rng.standard_normal((n_layers,n_qubits,2))).astype(dtype)
        if weights.shape!=(n_layers,n_qubits,2) or not np.all(np.isfinite(weights)):raise ValueError("quantum weights must be finite with shape (n_layers,2,2)")
        self.weights=weights
        self.circuit=V4ParameterizedCircuit(n_qubits,n_layers,entanglement=entanglement)
        self.readout=V4QuantumReadout(parameters=state or None,rng=rng,dtype=dtype)
        self.parameters=ParameterCollection(dtype=dtype)
        for key,value in self.encoder.parameters.items():self.parameters[key]=value
        self.parameters["weights"]=self.weights
        for key,layer in (("readout.0",self.readout.linear1),("readout.2",self.readout.linear2)):
            self.parameters[key+".weight"]=layer.weight;self.parameters[key+".bias"]=layer.bias
        expected=set(self.parameters)
        if parameters is not None and set(parameters)!=expected:
            raise ValueError(f"QGAN checkpoint keys mismatch; missing={sorted(expected-set(parameters))}, unexpected={sorted(set(parameters)-expected)}")
        self.parameter_count=sum(v.size for k,v in self.parameters.items() if k not in ("condition_center","condition_scale"))
        self.quantum_parameter_count=self.weights.size
        self.classical_parameter_count=self.parameter_count-self.quantum_parameter_count
        self.training=False

    def train(self,mode=True):self.training=bool(mode);return self
    def eval(self):return self.train(False)

    def quantum_features(self,z,c,*,return_trace=False):
        encoded=self.encoder(z,c)
        q=self.circuit.run_batch(encoded["z_angles"],encoded["condition_angles"],self.weights,return_trace=return_trace)
        probabilities=q["probabilities"].astype(self.dtype,copy=False)
        result={**encoded,"initial_quantum_states":q["initial_states"],"quantum_states":q["states"],"quantum_probabilities":probabilities,
                "gate_operations":q["operations"]}
        if return_trace:result["gate_traces"]=q["traces"]
        return result

    def forward(self,z,c,*,return_intermediates=False,return_trace=False):
        encoded=self.quantum_features(z,c,return_trace=return_trace)
        outputs,readout_intermediate=self.readout(encoded["quantum_probabilities"],encoded["condition_scaled"])
        result={**outputs,"initial_quantum_states":encoded["initial_quantum_states"],"quantum_states":encoded["quantum_states"],"quantum_probabilities":encoded["quantum_probabilities"]}
        intermediates={**encoded,**readout_intermediate}
        if return_trace:intermediates["gate_traces"]=encoded["gate_traces"]
        return (result,intermediates) if return_intermediates else result

    __call__=forward


ConditionalQuantumGeneratorV4=ConditionalQuantumGenerator
