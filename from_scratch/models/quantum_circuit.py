"""Two-qubit analytic circuits using the verified Phase 1 statevector engine."""
from __future__ import annotations
import numpy as np
from from_scratch.quantum import RY, RX, RZ, CNOT, apply_single_qubit_gate, apply_two_qubit_gate, zero_state, probabilities


class V4ParameterizedCircuit:
    """Source V4 gate order; optionally omit only the inter-layer CNOT (ablation)."""
    def __init__(self,n_qubits=2,n_layers=2,*,entanglement=True):
        if n_qubits!=2:raise ValueError("the source V4 readout and circuit support exactly two qubits")
        if isinstance(n_layers,bool) or not isinstance(n_layers,int) or n_layers<1:raise ValueError("n_layers must be a positive integer")
        self.n_qubits,self.n_layers=int(n_qubits),int(n_layers);self.entanglement=bool(entanglement)

    def run(self,z_angles,condition_angles,weights,*,return_trace=False):
        z=np.asarray(z_angles,dtype=np.float64);c=np.asarray(condition_angles,dtype=np.float64);w=np.asarray(weights,dtype=np.float64)
        if z.shape!=(2,) or c.shape!=(2,) or w.shape!=(self.n_layers,2,2):raise ValueError("invalid V4 circuit parameter dimensions")
        if not np.all(np.isfinite(z)) or not np.all(np.isfinite(c)) or not np.all(np.isfinite(w)):raise ValueError("circuit angles must be finite")
        state=zero_state(2);trace=[];operations=[]
        def one(name,angle,source_wire,gate):
            nonlocal state
            # PennyLane source wire 0 is the MSB; Phase 1 wire 0 is the LSB.
            local_wire=1-source_wire
            state=apply_single_qubit_gate(state,gate(float(angle)),local_wire)
            operations.append((name,source_wire,float(angle)))
            if return_trace:trace.append({"operation":name,"wire":source_wire,"angle":float(angle),"state":state.copy()})
        for wire in range(2):
            one("RY",z[wire],wire,RY)
            one("RX",c[wire],wire,RX)
        for layer in range(self.n_layers):
            for wire in range(2):
                one("RY",w[layer,wire,0],wire,RY)
                one("RZ",w[layer,wire,1],wire,RZ)
            if self.entanglement:
                # Control source wire 0 -> target source wire 1; translate to LSB engine wires.
                state=apply_two_qubit_gate(state,CNOT,(1,0))
                operations.append(("CNOT",(0,1),None))
                if return_trace:trace.append({"operation":"CNOT","wires":(0,1),"state":state.copy()})
        # Reversing the source wire-to-local mapping above already makes index
        # order |q0 q1>, matching PennyLane qml.probs(wires=[0,1]).
        state_pl=state
        p=probabilities(state)
        if not np.all(np.isfinite(p)) or np.any(p<0) or not np.isclose(p.sum(),1,rtol=0,atol=1e-10):raise ArithmeticError("invalid analytic circuit probabilities")
        result={"initial_state":zero_state(2),"state":state_pl,"probabilities":p,"operations":operations}
        if return_trace:result["trace"]=trace
        return result

    def run_batch(self,z_angles,condition_angles,weights,*,return_trace=False):
        z=np.asarray(z_angles);c=np.asarray(condition_angles)
        if z.ndim!=2 or z.shape[1]!=2 or c.shape!=z.shape:raise ValueError("batched rotation arrays must both have shape (batch,2)")
        results=[self.run(z[i],c[i],weights,return_trace=return_trace) for i in range(len(z))]
        result={"initial_states":np.stack([x["initial_state"] for x in results]),"states":np.stack([x["state"] for x in results]),"probabilities":np.stack([x["probabilities"] for x in results]),"operations":results[0]["operations"] if results else []}
        if return_trace:result["traces"]=[x["trace"] for x in results]
        return result
