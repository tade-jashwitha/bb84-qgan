import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from frontend.components.common import header, disclaimer
from from_scratch.quantum.gates import I,X,Y,Z,H,RX,RY,RZ,CNOT
from from_scratch.quantum.statevector import zero_state, apply_single_qubit_gate, apply_two_qubit_gate, probabilities, computational_basis_state
from from_scratch.quantum.density import pure_state_density,mixed_state_density,partial_trace,measurement_probabilities

header("QUANTUM LABORATORY", "Gates, states & entanglement", "Explore the project’s actual matrix gates, Born probabilities, density matrices and partial trace. Supported state dimensions are one or two qubits.")
gate_names={"I":"Identity","X":"Pauli-X","Y":"Pauli-Y","Z":"Pauli-Z","H":"Hadamard","RX":"Rotation X","RY":"Rotation Y","RZ":"Rotation Z","CNOT":"Controlled-NOT"}
name=st.selectbox("Gate",list(gate_names),format_func=lambda x:f"{x} · {gate_names[x]}")
theta=st.slider("Rotation angle θ (radians)",-2*np.pi,2*np.pi,0.7,0.01,disabled=name not in ("RX","RY","RZ"))
phase_mode=st.checkbox("Use a phase-encoded superposition state")
if phase_mode:
    phase=st.slider("Relative phase phi (radians)",-np.pi,np.pi,0.7,0.01)
    selected_state=apply_single_qubit_gate(apply_single_qubit_gate(zero_state(1),H,0),RZ(phase),0)
    state_label="phase superposition"
else:
    state_label=st.selectbox("Input state",["|0⟩","|1⟩","|+⟩","|−⟩","Bell |Φ+⟩"])
    selected_state=None
gates={"I":I,"X":X,"Y":Y,"Z":Z,"H":H,"RX":RX(theta),"RY":RY(theta),"RZ":RZ(theta),"CNOT":CNOT}
if state_label=="|0⟩": psi=zero_state(1)
elif state_label=="|1⟩": psi=computational_basis_state(1,1)
elif state_label=="|+⟩": psi=H@zero_state(1)
elif state_label=="|−⟩": psi=H@computational_basis_state(1,1)
elif state_label=="Bell |Φ+⟩":
    psi=apply_two_qubit_gate(apply_single_qubit_gate(zero_state(2),H,0),CNOT,(0,1))
elif selected_state is not None: psi=selected_state
else: psi=zero_state(1)
if name=="CNOT":
    if psi.size==2: psi=np.kron(zero_state(1),psi)
    out=apply_two_qubit_gate(psi,CNOT,(0,1))
    matrix=CNOT
else:
    out=apply_single_qubit_gate(psi,gates[name],0) if psi.size==2 else apply_single_qubit_gate(psi,gates[name],0)
    matrix=gates[name]
col1,col2=st.columns([1,1])
with col1:
    st.subheader("Gate matrix")
    st.code(np.array2string(matrix,precision=4,suppress_small=True),language="text")
    st.caption("CNOT uses the engine’s documented ordered-wire convention. Rotations use θ/2 in their matrix definition.")
with col2:
    st.subheader("State evolution")
    st.write("Input amplitudes")
    st.code(np.array2string(psi,precision=5,suppress_small=True),language="text")
    st.write("Output amplitudes")
    st.code(np.array2string(out,precision=5,suppress_small=True),language="text")
    p=probabilities(out); st.bar_chart({"Born probability":p})
    st.caption(f"Probability sum = {p.sum():.12f}")
st.markdown("**Rule:** |ψ′⟩ = U|ψ⟩; outcome j occurs with probability |ψ′ⱼ|². A relative phase changes interference, even when a computational-basis measurement does not reveal it directly.")
st.subheader("Density matrices and reduced states")
bell=apply_two_qubit_gate(apply_single_qubit_gate(zero_state(2),H,0),CNOT,(0,1))
bell_rho=pure_state_density(bell); reduced=partial_trace(bell_rho,2,[1])
mix=mixed_state_density([np.array([1,0],complex),np.array([0,1],complex)],np.array([.5,.5]))
a,b=st.columns(2)
a.markdown("**Bell state |Φ⁺⟩ = (|00⟩+|11⟩)/√2**")
a.code("ρ = " + np.array2string(bell_rho,precision=3),language="text")
a.write("Reduced state after tracing out qubit 1:")
a.code(np.array2string(reduced,precision=3),language="text")
b.markdown("**Equal mixture of |0⟩ and |1⟩**")
b.code(np.array2string(mix,precision=3),language="text")
b.write(f"Computational probabilities: {measurement_probabilities(mix)}")
disclaimer("The Bloch-vector coordinates below summarize single-qubit pure-state orientation; density-matrix reduction is computed by the verified partial-trace function. The package validates positivity through dimension 4; larger density matrices are outside the supported validation scope.")
st.subheader("Bloch-sphere coordinates (single-qubit states)")
rho_out=pure_state_density(out)
reduced_out=partial_trace(rho_out,2,[1]) if out.size==4 else rho_out
bloch={"x":float(2*np.real(reduced_out[0,1])),"y":float(-2*np.imag(reduced_out[0,1])),"z":float((reduced_out[0,0]-reduced_out[1,1]).real)}
st.caption("Bloch vector of the output qubit 0 state; for a two-qubit state, the other qubit is traced out.")
fig=plt.figure(figsize=(5.4,4.3));ax=fig.add_subplot(111,projection="3d")
u=np.linspace(0,2*np.pi,42);v=np.linspace(0,np.pi,22)
ax.plot_wireframe(np.outer(np.cos(u),np.sin(v)),np.outer(np.sin(u),np.sin(v)),np.outer(np.ones_like(u),np.cos(v)),color="#5b718e",alpha=.18,linewidth=.45)
ax.quiver(0,0,0,bloch["x"],bloch["y"],bloch["z"],color="#19c9b5",linewidth=3,arrow_length_ratio=.12)
ax.set(xlim=(-1,1),ylim=(-1,1),zlim=(-1,1),xlabel="X",ylabel="Y",zlabel="Z");ax.set_box_aspect((1,1,1));ax.set_facecolor("#0b1220");fig.patch.set_facecolor("#0b1220")
st.pyplot(fig);plt.close(fig);st.json(bloch)
