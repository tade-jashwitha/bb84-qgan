import numpy as np
import streamlit as st
from frontend.adapters.core import benign_bb84
from frontend.components.common import header, disclaimer
from from_scratch.quantum.noise_models import (get_identity_kraus,get_depolarizing_kraus,get_amplitude_damping_kraus,get_phase_damping_kraus,get_thermal_relaxation_kraus,build_combined_noise_model,validate_thermal_parameters)
from from_scratch.quantum.channels import apply_kraus_channel,kraus_completeness_matrix,validate_channel_output
from from_scratch.quantum.density import pure_state_density
from from_scratch.quantum.gates import H

header("QUANTUM LABORATORY", "Noise & BB84 communication", "A benign, seeded Alice-to-Bob protocol demonstration and one-qubit Kraus-channel explorer. No adversarial controls are exposed.")
st.markdown("**Preparation and sifting:** Z basis encodes bits as |0⟩ and |1⟩; X basis encodes |+⟩ and |−⟩. Alice and Bob compare basis labels over the authenticated classical discussion stage and retain matching-basis detections. The UI shows those sifted observations and descriptive error rates only.")
st.subheader("Benign BB84 simulation")
signals=st.slider("Transmitted signals",32,2000,512,32)
seed=st.number_input("Reproducible seed",min_value=0,max_value=2**31-1,value=2026)
noise=st.selectbox("Channel model",["Identity","Depolarizing","Amplitude damping","Phase damping"])
strength=st.slider("Channel strength",0.0,1.0,0.08,0.01,disabled=noise=="Identity")
if st.button("Run seeded educational simulation",type="primary"):
    try: st.session_state["bb84_result"]=benign_bb84(int(signals),int(seed),noise,float(strength))
    except Exception as e: st.error(f"Simulation input or channel error: {e}")
res=st.session_state.get("bb84_result")
if res:
    a,b,c,d=st.columns(4);a.metric("Transmitted",res["num_signals"]);b.metric("Sifted bits",res["sifted_key_length"]);c.metric("Sifting efficiency",f"{res['sifting_efficiency']:.1%}");d.metric("Observed QBER",f"{res['qber']:.3%}")
    st.write(f"Observed errors: **{res['error_count']} / {res['sifted_key_length']}** · Z basis: {res['error_count_z']}/{res['sifted_count_z']} · X basis: {res['error_count_x']}/{res['sifted_count_x']} · channel: `{res['noise_type']}`")
    st.caption("The arrays above come from a seeded call to `BB84Engine.simulate` with no attack model. Matching-basis sifted bits are educational raw key material only; this is not a formally secure final secret key.")
    with st.expander("Inspect first 24 preparation and measurement records"):
        shown=[]
        for i in range(min(24,len(res["alice_bits"]))):
            shown.append({"i":i,"Alice bit":res["alice_bits"][i],"Alice basis":res["alice_bases"][i],"Bob basis":res["bob_bases"][i],"Bob result":res["bob_bits"][i],"sifted":i in set(res["sifted_indices"])})
        st.dataframe(shown,hide_index=True,width="stretch")
st.divider()
st.subheader("Kraus channel explorer")
model=st.selectbox("Noise map",["Identity","Depolarizing","Amplitude damping","Phase damping","Thermal relaxation","Combined depolarizing + amplitude + phase"])
p=st.slider("p / γ / λ",0.,1.,.15,.01,key="kraus_p")
if model=="Identity": operators=get_identity_kraus()
elif model=="Depolarizing": operators=get_depolarizing_kraus(p)
elif model=="Amplitude damping": operators=get_amplitude_damping_kraus(p)
elif model=="Phase damping": operators=get_phase_damping_kraus(p)
elif model=="Thermal relaxation":
    t1=st.number_input("T₁ (seconds)",min_value=1e-6,value=1e-3,format="%.6g");t2=st.number_input("T₂ (seconds)",min_value=1e-6,value=8e-4,format="%.6g");duration=st.number_input("Interaction time (seconds)",min_value=0.,value=2e-4,format="%.6g");pe=st.slider("Equilibrium excited-state population",0.,1.,0.,.01)
    try: validate_thermal_parameters(t1,t2,duration,pe);operators=get_thermal_relaxation_kraus(t1,t2,duration,pe)
    except ValueError as e: st.error(str(e));operators=get_identity_kraus()
else:
    combined=build_combined_noise_model(p,p/2,p/3);operators=list(combined.kraus_operators)
psi=H@np.array([1,0],complex);rho=pure_state_density(psi);out=apply_kraus_channel(rho,operators)
left,right=st.columns(2)
left.markdown("**Input |+⟩ density matrix**");left.code(np.array2string(rho,precision=4),language="text")
right.markdown("**Output density matrix**");right.code(np.array2string(out,precision=4),language="text")
checks=validate_channel_output(out); complete=kraus_completeness_matrix(operators)
st.write("Kraus operators")
st.code("\n\n".join(np.array2string(k,precision=4) for k in operators),language="text")
cols=st.columns(5)
cols[0].metric("Tr(ρ′)",f"{np.trace(out).real:.8f}");cols[1].metric("Kraus complete",str(np.allclose(complete,np.eye(2),atol=1e-10)));cols[2].metric("Hermitian",str(checks["hermitian"]));cols[3].metric("PSD",str(checks["positive_semidefinite"]));cols[4].metric("Probabilities",str(checks["probabilities_valid"]))
st.caption("Conventions: depolarizing map is E(ρ)=(1−p)ρ+pI/2 and BB84 QBER=p/2; amplitude damping models zero-temperature relaxation; phase damping multiplies ρ₀₁ by √(1−λ); thermal relaxation follows the repository’s Aer-equivalent T₁/T₂ parameter convention; combined composition is chronological as specified in `quantum.channels`.")
st.write("Input populations",np.diag(rho).real,"→ output populations",np.diag(out).real)
st.write(f"Input coherence |ρ₀₁|={abs(rho[0,1]):.6f} → output |ρ′₀₁|={abs(out[0,1]):.6f}")
st.write("Kraus completeness matrix Σ K†K")
st.code(np.array2string(complete,precision=5),language="text")
disclaimer("The channel is a mathematical education model with the source-code assumptions documented above. A simulated QBER does not imply the cause of errors or certify a communication protocol.")
