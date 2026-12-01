import numpy as np
import streamlit as st
from frontend.adapters.core import fixed_models
from frontend.components.common import header,disclaimer
from frontend.components.diagrams import pipeline
from from_scratch.models.activations import sigmoid

header("MODEL LABORATORY", "Classical GAN, hybrid QGAN & discriminator", "Read-only architecture inspection plus deterministic fixed synthetic forwards through the project’s actual NumPy implementations.")
data=fixed_models(); c=data["cgan"];q=data["qgan"];d=data["discriminator"]
tab1,tab2,tab3=st.tabs(["Classical generator","Hybrid quantum generator","Discriminator"])
with tab1:
    model=c["model"]; out=c["output"]; trace=c["trace"]
    st.subheader("Conditional generator")
    st.code("(z:16 || condition:2) width 18 → Linear 18→128 → LayerNorm → LeakyReLU(0.2) → Dropout(0.1) → Linear 128→128 → LayerNorm → LeakyReLU → Dropout → heads: family 2, PIR 2, probe 1 → mask 5",language="text")
    labels=["Input 18 (z16 + c2)"]
    for linear,norm,_ in model.layers:
        labels.extend([f"Linear {linear.weight.shape[1]}→{linear.weight.shape[0]}",f"LayerNorm {norm.weight.size}","LeakyReLU","Dropout"])
    labels.extend(["Heads 2 / 2 / 1","Mask output 5"])
    pipeline(labels,title="Classical conditional generator · layer sequence from instantiated model")
    st.metric("Trainable parameters",model.parameter_count)
    st.write("Representative fixed input (first 5 values)",data["input_z"][0,:5]);st.write("Layer 1 linear output (first 8)",trace["trunk.0"][0,:8]);st.write("LayerNorm output (first 8)",trace["trunk.1"][0,:8]);st.write("Final five-value masked policy",out["masked_policy"][0])
    st.caption("Forward pass only; fixed seeded synthetic parameter initialization. No training and no attack-policy controls.")
with tab2:
    model=q["model"]; out=q["output"]; trace=q["trace"]
    st.subheader("V4/V5 two-qubit analytic circuit")
    pipeline(["z:16 + condition:2","Classical encoders","Angles × π","2-qubit · 2-layer circuit","4 analytic Born probabilities","6→32→5 readout","5-value output"],title="Hybrid quantum generator · source architecture")
    st.write(f"Latent encoder: 16→2; condition encoder: 2→2; each applies tanh × π to make rotation angles. Readout: six inputs (four probabilities + two scaled conditions) → 32 tanh → five logits → 2 softmax family values + 3 sigmoid values. Parameters: {model.parameter_count} total; {model.quantum_parameter_count} circuit parameters + {model.classical_parameter_count} classical.")
    operations=trace["gate_operations"]
    st.write(f"Actual ordered operation count returned by the circuit: **{len(operations)}**")
    st.dataframe([{"step":i+1,"gate":op[0],"source wire(s)":str(op[1]),"angle (rad)":op[2]} for i,op in enumerate(operations)],hide_index=True,width="stretch")
    st.write("Encoded latent angles",trace["z_angles"][0]);st.write("Encoded condition angles",trace["condition_angles"][0]);st.write("Four analytic Born probabilities",out["quantum_probabilities"][0]);st.bar_chart(out["quantum_probabilities"][0])
    st.write("Final masked policy",out["masked_policy"][0])
    with st.expander("Intermediate statevectors returned from source circuit"):
        states=trace["gate_traces"][0]
        st.dataframe([{"step":i+1,"operation":x["operation"],"wire":str(x.get("wire",x.get("wires"))),"angle":x.get("angle"),"statevector":np.array2string(x["state"],precision=4)} for i,x in enumerate(states)],hide_index=True,width="stretch")
    st.caption("Values come from fresh deterministic synthetic model initialization and the actual `ConditionalQuantumGenerator.forward` trace. This is not a trained checkpoint result.")
with tab3:
    model=d["model"]; logit=float(d["cgan_logit"][0,0]); score=float(sigmoid(np.array([[logit]]))[0,0])
    st.subheader("Conditional spectral-normalized discriminator")
    st.code("(policy:5 || condition:2) width 7 → spectral Linear 7→128 → LeakyReLU(0.2) → Dropout(0.1) → spectral Linear 128→64 → LeakyReLU → Dropout → spectral Linear 64→1 raw logit",language="text")
    widths=[layer.weight.shape[0] for layer,_ in model.layers]
    pipeline(["Input 7 (policy5 + c2)",f"Spectral Linear → {widths[0]}","LeakyReLU + Dropout",f"Spectral Linear → {widths[1]}","LeakyReLU + Dropout","Spectral Linear → logit 1"],title="Conditional discriminator · widths from instantiated model")
    st.metric("Trainable parameters",model.parameter_count);st.metric("Raw synthetic logit",f"{logit:.6f}");st.metric("Sigmoid interpretation",f"{score:.4f}")
    st.write("First hidden pre-activation (first 8)",d["trace"]["net.0"][0,:8]);st.write("Second hidden pre-activation (first 8)",d["trace"]["net.3"][0,:8])
    st.caption("Sigmoid is an illustrative discriminator score only; it is not a probability that a communication is secure.")
disclaimer("These are model architecture demonstrations using disposable synthetic parameters. No research checkpoint is opened, changed, or trained. Model outputs are not security decisions.")
