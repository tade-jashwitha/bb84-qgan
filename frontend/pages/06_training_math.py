import math
import numpy as np
import streamlit as st
from frontend.adapters.core import training_example,fixed_models
from frontend.components.common import header,disclaimer
from from_scratch.training.losses import binary_cross_entropy_with_logits,mean_squared_error
from from_scratch.training.parameter_shift_gradients import parameter_shift_vjp

header("MODEL LABORATORY", "Manual training mathematics", "A button-triggered, two-sample synthetic update through existing Phase 7 NumPy training code. Every model and optimizer state is disposable.")
st.latex(r"\text{BCE}(z,y)=\max(z,0)-zy+\log(1+e^{-|z|}),\quad \text{MSE}=\frac{1}{m}\sum_i(\hat y_i-y_i)^2")
st.latex(r"\nabla_\phi f=\frac{f(\phi+\pi/2)-f(\phi-\pi/2)}{2},\quad \theta_{t+1}=\theta_t-\alpha\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}")
st.markdown("**Training flow:** forward values → BCE-with-logits / MSE objectives → manual vector-Jacobian products → quantum parameter-shift for circuit rotations → global gradient clipping → bias-corrected Adam moments.")
if st.button("Run one disposable synthetic update",type="primary"):
    try: st.session_state["train_demo"]=training_example()
    except Exception as exc: st.error(f"Training demonstration failed: {exc}")
if "train_demo" in st.session_state:
    ex=st.session_state["train_demo"];r=ex["result"]
    a,b,c=st.columns(3);a.metric("Discriminator BCE loss",f"{r['loss_d']:.6f}");b.metric("Generator loss",f"{r['loss_g']:.6f}");c.metric("Pre-clipping generator gradient norm",f"{r['grad_norm_g']:.6f}")
    st.write(f"Disposable generator parameter `{ex['parameter_name']}` changed from {ex['parameter_before']:.8f} to {ex['parameter_after']:.8f}.")
    first=next(iter(r["g_gradients"]));clipped_norm=math.sqrt(sum(float(np.sum(g*g)) for g in r["g_gradients"].values()))
    st.write(f"First clipped generator gradient component: `{first}` = {float(r['g_gradients'][first].reshape(-1)[0]):.8g}; global norm after clipping: {clipped_norm:.8f} (configured maximum 1.0).")
    st.write("Adam first moment (first component)",float(ex["adam"]["m"][ex["parameter_name"]].reshape(-1)[0]));st.write("Adam second moment (first component)",float(ex["adam"]["v"][ex["parameter_name"]].reshape(-1)[0]))
st.subheader("Loss function calculations")
logit=st.slider("Example raw logit",-8.,8.,.4,.1);target=st.select_slider("Binary target",[0.,1.],value=1.)
st.metric("BCE with logits",f"{float(binary_cross_entropy_with_logits(np.array([logit]),np.array([target]))):.6f}")
prediction=st.slider("MSE prediction",0.,1.,.72,.01);truth=st.slider("MSE target",0.,1.,.65,.01)
st.metric("Mean squared error",f"{float(mean_squared_error(np.array([prediction]),np.array([truth]))):.6f}")
st.subheader("Quantum parameter-shift check")
try:
    d=fixed_models(); model=d["qgan"]["model"]; trace=d["qgan"]["trace"]
    upstream=np.array([[.2,-.1,.3,-.2]])
    shift=parameter_shift_vjp(model.circuit,trace["z_angles"],trace["condition_angles"],model.weights,upstream)
    analytic=float(shift["weights"][0,0,0]); wp=model.weights.copy();wm=model.weights.copy();wp[0,0,0]+=np.pi/2;wm[0,0,0]-=np.pi/2
    plus=float(np.sum(model.circuit.run_batch(trace["z_angles"],trace["condition_angles"],wp)["probabilities"]*upstream))
    minus=float(np.sum(model.circuit.run_batch(trace["z_angles"],trace["condition_angles"],wm)["probabilities"]*upstream))
    st.write(f"For one fixed cotangent and rotation: `L+={plus:.9f}`, `L−={minus:.9f}`, parameter-shift derivative `{analytic:.9f}`; identity gives {(plus-minus)/2:.9f}.")
except Exception as exc: st.warning(f"Parameter-shift example unavailable: {exc}")
st.caption("Recorded Phase 7B/9 parity evidence compares gradients with Torch/PennyLane references for controlled fixtures; see Validation & reproducibility. This UI run does not repeat those parity tests.")
disclaimer("No original research training run is started. No checkpoint is loaded or written. The update, parameters and Adam moments are created only from fixed synthetic values for this disposable example.")
