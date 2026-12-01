import streamlit as st
from frontend.adapters.core import finite_key_demo
from frontend.components.common import header,disclaimer

header("PHASE 14 · CONDITIONAL THEOREM ARITHMETIC", "Finite-key educational theorem demo", "Execute the fixed synthetic example through the Phase 14 CLI and display the theorem-linked components from its JSON report.")
if st.button("Run the fixed Phase 14 synthetic demo",type="primary"):
    try: st.session_state["finite_key_report"]=finite_key_demo()
    except Exception as exc: st.error(f"The educational theorem demo is unavailable: {exc}")
report=st.session_state.get("finite_key_report")
if report:
    theorem=report["theorem"];num=report["numerical_evaluation"];app=report["security_applicability"]
    st.markdown(f"**{theorem['citation']}** · {', '.join(theorem['equations'])}")
    if num["components"]:
        c=num["components"]
        a,b,c1=st.columns(3);a.metric("Finite-sample correction μ",f"{c['mu_raw_sampling_correction']:.8f}");b.metric("h(Qtol + μ)",f"{c['truncated_binary_entropy']:.8f}");c1.metric("Conditional floored bound",f"{c['integer_floor_bound_bits']:,} bits")
        st.write(f"Sample errors {c['sample_error_rate_lambda']:.4%} vs Qₜₒₗ {c['q_tol']:.4%} · `n={c['n_raw_key_bits']:,}`, `k={c['k_parameter_sample_bits']:,}`, `q={c['q']}` · `ε={c['epsilon']}`, `ε̄={c['epsilon_bar']}`, `εsec={c['epsilon_sec']}`, `εcor={c['epsilon_cor']}` · information-reconciliation leakage {c['leak_ec_bits']:,} bits.")
        st.write(f"Privacy-amplification term (algebraically evaluated): **{c['formula_note']}**")
        st.write(f"Raw real expression: {c['raw_real_key_length_bound_bits']:.8f}; floor: {c['integer_floor_bound_bits']}; allocation scope: {num['allocation_scope']}")
    else: st.info(f"Numerical evaluation status: {num['status']}; missing inputs: {num['missing_required_inputs']}")
    st.warning(f"Applicability: **{app['status']}** · Expert review: **{app['expert_review_status']}** · certified = **{app['certified']}**")
    st.write("Assumptions asserted in this fixed synthetic example are demonstration flags only. The current project does not supply a theorem-matched physical protocol transcript or validate its source/device assumptions.")
    st.markdown("**Current evidence gaps:** independently characterized source quality `q`; proof of basis-independent detection and postponable X measurements; TLGR asymmetric basis-selection and stopping behavior; authenticated raw `n,k` observations with all Z sample comparisons; bounded information-reconciliation leakage; actual universal-2 correctness and privacy-amplification operations; separately composed authentication failure budget; independent expert review. Weak coherent pulse source tagging/decoy analysis is also absent.")
    with st.expander("Full report JSON"): st.json(report)
st.latex(r"\ell\le\left\lfloor n(q-h(Q_{tol}+\mu))-2\log_2\frac{1}{2\bar\epsilon}-\mathrm{leak}_{EC}-\log_2\frac{2}{\epsilon_{cor}}\right\rfloor")
st.caption("The full parameter-allocation maximum in TLGR Eq. S3 is not searched. One supplied feasible allocation is evaluated.")
disclaimer("The displayed result is synthetic finite-key arithmetic, not a generated secret key, simulator security result, certification, or real key-acceptance recommendation. Phase 13 observations are not automatically substituted. certified remains false.")
