import streamlit as st
from frontend.adapters.core import defensive_assessment
from frontend.components.common import header,disclaimer

header("PHASE 13 · DESCRIPTIVE", "Defensive communication assessment", "Enter local observation counts and call the strict Phase 13 parser and assessment engine. The classification compares descriptive statistics with only the application limit you supply.")
with st.form("assessment"):
    a,b,c=st.columns(3)
    transmitted=a.number_input("Transmitted signals",1,10_000_000,1000)
    sifted=b.number_input("Sifted signals",0,int(transmitted),500)
    compared=c.number_input("Compared bits",0,int(sifted),300)
    errors=st.number_input("Observed errors",0,int(compared),12)
    confidence=st.selectbox("Confidence level",[.90,.95,.99,.999],index=1)
    with_limit=st.checkbox("Supply application-specific reliability limit",value=False)
    limit=st.slider("Application limit (QBER fraction)",0.,1.,.05,.005,disabled=not with_limit)
    by_basis=st.checkbox("Supply basis-specific counts",value=False)
    if by_basis:
        x_n=st.number_input("X compared bits",0,int(compared),int(compared)//2);x_k=st.number_input("X errors",0,int(x_n),min(int(errors),int(x_n)//10))
        z_n=st.number_input("Z compared bits",0,int(compared),int(compared)-int(x_n));z_k=st.number_input("Z errors",0,int(z_n),max(0,int(errors)-int(x_k)))
    submitted=st.form_submit_button("Assess descriptive observations",type="primary")
if submitted:
    try:
        basis=None
        if by_basis:
            basis=((int(x_n),int(x_k)),(int(z_n),int(z_k)))
        report=defensive_assessment(transmitted=int(transmitted),sifted=int(sifted),compared=int(compared),errors=int(errors),confidence=float(confidence),limit=float(limit) if with_limit else None,x_counts=basis[0] if basis else None,z_counts=basis[1] if basis else None)
        st.session_state["assessment_report"]=report
    except (TypeError,ValueError) as exc: st.error(f"Input validation failed: {exc}")
report=st.session_state.get("assessment_report")
if report:
    metrics=report["metrics"];q=metrics["observed_qber"];wilson=metrics["wilson_interval"];classification=report["classification"]
    x1,x2,x3,x4=st.columns(4);x1.metric("Observed QBER",f"{q['value']:.4%}" if q["value"] is not None else "Unavailable");x2.metric("Errors / compared bits",f"{q['numerator_errors']} / {q['denominator_compared_bits']}");x3.metric("Sifting efficiency",f"{metrics['sifting_efficiency']['value']:.2%}");x4.metric("Classification",classification["status"])
    st.write(f"Wilson interval ({wilson['confidence_level']:.1%} descriptive confidence): [{wilson['lower']:.4%}, {wilson['upper']:.4%}], width {wilson['width']:.4%}. Standard error {metrics['descriptive_standard_error']['value']:.4%}.")
    st.caption(classification["explanation"])
    if metrics["basis_specific"]:
        st.write("Basis-specific descriptive bit-error statistics (not phase-error bounds)");st.json(metrics["basis_specific"])
    st.write("Missing optional inputs",report["missing_or_unsupported_inputs"]["missing_optional_inputs"])
    st.write("Not collected by this engine",report["missing_or_unsupported_inputs"]["not_collected"])
    st.json(report["security_limitations"])
    with st.expander("Complete validated report JSON"): st.json(report)
disclaimer("The user-supplied application limit is not a universal QKD threshold. This statistical report does not identify an adversary, produce a security percentage, certify a key, or establish formal finite-key security.")
