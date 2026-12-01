import streamlit as st
from frontend.adapters import core
from frontend.components.common import header,disclaimer,ROOT

header("PRESERVED RESEARCH EVIDENCE", "Validation & reproducibility", "A source-linked record of mathematical parity, defensive assessment compatibility, dependency boundaries, and artifact integrity. These are recorded studies—not a verification run performed by this page.")
st.subheader("Regression status recorded at Phase 14")
st.dataframe({"Suite":["Original repository","From-scratch Phase 1–9","Phase 11 focused","Phase 13 focused","Phase 14 focused"],"Passed":[217,139,10,19,7],"Scope note":["Pre-existing user edits present in main checkout","Preserved mathematical implementation","Defensive benchmark","Descriptive assessment integration","Conditional finite-key arithmetic"]},hide_index=True,width="stretch")
st.caption("Sum across the separately reported suites: 392 tests. Counts are from documented runs; launching this page does not execute these tests.")
st.subheader("Parity evidence by distinct calculation")
try:
    text=(ROOT/"docs/from_scratch/VALIDATION_RESULTS.md").read_text(encoding="utf-8")
    lines=[line for line in text.splitlines() if line.startswith("|")]
    st.markdown("The source report retains each reference, dtype, fixture, tolerance and error separately. See `docs/from_scratch/VALIDATION_RESULTS.md` for the full table; values with different conventions are not compared as one score.")
    st.code("\n".join(lines[:22]),language="text")
except OSError as exc: st.warning(f"Parity report unavailable: {exc}")
try:
    compat=core.read_json(core.COMPATIBILITY)
    st.subheader("Phase 13 × Phase 11 compatibility")
    st.metric("Valid descriptive assessments",f"{compat['valid_assessments']}/{compat['dataset_records']}")
    st.json({"direct_qber_agreement":compat["direct_qber_agreement"],"wilson_consistency":compat["wilson_consistency"],"numerical_precision":compat["numerical_precision"],"runtime":compat["runtime"]})
except (OSError,ValueError,KeyError) as exc: st.warning(f"Compatibility record unavailable: {exc}")
st.subheader("Frozen artifacts and data digests · live read-only verification")
try:
    audit=core.verify_artifacts()
    st.write(f"Frozen Phase 1 files: **{audit['frozen_match_count']}/{audit['frozen_expected_count']} match** · Phase 11 JSONL manifest: **{'MATCH' if audit['dataset_matches_manifest'] else 'MISMATCH'}** · Phase 11 baseline file Git blob: **{'MATCH' if audit['baseline_results_match_start_commit'] else 'MISMATCH'}**")
    st.json(audit)
except (OSError,ValueError,KeyError) as exc: st.warning(str(exc))
st.markdown("**Scope:** gate/state/noise and model parity rows cite specific comparison engines and tolerances. The controlled parameter-shift and Adam checks are not an end-to-end training-trajectory reproduction. The preserved report notes unavailable checkpoints and unresolved full historical lineage. No quantum advantage claim is supported.")
disclaimer("Observed numerical agreement is tied to its fixture, dtype, tolerance, and reference implementation. It is not a universal correctness proof, physical-system validation, or cryptographic security guarantee.")
