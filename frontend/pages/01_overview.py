from __future__ import annotations
from collections import Counter
import streamlit as st
from frontend.components.common import header, disclaimer, ROOT
from from_scratch.reproducibility import read_git_commit
from frontend.adapters import core

header("RESEARCH LABORATORY", "BB84-QGAN — Quantum Communication Research Laboratory",
       "An interactive, local teaching laboratory for quantum communication mathematics, model architectures, and transparent research evidence.")
st.markdown("**Research objective.** Build and validate from-scratch mathematical models for BB84 communication, conditional classical and hybrid quantum generators, and their statistical evaluation—while showing where the evidence ends.")
st.markdown("""<div class="lab-card"><b>System flow</b><br><br>
Alice state preparation → quantum gates / Kraus channel → Bob measurement → basis reconciliation and sifting → descriptive statistics → conditional CGAN or two-qubit QGAN → discriminator → manual loss, gradients and Adam.<br><br>
Separate evidence tracks: Phase 11 defensive dataset → classical baselines → Phase 13 descriptive assessment → Phase 14 conditional finite-key arithmetic.
</div>""", unsafe_allow_html=True)
st.write("")
c1,c2,c3,c4=st.columns(4)
try: records=core.defensive_records()
except (OSError,ValueError) as exc:
    records=[];st.warning(f"Defensive dataset unavailable: {exc}")
if records:
    group_count=len({r['scenario_group_id'] for r in records})
    category_count=len({r['ground_truth']['channel_category'] for r in records})
    partition_counts=dict(Counter(r['partition'] for r in records))
else:
    group_count=category_count=0;partition_counts={}
c1.metric("Quantum core", "NumPy / from scratch")
c2.metric("Phase 11 records", len(records))
c3.metric("Phase 13", "Descriptive only")
c4.metric("Phase 14", "Conditional math")
st.caption(f"Phase 11 groups: {group_count} · channel categories: {category_count} · partitions: {partition_counts}")
st.subheader("Research contribution")
st.write("The project provides an explicit mathematical implementation and parity evidence for small quantum states, BB84 operations, Kraus channels, statistics, GAN forwards, hybrid circuit probabilities, gradients, and optimizer steps. The later defensive benchmark asks a narrow benign-channel expected-QBER estimation question; it is separate from the generative research task.")
st.subheader("Verified recorded results")
st.caption("These are recorded verification results from project reports, not tests executed by opening this application.")
st.dataframe({"Suite":["Original repository","From-scratch Phase 1–9","Phase 11","Phase 13","Phase 14","Phase 15 adapters","Phase 15 Streamlit page/navigation smoke"],"Recorded passed tests":[217,139,10,19,7,6,2]},hide_index=True,width="stretch")
st.caption("Reported total: 400 tests across separately reported suites; the Phase 15 frontend tests are additive. Core and focused-suite totals retain their original scope.")
try:
    audit=core.verify_artifacts()
    st.success(f"Live read-only check: frozen Phase 1 artifacts {audit['frozen_match_count']}/{audit['frozen_expected_count']} match; Phase 11 dataset manifest: {'MATCH' if audit['dataset_matches_manifest'] else 'MISMATCH'}; Phase 11 results Git blob: {'MATCH' if audit['baseline_results_match_start_commit'] else 'MISMATCH'}.")
    st.caption(f"Dataset SHA-256: `{audit['dataset_sha256']}` · baseline results Git blob: `{audit['baseline_results_git_blob']}`")
except (OSError,ValueError,KeyError) as exc:
    st.warning(f"Artifact verification unavailable: {exc}")
commit=read_git_commit(ROOT)
st.caption(f"Current source commit: `{commit or 'unavailable in this checkout'}`")
st.subheader("Architecture at a glance")
left,right=st.columns(2)
left.markdown("**Classical CGAN**  \n16 latent + 2 condition features → 18 inputs → two 128-wide LayerNorm / LeakyReLU / dropout blocks → family, PIR and probe heads.")
right.markdown("**Hybrid QGAN V4/V5**  \nClassical latent/condition encoders → angle encoding → two-qubit, two-layer analytic circuit → four Born probabilities → classical readout.")
st.subheader("Scientific boundaries")
disclaimer("QBER, Wilson intervals, empirical information measurements, and defensive-model predictions are descriptive statistics. They do not prove secrecy or identify an adversary. The finite-key demo is conditional on theorem assumptions that have not been established for the simulator. No quantum advantage or certified key is claimed.")
st.caption("Local UI · read-only evidence · no hardware, network transmission, checkpoint loading, or research-model training.")
