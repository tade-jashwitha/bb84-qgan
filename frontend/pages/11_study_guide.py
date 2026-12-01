import streamlit as st
from frontend.components.common import header,ROOT,disclaimer

header("LEARNING RESOURCES", "Study guide & faculty demonstration", "An undergraduate-friendly route through the research question, quantum and statistical mathematics, GAN/QGAN architecture, implementation evidence, and scientific limits.")
st.subheader("Research problem")
st.write("BB84 distributes quantum states using two incompatible bases. Matching-basis outcomes form sifted bits; the observed disagreement rate summarizes channel errors. This project implements small-system quantum operations and conditional generators from scratch, then evaluates whether learned methods add value for a defined benign-channel estimation task. Phase 11 found that direct observed QBER outperformed the learned baselines on its fixed test and held-out groups.")
st.subheader("Architecture and core equations")
st.markdown("""1. **Quantum state:** a normalized vector `|ψ⟩`; measurement probabilities are `|⟨j|ψ⟩|²`.
2. **Density matrix:** `ρ=|ψ⟩⟨ψ|` for a pure state; mixtures are `ρ=Σᵢpᵢ|ψᵢ⟩⟨ψᵢ|`.
3. **Quantum channel:** `E(ρ)=ΣᵢKᵢρKᵢ†`; trace preservation requires `ΣᵢKᵢ†Kᵢ=I`.
4. **BB84 statistic:** `QBER = errors / compared bits`; a Wilson interval describes finite-sample uncertainty under a binomial model.
5. **CGAN:** generator maps latent noise plus condition to a five-value policy representation; discriminator returns a raw logit.
6. **Hybrid QGAN:** classical encoders map inputs to rotation angles, an analytic two-qubit circuit returns four Born probabilities, and a classical readout maps them to the same policy representation.
7. **Finite-key lesson:** theorem terms depend on protocol-specific quantities and assumptions; descriptive QBER is not itself a proof of secret key.
""")
st.subheader("Verified project references")
docs=[("Complete implementation reference","docs/from_scratch/COMPLETE_MATHEMATICAL_REFERENCE.md"),("Formula-to-code mapping","docs/from_scratch/FORMULA_TO_CODE_MAPPING.md"),("Quantum foundations","docs/from_scratch/MATHEMATICAL_FOUNDATIONS.md"),("BB84 protocol mathematics","docs/from_scratch/BB84_PROTOCOL_MATHEMATICS.md"),("Quantum noise models","docs/from_scratch/QUANTUM_NOISE_MATHEMATICS.md"),("Classical GAN","docs/from_scratch/CLASSICAL_GAN_MATHEMATICS.md"),("Quantum generator","docs/from_scratch/QUANTUM_GENERATOR_MATHEMATICS.md"),("Statistics and dataset","docs/from_scratch/STATISTICS_AND_DATASET_MATHEMATICS.md"),("Faculty demonstration guide","docs/from_scratch/FACULTY_DEMONSTRATION_GUIDE.md"),("Viva questions","docs/from_scratch/FACULTY_VIVA_QUESTIONS.md"),("Limitations and reproducibility","docs/from_scratch/LIMITATIONS_AND_REPRODUCIBILITY.md"),("Finite-key theorem mathematics","docs/research_v2/FINITE_KEY_IMPLEMENTATION_MATHEMATICS.md"),("Finite-key protocol assumptions","docs/research_v2/FINITE_KEY_PROTOCOL_ASSUMPTIONS.md")]
for label,rel in docs:
    path=ROOT/rel
    with st.expander(label):
        if path.is_file(): st.markdown(path.read_text(encoding="utf-8"))
        else: st.warning(f"Document unavailable: {rel}")
st.subheader("Suggested faculty demonstration")
st.markdown("1. Prepare `|0⟩`, apply Hadamard, inspect amplitudes and probabilities.\n2. Use the seeded benign BB84 page to compare identity and channel-noise runs.\n3. Change finite bit counts and observe how the Wilson interval responds.\n4. Inspect the exact source-derived QGAN gate sequence and analytic probabilities.\n5. Compare the frozen Phase 11 direct-QBER and learned baseline results.\n6. Run Phase 14’s synthetic theorem illustration and list the unverified premises.")
st.subheader("Viva prompts")
questions=["Why can an X-basis measurement reveal a relative phase that a Z-basis measurement does not?","What does Kraus completeness guarantee about trace?","Why are QBER and phase-error rate not interchangeable in a finite-key proof?","What does the discriminator’s raw logit mean, and what does it not mean?","Why might direct observed QBER beat a learned regressor on the Phase 11 target?","Which TLGR theorem assumptions are absent from the project’s synthetic assessment data?","What is the difference between parity on a fixed fixture and physical validation?"]
for q in questions: st.markdown(f"- {q}")
disclaimer("Explanations are grounded in the linked project documentation. The implementation supports small state dimensions and a specific analytic two-qubit circuit; it is not a general-purpose quantum or QKD platform.")
