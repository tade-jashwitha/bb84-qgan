# Finite-key educational evaluator limitations

- The only theorem selected is TLGR 2012 Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4). It is a source-checked implementation with no independent expert review.
- The evaluator returns one allocation’s conditional theorem bound. It does not perform the maximum over `ε, ε̄`, and it does not generate or certify a key.
- Assumption values are caller declarations; they do not verify a source, detectors, basis RNGs, sampling, authentication, or cryptographic code.
- Phase 11 synthetic QBER records, Wilson intervals, empirical information measurements, and ML predictions are not protocol observables for this theorem. Phase 13 assessment outputs are deliberately not consumed.
- Existing simulator applicability is unestablished. In particular, no demonstrated protocol raw-key/sample transcript, characterized source quality, TLGR asymmetric basis selection, basis-independent detection, postponed-X-measurement equivalence, bounded reconciliation leakage, universal-2 verification/privacy hashing, or separately composed authentication budget exists in the input evidence reviewed for this phase.
- Weak coherent pulse sources require additional source treatment (for example, a suitable decoy-state or tagging proof); this implementation does not supply one.
- The theorem’s stated device/source conditions and abort behavior must hold. Authentication is assumed and its failure is not in the displayed theorem expression.
- Floating-point arithmetic is used, with an integer-size guard. Values near an integer rounding boundary are not certified using directed rounding or intervals.
- Inputs are synthetic educational JSON only; there is no live acquisition, frontend, key material, production cryptographic operation, or real-session output mode.
- No deployment, push, merge, or production certification is part of Phase 14.

These constraints are enforced or surfaced in the schema, evaluator output, CLI, and [Phase 14 report](PHASE_14_REPORT.md).
