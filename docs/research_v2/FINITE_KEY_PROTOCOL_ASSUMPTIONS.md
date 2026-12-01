# Protocol assumption-to-input map

Source: TLGR 2012 Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4), [Nature article](https://www.nature.com/articles/ncomms1631), [full text and supplement](https://arxiv.org/pdf/1103.4130). Status values indicate what this software can establish, not whether a real protocol is secure.

| Requirement | Educational input / quantity | Software status and project evidence |
|---|---|---|
| Source is a qubit source or paper-supported entanglement realization | `source_is_qubit_or_supported_entanglement_source` | User assertion only; not verified in simulator. |
| Preparation quality parameter `q` characterized | `preparation_quality_q`, `preparation_quality_q_is_independently_characterized` | Numeric range is checked; physical characterization missing. Ideal qubit example uses `q=1`. |
| Fresh uniform random bits and basis choices | `fresh_uniform_random_basis_choices_and_bits` | Assertion only; RNG evidence missing. |
| Paper’s asymmetric X/Z basis probabilities | `alice_and_bob_use_tlgr_asymmetric_basis_probabilities` | Assertion only; must match paper’s probabilities based on `n,k`. |
| Basis-independent Bob detection | `bob_detection_probability_is_basis_independent` | Assertion only; detector characterization absent. |
| Postponable X measurement / same-statistics premise | `bob_x_measurements_are_postponable_until_after_parameter_estimation` | Assertion only; device model unreviewed. |
| Stop after at least `n` X and `k` Z detections | `sifting_stops_after_at_least_n_x_and_k_z_detections` | `n_raw_key_bits`, `k_parameter_sample_bits`, plus assertion; no acquisition transcript. |
| Random selection of `n` X key bits | `n_x_key_bits_are_selected_randomly_from_x_matches` | Assertion only. |
| Compare all `k` Z sample bits | `all_k_z_sample_bits_are_compared_for_parameter_estimation` | `sample_error_count` is an educational observation; provenance not authenticated. |
| Sample abort threshold | `q_tol`, `sample_error_count/k`, `abort_occurs_if_sample_error_rate_exceeds_q_tol` | Arithmetic checked; actual abort enforcement is not. |
| Bounded reconciliation leakage | `leak_ec_bits`, `reconciliation_public_leakage_is_bounded_by_leak_ec` | Numeric nonnegative range checked; transcript/leakage proof absent. |
| Correctness verification universal-2 hash | `epsilon_cor`, `correctness_verification_uses_random_universal2_hash` | Parameter checked; cryptographic operation not performed. |
| Universal-2 privacy amplification | `epsilon_bar`, `privacy_amplification_uses_random_universal2_hash` | Parameter checked; hash not executed. |
| Authenticated classical channel | `classical_channel_is_authenticated` | Assertion only; authentication mechanism absent. |
| Authentication failure separately composed | `authentication_failure_is_separately_composed` | Assertion only; not included in S3–S4 numeric bound. |
| Secrecy budget/allocation | `epsilon`, `epsilon_bar`, `epsilon_sec` | Mathematical domains and `2ε+ε̄≤ε_sec` checked. Not an end-to-end composable budget because external authentication composition is absent. |
| General-attack scope and device premises acknowledged | `general_attack_scope_and_device_model_are_acknowledged` | Assertion only; expert review absent. |
| Abort on insufficient counts or failed verification | `abort_occurs_if_counts_are_insufficient_or_verification_fails` | Assertion only; evaluator does not run protocol. |

The output separates:

1. **Verified mathematical inputs:** schema/type/domain checks and arithmetic on supplied values.
2. **User-supplied assumptions:** values in `protocol_assumptions`; never evidence of physical truth.
3. **Unsupported conditions:** any explicitly false assumption.
4. **Missing observations/evidence:** omitted or null assumptions and absent numerical fields. Missing numeric values produce `insufficient_inputs`.
5. **Independent review:** always `not_performed`; it cannot be set by an input flag.

Phase 11/13 QBER summaries, Wilson intervals, learned predictions, and descriptive communication reports do not map to `n,k,q`, sample error transcript, or reconciliation leakage. They are not accepted as substitutes.
