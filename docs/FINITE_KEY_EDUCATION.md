# Finite Key Education

This consolidated reference replaces multiple development-era documents. Original local copies are preserved in the organization worktree but are not included as separate public files.


## Finite-key educational API reference

Package: `from_scratch.finite_key_education` (Python standard library only).

- `schema.FiniteKeyInput`: immutable typed record carrying version, theorem ID, provenance, fixed educational mode, numerical values, and assumption declarations.
- `schema.parse_finite_key_input(mapping)`: validates JSON-shaped input and rejects unknown top-level or nested fields, bad types, and unsupported modes.
- `engine.binary_entropy_truncated(x)`: TLGR theorem entropy convention; rejects negative/non-finite input and returns one for `x>1/2`.
- `engine.evaluate_finite_key(FiniteKeyInput)`: returns separate `numerical_evaluation`, `security_applicability`, and `protocol_abort` objects. It accepts no Phase 13 report object and raises `TypeError` for a non-schema argument.
- `cli.main`: local offline JSON interface exposed as `python -m from_scratch.finite_key_education`.

Numeric input names and units are documented in [formula mapping](FINITE_KEY_EDUCATION.md); assumption names and their evidence status are in [protocol map](FINITE_KEY_EDUCATION.md). The theorem equations and conventions are in [mathematics](FINITE_KEY_EDUCATION.md).

Schema version: `1.0`. The theorem ID is `TLGR-2012-Supplementary-Note-1-Theorem-2-Eqs-S3-S4`. The only allowed mode is `synthetic_educational`. Numeric inputs may be omitted to request an explicit insufficient-input report. If all numeric inputs are present, domains are validated and a feasible `(epsilon, epsilon_bar)` allocation is required. CLI invalid input exits with status 2. Output JSON is sorted and deterministic for fixed inputs, subject to runtime floating-point behavior.

The interface is educational and local. It does not create keys, certify security, verify physical assumptions, compose authentication, or recommend acceptance of a real key. `expert_review_status` is not user-configurable and remains `not_performed`.


## Finite-key formula-to-code mapping

Primary equation source: Tomamichel et al. (2012), Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4), DOI [10.1038/ncomms1631](https://doi.org/10.1038/ncomms1631); [Nature](https://www.nature.com/articles/ncomms1631), [full text including supplement](https://arxiv.org/pdf/1103.4130).

| Paper expression | Implementation |
|---|---|
| `μ(ε)=sqrt(((n+k)/(nk))*((k+1)/k)*ln(1/ε))` (S4) | `engine.py`: arithmetic using `-log(ε)` for stable small-ε evaluation. |
| `h(Q_tol+μ)` (S3) | `binary_entropy_truncated`: binary entropy through 1/2, then 1 for any larger argument, as defined in the theorem. |
| `−2log₂(1/(2ε̄))` | `2 + 2log₂(ε̄)`, algebraically identical and stable for small positive `ε̄`. |
| `−log₂(2/ε_cor)` | `log₂(ε_cor)−1`, algebraically identical. |
| `floor[...]` | Python `math.floor` applied to the evaluated real expression; not interval-certified. |
| maximum over feasible `(ε,ε̄)` | Not searched. The caller supplies one feasible pair; report labels this allocation scope. |

The computation is not a composition of multiple proofs. The sample check `λ=sample_error_count/k` is the protocol’s abort check against `Q_tol`; the theorem’s entropy uses `Q_tol+μ`, not `λ+μ`. No Wilson confidence interval or Phase 11 prediction enters the expression.

### Inputs

The JSON object requires `schema_version` (`"1.0"`), `theorem_id` (`TLGR-2012-Supplementary-Note-1-Theorem-2-Eqs-S3-S4`), non-empty `provenance`, `mode` (`synthetic_educational`), and `numerical_inputs`. Numerical fields are `n_raw_key_bits`, `k_parameter_sample_bits`, `sample_error_count`, `preparation_quality_q`, `q_tol`, `epsilon`, `epsilon_bar`, `epsilon_sec`, `epsilon_cor`, and `leak_ec_bits`. Missing numerical values yield `insufficient_inputs`; mathematical domain violations are rejected.

Optional `protocol_assumptions` accepts only named boolean or null declarations. False conditions yield `unsupported`; absent or null declarations yield `insufficient_evidence`; all true declarations yield `provisional_unreviewed`. None is physical validation. Real-session mode and unknown fields are rejected.

### Output and command line

```powershell
python -m from_scratch.finite_key_education demo
python -m from_scratch.finite_key_education assess .\synthetic-input.json --output .\assessment.json
```

Input may be one JSON object or a non-empty array of objects. Output is deterministic sorted JSON for a fixed input and runtime. Malformed or invalid values return a concise error and exit code 2. The demo declares assumptions true solely to demonstrate the output gate; its applicability remains provisional and uncertified. CLI paths are local file paths. The package writes no keys and makes no recommendation to accept a real session.

Every report contains theorem provenance, equation IDs, numeric components when available, allocation scope, assumption status, protocol abort status, and permanent `certified: false`, `expert_review_status: not_performed` boundaries. See the source schema and CLI for the exact versioned interface.


## Frontend integration contract (future work only)

This contract documents possible presentation of the separate Phase 13 and Phase 14 outputs. No frontend is built in Phase 14.

| Display concept | Source/status | Required presentation |
|---|---|---|
| Observed QBER | Phase 13 descriptive observation | Label as observed communication statistic with sample context; do not label as security. |
| Wilson interval | Phase 13 statistical uncertainty | Display interval and confidence level as statistical uncertainty, not a finite-key theorem bound. |
| Communication reliability assessment | Phase 13 defensive assessment | Preserve its own status and limitations; do not promote reliability to secrecy. |
| Conditional theorem arithmetic | Phase 14 `numerical_evaluation.components` | Show TLGR citation, Eqs. S3–S4, input allocation, terms, sample abort, and conditional/provisional label. Never label a result “secure key.” |
| Missing theorem prerequisites | Phase 14 missing numerical inputs / assumptions | Display each missing input or evidence item. False assumption must show unsupported. |
| Expert-review status | Phase 14 fixed output | Display `not_performed`; user input cannot change it. |
| Security applicability | Phase 14 `security_applicability` | Preserve `unsupported`, `insufficient_evidence`, or `provisional_unreviewed`. `certified` remains false. |

Keep Phase 13 communication assessment and Phase 14 theorem arithmetic as independent panels with no implicit conversion. Do not feed learned predictions or Wilson interval endpoints into the theorem inputs. No real-session or key-acceptance workflow is supported by the current API.


## Finite-key implementation mathematics

### Source and theorem

Tomamichel, Marco; Lim, Charles Ci Wen; Gisin, Nicolas; Renner, Renato (2012), “Tight finite-key analysis for quantum cryptography,” *Nature Communications* 3, 634, published January 17, 2012, DOI [10.1038/ncomms1631](https://doi.org/10.1038/ncomms1631). See [publisher article](https://www.nature.com/articles/ncomms1631), [arXiv full text with supplementary notes](https://arxiv.org/pdf/1103.4130), and [PMC record](https://pmc.ncbi.nlm.nih.gov/articles/PMC3274703/). The selected result is Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4). This is one theorem and one protocol; no equation has been imported from a different proof.

### Equations and every symbol

The paper states (logs base 2 except `ln`):

```text
ℓ ≤ max_{ε>0, ε̄>0, 2ε+ε̄≤ε_sec} floor[
  n(q − h(Q_tol + μ(ε))) − 2 log₂(1/(2 ε̄))
  − leak_EC − log₂(2/ε_cor)
]                                                        (S3)

μ(ε) = sqrt( ((n+k)/(n k)) ((k+1)/k) ln(1/ε) )          (S4)
```

| Term | Definition, purpose, domain, and project connection |
|---|---|
| `ℓ` | Integer final-key length in bits. S3 gives a maximum permitted length under the theorem. The evaluator reports a conditional upper bound, not a key. |
| `n` | Number of sifted X-basis raw-key bits; positive integer. Phase 11’s 360 records are not this transcript. |
| `k` | Number of Z-basis parameter-estimation samples; positive integer. In the specified protocol all `k` sample bits are compared. |
| `Q_tol` | Protocol acceptance threshold, in `[0,1]`. If observed sample rate `λ` exceeds it, protocol aborts. It is a protocol choice, not the observed error fraction. |
| `λ` | `sample_error_count/k`, domain `[0,1]`. Used for the protocol’s sample abort test only. It is not substituted into S3’s `h(Q_tol+μ)`. |
| `q` | Source preparation quality, `[0,1]`. The source-dependent entropy contribution is `nq`. For ideal qubit preparations in this protocol, `q=1`; simulator QBER does not establish `q`. |
| `h(x)` | Truncated binary entropy as defined by TLGR: `−xlog₂x−(1−x)log₂(1−x)` for `0≤x≤1/2`, and `1` for `x>1/2`. Set `h(0)=0` by continuity. Domain is nonnegative, including `x>1`; do not silently clamp. It quantifies the entropy penalty for the theorem’s phase-error allowance. |
| `μ(ε)` | Finite-sample correction. For `n,k≥1`, `0<ε<1`, radicand is nonnegative. It grows for smaller samples and smaller `ε`. |
| `ε` | Positive proof/smoothing allocation parameter. |
| `ε̄` | Positive privacy amplification allocation parameter. Its cost in S3 is `−2log₂(1/(2ε̄))`. |
| `ε_sec` | Secrecy parameter budget; allocation must satisfy `2ε+ε̄≤ε_sec`, and software restricts all epsilon inputs to `(0,1)`. |
| `leak_EC` | Upper bound on public information revealed during information reconciliation, measured in bits; subtract it from available key entropy. |
| `ε_cor` | Correctness failure parameter in `(0,1)`. Correctness verification uses a universal-2 hash; the protocol text gives verification length `ceil(log₂(1/ε_cor))`. |
| `floor` | Greatest integer no larger than the real expression. The software uses floating-point before floor; near-integer results have no interval-arithmetic guarantee. |
| `max` | Mathematical optimization over feasible `ε,ε̄`. The software intentionally evaluates one caller-chosen feasible pair only, so it gives one theorem-valid sufficient instance, not the optimum. |

### Mathematical domains and numerical convention

Require `n,k≥1` integers; `0≤errors≤k`; `q,Q_tol∈[0,1]`; `leak_EC≥0`; and `ε,ε̄,ε_sec,ε_cor∈(0,1)`, with `2ε+ε̄≤ε_sec`. `ln(1/ε)>0`. The code rejects invalid values rather than repairing them. It also rejects `n+k>2^53` because Python double arithmetic no longer exactly represents all integers above that scale. The entropy branch is applied as published for `Q_tol+μ>1/2`, including arguments above one.

The two hash-related terms have different functions. `−2log₂(1/(2ε̄))` is the privacy-amplification sacrifice in this theorem. `−log₂(2/ε_cor)` accounts for correctness verification. Information reconciliation leakage is separately subtracted. An authenticated classical channel is assumed by the protocol; its authentication failure is outside this displayed formula and must be separately composed in any real security proof.

Phase 12’s guide described entropy inputs above one as invalid; the actual TLGR definition has the upper branch `h(x)=1` for all `x>1/2`. Phase 14 follows the theorem, and notes that this can make the bound non-positive.

The repository does not implement reconciliation, universal-2 hashing, authentication, quantum measurement, or secrecy-distance computation. See [protocol map](FINITE_KEY_EDUCATION.md) and [limitations](FINITE_KEY_EDUCATION.md).


## Finite-key educational evaluator limitations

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

These constraints are enforced or surfaced in the schema, evaluator output, CLI, and [Phase 14 report](DEVELOPMENT_HISTORY.md).


## Finite-key BB84 theorem — undergraduate guide

This guide explains the selected result in [FINITE_KEY_THEOREM_REVIEW.md](FINITE_KEY_EDUCATION.md): Tomamichel, Lim, Gisin, and Renner (2012), Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4). It concerns a precisely defined protocol; it does not make a simulator’s QBER into a security proof.

### Protocol picture

Alice encodes random bits using one of two mutually unbiased bases; Bob randomly measures in one basis. Matching-basis detections are sifted. In the selected asymmetric protocol, X-basis bits form the raw key, while Z-basis bits form a random parameter-estimation sample. Parties compare sample bits publicly, reconcile their raw keys, verify equality, and shorten the reconciled key with privacy amplification. Public messages must be included in the proof transcript or leakage accounting.

Sample errors bound the *counterfactual* complementary-basis (phase) error of the X-key bits. They are not the same by definition as overall observed QBER. Since a finite sample may differ from the unsampled key bits, the theorem adds a sampling margin.

### Key-length condition

\[
\ell \le \max_{\substack{\varepsilon>0,\;\bar\varepsilon>0\\2\varepsilon+\bar\varepsilon\le\varepsilon_{\rm sec}}}
\left\lfloor n\left[q-h\!\left(Q_{\rm tol}+\mu(\varepsilon)\right)\right]
-2\log_2\!\frac{1}{2\bar\varepsilon}
-\operatorname{leak}_{\rm EC}
-\log_2\!\frac{2}{\varepsilon_{\rm cor}}\right\rfloor.
\tag{1: TLGR Supplementary Note 1, Theorem 2, (S3)–(S4)}
\]

Definitions:

- ℓ is the integer number of final secret bits.
- n is the positive number of retained X-basis raw-key bits; k is the positive number of Z-basis sample bits.
- q=−log₂(c) measures basis incompatibility via maximum basis overlap c; ideal mutually unbiased qubit bases have c=1/2, so q=1.
- Q_tol is the protocol’s accepted sample-error threshold; it must match the theorem’s sample definition.
- μ is the finite-sampling margin below.
- h is the paper’s truncated binary entropy.
- leak_EC is a valid upper bound in bits on public error-correction leakage.
- ε_sec is the secrecy budget; positive ε and ε̄ allocate it subject to 2ε+ε̄≤ε_sec.
- ε_cor is the tolerated probability of accepting unequal keys, with 0<ε_cor<1.
- log₂ is base-two logarithm; floor rounds down to an integer; max chooses a feasible budget allocation.

The expression is a sufficient upper limit on allowed key output under theorem assumptions, not a guarantee of producing that many bits. Parameter allocations and thresholds must follow the protocol proof, not be tuned on held-out data.

### Sampling and entropy terms

\[
\mu(\varepsilon)=\sqrt{\frac{n+k}{nk}\,\frac{k+1}{k}\,\ln\frac{1}{\varepsilon}}.
\tag{2: TLGR (S4)}
\]

For n,k>0 and 0<ε<1, μ is a nonnegative dimensionless margin for the paper’s random sampling without replacement. Larger samples lower fluctuations; a smaller failure allocation ε increases the margin. It is not a generic confidence interval. If Q_tol+μ is outside [0,1], inputs are invalid. If it is at least 1, there is no useful positive key; abort/no-key, never extrapolate.

\[
h_2(x)=-x\log_2x-(1-x)\log_2(1-x),\quad 0\le x\le\tfrac12;
\qquad h(x)=1,\quad x>\tfrac12.
\tag{3: TLGR entropy convention}
\]

Use the continuous endpoint convention 0 log₂0=0. Binary entropy rises from 0 to 1 on [0,1/2]; the paper caps it at one above 1/2. The input is an error probability. The term n[q−h(Q_tol+μ)] is the entropy left after accounting for the estimated complementary-basis error.

### Proof ideas

#### Smooth entropic uncertainty

\[
H_{\min}^{\varepsilon'}(X|E)+H_{\max}^{\varepsilon'}(Z|Z')\ge n q.
\tag{4: TLGR main-text Eq. (4)}
\]

X is the potential key string in one basis, Z the complementary-basis string, E Eve’s quantum system, and Z′ its proof reference record. Smooth min-entropy describes how unpredictable X remains to Eve, allowing a small distance ε′ from the actual state. Smooth max-entropy describes complementary correlation/uncertainty. q measures basis incompatibility. These are proof quantities, not values read from simulator data. The smooth entropy framework originates in Tomamichel and Renner (2011).

The sample bound controls a complementary-basis error term; the uncertainty relation converts that into a lower bound on Eve’s uncertainty about the key.

#### Privacy amplification

TLGR Supplementary Eq. (S2) applies the quantum leftover hash lemma to a universal2 hash. In plain terms, mapping a sufficiently unpredictable long key to fewer bits makes the output close to uniform and independent of Eve. The hash seed may be public and must be included in the protocol transcript. The ε̄ logarithmic penalty in (1) is the paper’s privacy-amplification security cost. Arbitrary deterministic truncation is not an equivalent proof.

The adversary’s relevant system includes public information, such as error-correction messages. A proof must account for each message without omissions or double counting.

#### Error correction and correctness

Error correction helps Alice and Bob agree but reveals information. leak_EC subtracts a proven upper bound on revealed bits, including relevant syndromes; it is not simply the observed error count.

TLGR Theorem 1 uses a universal2 verification tag:

\[
t_{\rm ver}=\left\lceil\log_2\frac{1}{\varepsilon_{\rm cor}}\right\rceil,
\qquad
\Pr[K_A\ne K_B\mid\mathrm{accept}]\le 2^{-t_{\rm ver}}\le\varepsilon_{\rm cor}.
\tag{5: TLGR Theorem 1}
\]

K_A and K_B are candidate final keys and t_ver is tag length. Universal2 hashing bounds the collision probability for distinct strings. Equation (1) already contains the theorem’s verification cost; do not replace it with another tag cost or subtract an incompatible amount.

#### Composition, authentication, and abort

\[
\varepsilon_{\rm total}\le\varepsilon_{\rm sec}+\varepsilon_{\rm cor}.
\tag{6: TLGR composition statement}
\]

Secrecy means the accepted key is close to uniform and independent of Eve/transcript; correctness limits undetected disagreement. This composition covers the paper’s stated secrecy and correctness definitions, not authentication failure automatically.

The theorem assumes an authenticated classical channel. A future protocol must name its authentication method, resource assumptions, and failure probability, then compose that budget explicitly. Abort if valid detections or samples are insufficient, sample threshold fails, protocol checks fail, a leakage bound is unavailable, or no positive integer key is supported. Abort probability on an honest channel (robustness/availability) is a separate performance measure.

### Link to this project

Current QBER estimates and Wilson intervals are empirical diagnostics. They are not the phase-error sampling theorem, smooth min-entropy, reconciliation leakage, correctness proof, or privacy-amplification output. Phase 11 consists of synthetic benign-channel records, not adversarial QKD samples. No secret length is computed in this phase.

### Sources

- [TLGR 2012 publisher full text and supplement](https://www.nature.com/articles/ncomms1631), [DOI](https://doi.org/10.1038/ncomms1631), [arXiv](https://arxiv.org/abs/1103.4130).
- Tomamichel & Renner (2011), [DOI](https://doi.org/10.1103/PhysRevLett.106.110506), [arXiv](https://arxiv.org/abs/1009.2015).
- Separate alternative: Hayashi & Tsurumaru (2012), [DOI](https://doi.org/10.1088/1367-2630/14/9/093014), [publisher full text](https://iopscience.iop.org/article/10.1088/1367-2630/14/9/093014), [arXiv](https://arxiv.org/abs/1107.0589).


## Protocol assumption-to-input map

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


## Phase 12 — Finite-key theorem selection and literature review

**Status:** theorem selection and mathematical planning only. No production security module or certification is implemented.

### Selection and scope

Select Tomamichel, Lim, Gisin, and Renner (TLGR), *Tight finite-key analysis for quantum cryptography* (2012), Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4), as a candidate for a future, precisely specified ideal single-photon prepare-and-measure BB84 protocol. It is not applicable to current simulator outputs or the Phase 11 dataset.

The entropy formulation connects complementary-basis sampling to privacy amplification and makes sampling, leakage, and security budgets explicit. Its proof is composable and covers general attacks under its protocol/source assumptions. This is a planning fit only.

| Candidate | Method and assumptions | Reviewed theorem material | Project applicability |
|---|---|---|---|
| **TLGR 2012 (selected)** | Asymmetric prepare-and-measure BB84; ideal mutually unbiased qubit bases; X-basis key, Z-basis parameter sample; universal2 verification and privacy amplification; authenticated public channel. | Main Eq. (2); selected exact bound: Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4). Supporting: main Eq. (4), supplement Eq. (S2), Supplementary Note 2 Lemma 3 Eq. (S15), Theorem 1 correctness. | Good planning fit for explicit key/sample split. Required protocol and transcript are absent now. |
| **Hayashi & Tsurumaru 2012** | BB84 phase-error estimation by hypergeometric sampling and explicit privacy amplification; general coherent attacks under their source/detector assumptions. | Section 2 protocol; phase-error Eqs. (21), (27)–(28); exact Proposition 2 and Theorem 3. | Serious alternative if adopting their protocol. Equations are distinct and are not mixed with TLGR. |

The current engine uses symmetric fair basis choices, not TLGR’s asymmetric selection. It lacks session-level accepted X-key/Z-sample records, random sample/error transcript, reconciliation leakage, correctness hashing, privacy amplification, and authentication accounting. Its channel simulation is not a model of arbitrary Eve side information. Phase 11 records are synthetic benign-channel examples. QBER, Wilson intervals, empirical information, and ML predictions are not theorem inputs or security guarantees.

### Selected theorem expression

Using TLGR notation:

\[
\ell \le \max_{\substack{\varepsilon>0,\;\bar\varepsilon>0\\2\varepsilon+\bar\varepsilon\le\varepsilon_{\rm sec}}}
\left\lfloor n\left[q-h\!\left(Q_{\rm tol}+\mu(\varepsilon)\right)\right]
-2\log_2\!\frac{1}{2\bar\varepsilon}
-\operatorname{leak}_{\rm EC}
-\log_2\!\frac{2}{\varepsilon_{\rm cor}}\right\rfloor,
\quad
\mu(\varepsilon)=\sqrt{\frac{n+k}{nk}\,\frac{k+1}{k}\,\ln\frac{1}{\varepsilon}}.
\tag{TLGR Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4)}
\]

Definitions and domains:

- ℓ is the integer final key length; n>0 is the retained X-key length; k>0 is the Z sample length.
- q=−log₂(c) is the basis-overlap entropy; c=1/2, hence q=1, for ideal mutually unbiased qubit BB84. This does not automatically cover imperfect or multi-photon sources.
- Q_tol is the protocol’s accepted sample error threshold. It is not any arbitrary simulator QBER.
- μ is the finite-sampling margin. It applies to the paper’s random sampling without replacement, for 0<ε<1 and positive n,k; it is not a generic confidence interval.
- leak_EC is an upper bound, in bits, on public reconciliation leakage. It is not automatically the observed error count.
- ε_sec is the secrecy budget; ε, ε̄ are positive allocations with 2ε+ε̄≤ε_sec. ε_cor is the correctness bound, with 0<ε_cor<1.
- Logs are base two except natural log ln in μ. Floor rounds the permitted length down to an integer. The maximum chooses a feasible budget allocation, not a license to tune against evaluation data.
- h(x)=−x log₂x−(1−x)log₂(1−x) for 0≤x≤1/2 and h(x)=1 for x>1/2 under the paper’s truncated convention, with 0 log₂0=0. The argument is an error probability and must lie in [0,1]. If Q_tol+μ≥1, there is no useful positive key bound; abort/no-key rather than extrapolate.

### Mathematical chain and assumptions

**Parameter estimation.** Supplementary Note 2, Lemma 3, Eq. (S15), bounds complementary-basis error using a random sample without replacement. Q_tol+μ bounds the hypothetical phase error of key bits; it is not the observed overall bit QBER. The project’s Wilson interval cannot replace this bound without a matching protocol and proof.

**Smooth entropic uncertainty.** Main-text Eq. (4):

\[
H_{\min}^{\varepsilon'}(X|E)+H_{\max}^{\varepsilon'}(Z|Z')\ge n q.
\]

X is the key-basis string, Z the complementary-basis string, E Eve’s quantum system, Z′ the proof’s reference record, and q the basis complementarity. Smooth min-entropy describes remaining unpredictability to Eve after allowing a small distance ε′; smooth max-entropy describes complementary correlation/uncertainty. These are proof quantities, not simulator measurements. Foundational source: Tomamichel and Renner (2011).

**Privacy amplification.** Supplementary Eq. (S2) applies the quantum leftover hash lemma to a universal2 hash. Hashing to fewer bits removes residual predictability, provided the smooth min-entropy and security budget satisfy the theorem. The ε̄ logarithmic term in the selected equation is the theorem’s privacy-amplification cost. The hash seed is public; arbitrary deterministic truncation is not an equivalent proof step.

**Reconciliation leakage.** The parties reveal information to correct disagreements. The theorem subtracts a justified upper bound leak_EC for public reconciliation messages, including relevant syndromes. This project generates no such reconciliation transcript.

**Correctness.** TLGR Theorem 1 uses universal2 verification with tag length t_ver=ceil(log₂(1/ε_cor)); for distinct keys, the accepted mismatch probability is at most 2^(−t_ver)≤ε_cor. The selected key-length equation already contains its own verification cost; do not substitute a different tag or subtract an incompatible amount.

**Composition.** The paper states ε_total≤ε_sec+ε_cor for its secrecy and correctness definitions. Secrecy means the accepted key is close to uniform and independent of Eve/public transcript; correctness limits accepted disagreement. Authentication failure is not silently included and must be separately budgeted and composed.

**Authentication and abort.** An authenticated classical channel is assumed. Future design must state authentication scheme, resource assumptions, and failure probability. Abort if detections or samples are insufficient, threshold fails, protocol checks fail, leakage bound is missing, or no positive integer key is supported. Honest-channel abort probability (robustness) is separate from security.

### Decision

The theorem is selected only for future protocol planning and cannot certify current outputs. Current software does not satisfy its full protocol requirements, and Phase 11 benign synthetic records are not adversarial samples. No key length is computed. Theorems and equations from Hayashi–Tsurumaru are not combined with TLGR. Independent QKD/cryptography review is required before any implementation or security claim.

### Bibliography

- Marco Tomamichel, Charles Ci Wen Lim, Nicolas Gisin, Renato Renner, “Tight finite-key analysis for quantum cryptography,” *Nature Communications* 3, 634 (2012). DOI [10.1038/ncomms1631](https://doi.org/10.1038/ncomms1631). [Publisher full text](https://www.nature.com/articles/ncomms1631), [PDF](https://www.nature.com/articles/ncomms1631.pdf), [arXiv:1103.4130](https://arxiv.org/abs/1103.4130).
- Masahito Hayashi, Toyohiro Tsurumaru, “Concise and tight security analysis of the Bennett–Brassard 1984 protocol with finite key lengths,” *New Journal of Physics* 14, 093014 (2012). DOI [10.1088/1367-2630/14/9/093014](https://doi.org/10.1088/1367-2630/14/9/093014). [Publisher article](https://iopscience.iop.org/article/10.1088/1367-2630/14/9/093014), [arXiv:1107.0589](https://arxiv.org/abs/1107.0589).
- Marco Tomamichel, Renato Renner, “The uncertainty relation for smooth entropies,” *Physical Review Letters* 106, 110506 (2011). DOI [10.1103/PhysRevLett.106.110506](https://doi.org/10.1103/PhysRevLett.106.110506), [arXiv:1009.2015](https://arxiv.org/abs/1009.2015).
- Marco Tomamichel, Anthony Leverrier, “A largely self-contained and complete security proof for quantum key distribution,” *Quantum* 1, 14 (2017). DOI [10.22331/q-2017-07-14-14](https://doi.org/10.22331/q-2017-07-14-14), [publisher article](https://quantum-journal.org/papers/q-2017-07-14-14/), [arXiv:1506.08458](https://arxiv.org/abs/1506.08458). Explanatory proof context only; equations are not mixed into TLGR.
