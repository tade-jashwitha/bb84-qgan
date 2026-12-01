# Phase 14 — Conditional Finite-Key Mathematical Analysis

## Outcome and boundary

Phase 14 adds an offline, educational evaluator for one explicitly selected allocation in Tomamichel, Lim, Gisin, and Renner (TLGR), *Tight finite-key analysis for quantum cryptography*, Nature Communications 3, 634 (2012), DOI [10.1038/ncomms1631](https://doi.org/10.1038/ncomms1631). The primary source and its supplementary theorem were checked in the publisher article and full text containing the Supplementary Notes: [Nature article](https://www.nature.com/articles/ncomms1631), [arXiv full text](https://arxiv.org/pdf/1103.4130), [PMC mirror](https://pmc.ncbi.nlm.nih.gov/articles/PMC3274703/).

The selected result is Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4), for protocol `Φ[n,k,ℓ,Q_tol,ε_cor,leak_EC]`. This is a theorem-derived conditional arithmetic exercise. It is not production security certification, a real key acceptance rule, an implementation security proof, or an expert-reviewed validation. No independent QKD security expert review was performed. No real-session mode is supported.

The Phase 11 result is preserved as reported: direct observed QBER test MAE 0.00605 outperformed ridge regression 0.00704 and the NumPy MLP 0.04297; the constant prior was 0.08156. The dataset and evaluation protocol were not changed. Further quantum benchmarking is deferred because the reviewed work did not establish a distinct research question that would justify it.

## Selected theorem (the equations are not blended with another proof)

With base-2 logarithms except the natural logarithm `ln` in Eq. (S4), TLGR Theorem 2 states that the protocol is `ε_sec`-secret if

```text
ℓ ≤ max_{ε>0, ε̄>0, 2ε+ε̄≤ε_sec} floor[
      n(q − h(Q_tol + μ(ε)))
      − 2 log₂(1/(2 ε̄))
      − leak_EC
      − log₂(2/ε_cor)
    ]                                      (S3)

μ(ε) = sqrt( ((n+k)/(n k)) ((k+1)/k) ln(1/ε) )   (S4)
```

The engine evaluates one caller-supplied feasible `(ε, ε̄)` pair; it does not calculate the theorem’s maximum. Thus its floored value is one sufficient theorem bound at that allocation, not necessarily the largest allowable key length. A non-positive bound means this allocation provides no positive length. The implementation does not optimize allocations against observations.

| Symbol | Meaning and project connection |
|---|---|
| `n` | Number of sifted X-basis raw-key bits. Existing simulator records may contain QBER aggregates, but are not established as this protocol’s raw-key transcript. |
| `k` | Number of Z-basis parameter-estimation bits, all compared in this protocol. |
| `ℓ` | Maximum final key length allowed by the bound, in bits; the engine reports a conditional upper bound, not a generated key. |
| `Q_tol` | Protocol’s tolerated sample error rate. The protocol aborts if observed `λ` exceeds it. |
| `λ` | Observed Z-sample errors divided by `k`; it is the sample check, not an estimate substituted for the theorem’s `Q_tol+μ`. |
| `q` | Source preparation quality parameter in the paper. For ideal mutually unbiased qubit preparations `q=1`; this cannot be inferred from a QBER estimate. |
| `h(x)` | TLGR’s truncated binary entropy: `−x log₂x−(1−x)log₂(1−x)` when `0≤x≤1/2`; `1` for `x>1/2`. Endpoint convention `h(0)=0`. The paper’s branch matters when `Q_tol+μ>1/2`; it is not clamped to `1/2`. |
| `μ(ε)` | Finite-sample statistical correction from Eq. (S4), increasing as sample sizes shrink or `ε` decreases. |
| `ε` | Positive smoothing/statistical proof parameter, constrained with `ε̄` by `2ε+ε̄≤ε_sec`. |
| `ε̄` | Positive privacy-amplification failure contribution appearing in the leftover-hash term. |
| `ε_sec` | Overall secrecy budget used in the theorem’s allocation constraint. It is not itself a device property. |
| `ε_cor` | Correctness failure parameter for the protocol’s verification hash. |
| `leak_EC` | Upper bound on information revealed by information reconciliation, in bits, supplied by the protocol. |
| `floor` | Rounds a real-valued key-length expression down to an integer bit count. |

**Why the logarithms/domain are valid.** Require integer `n,k≥1`, `0≤sample_error_count≤k`, `q,Q_tol∈[0,1]`, `leak_EC≥0`, `ε,ε̄,ε_sec,ε_cor∈(0,1)`, and `2ε+ε̄≤ε_sec`. Eq. (S4) then has nonnegative radicand and `ln(1/ε)>0`. Entropy is defined by the theorem’s upper branch for every `Q_tol+μ>1/2`, including values above 1. IEEE-754 numeric evaluation is limited to `n+k≤2^53`; larger values are rejected rather than silently losing integer precision. The formula’s real value is evaluated in double precision, so a result very near an integer boundary may be numerically sensitive; this educational tool does not provide interval-certified rounding.

The final key-length inequality is the theorem’s conclusion, not a formula authorizing output of a key. Each term has a separate role: `n(q−h(...))` is the entropy contribution after finite-size phase-error allowance; `−2log₂(1/(2ε̄))` is the privacy-amplification sacrifice; `−leak_EC` accounts for reconciliation leakage; `−log₂(2/ε_cor)` accommodates correctness verification. Privacy amplification uses a random universal-2 hash; information reconciliation leakage must actually be bounded; and correctness verification uses a random universal-2 hash with tag length `ceil(log₂(1/ε_cor))` in the protocol description. These are protocol requirements, not enforced cryptographic operations in this repository.

## Assumptions and applicability

The theorem concerns the paper’s prepare-and-measure protocol, or the stated supported entanglement-based realization, with qubit source/preparation characterization `q`; Alice and Bob use its asymmetric X/Z basis selection; sifting waits for at least `n` valid X matches and `k` valid Z matches; the X raw-key bits are randomly selected; and the `k` Z bits are compared for parameter estimation. The proof uses basis-independent Bob detection probability and allows Bob’s X measurements to be postponed until after parameter estimation with the same statistics (the paper discusses a memoryless measurement-device model). It considers general attacks within those source and measurement premises.

The protocol aborts for insufficient counts, sample error `λ>Q_tol`, or failed correctness verification. It performs information reconciliation with bounded public leakage and universal-2 correctness verification, then privacy amplification by universal-2 hashing. An authenticated classical channel is required. Authentication failure is not included in Eqs. (S3)–(S4); a real composable system must separately budget and compose it.

**Current project gap:** Phase 11 records are a defensive synthetic prediction dataset, not a transcript from the specified BB84 protocol. Existing QBER estimates, Wilson intervals, empirical information measurements, and learned predictions do not supply raw `n,k` protocol observations, source quality `q`, valid basis probabilities, basis-independent detection evidence, delayed-measurement equivalence, bounded reconciliation leakage, or actual universal-2 processing. In particular, weak coherent pulse implementations require source tagging/decoy analysis not supplied by this theorem instantiation. A list of boolean assertions cannot verify physical assumptions. The evaluator therefore sets `certified=false`, reports all-true declarations as `provisional_unreviewed`, and does not consume Phase 13 outputs automatically.

## Software and validation

Implementation is isolated in `from_scratch/finite_key_education/`: immutable input schema, formula evaluator, offline JSON CLI, and an explicit fixed synthetic demo. It has no frontend and does not import neural, quantum, or classical-ML packages. See [mathematics](FINITE_KEY_IMPLEMENTATION_MATHEMATICS.md), [formula mapping and schema](FINITE_KEY_FORMULA_TO_CODE_MAPPING.md), and [limitations](FINITE_KEY_LIMITATIONS.md).

No erratum was located in the publisher/PMC records searched during review; this reports the search result and does not prove that no correction exists elsewhere. The supplementary PDF endpoint was not directly accessible from the publisher during review; the matching supplementary equations were read in the paper’s full text at arXiv. No fabricated publication fixture or expert validation is claimed.
