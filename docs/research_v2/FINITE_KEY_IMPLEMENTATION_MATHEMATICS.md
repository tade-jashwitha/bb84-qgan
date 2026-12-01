# Finite-key implementation mathematics

## Source and theorem

Tomamichel, Marco; Lim, Charles Ci Wen; Gisin, Nicolas; Renner, Renato (2012), “Tight finite-key analysis for quantum cryptography,” *Nature Communications* 3, 634, published January 17, 2012, DOI [10.1038/ncomms1631](https://doi.org/10.1038/ncomms1631). See [publisher article](https://www.nature.com/articles/ncomms1631), [arXiv full text with supplementary notes](https://arxiv.org/pdf/1103.4130), and [PMC record](https://pmc.ncbi.nlm.nih.gov/articles/PMC3274703/). The selected result is Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4). This is one theorem and one protocol; no equation has been imported from a different proof.

## Equations and every symbol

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

## Mathematical domains and numerical convention

Require `n,k≥1` integers; `0≤errors≤k`; `q,Q_tol∈[0,1]`; `leak_EC≥0`; and `ε,ε̄,ε_sec,ε_cor∈(0,1)`, with `2ε+ε̄≤ε_sec`. `ln(1/ε)>0`. The code rejects invalid values rather than repairing them. It also rejects `n+k>2^53` because Python double arithmetic no longer exactly represents all integers above that scale. The entropy branch is applied as published for `Q_tol+μ>1/2`, including arguments above one.

The two hash-related terms have different functions. `−2log₂(1/(2ε̄))` is the privacy-amplification sacrifice in this theorem. `−log₂(2/ε_cor)` accounts for correctness verification. Information reconciliation leakage is separately subtracted. An authenticated classical channel is assumed by the protocol; its authentication failure is outside this displayed formula and must be separately composed in any real security proof.

Phase 12’s guide described entropy inputs above one as invalid; the actual TLGR definition has the upper branch `h(x)=1` for all `x>1/2`. Phase 14 follows the theorem, and notes that this can make the bound non-positive.

The repository does not implement reconciliation, universal-2 hashing, authentication, quantum measurement, or secrecy-distance computation. See [protocol map](FINITE_KEY_PROTOCOL_ASSUMPTIONS.md) and [limitations](FINITE_KEY_LIMITATIONS.md).
