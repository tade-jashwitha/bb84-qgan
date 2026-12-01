# Finite-key formula-to-code mapping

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

## Inputs

The JSON object requires `schema_version` (`"1.0"`), `theorem_id` (`TLGR-2012-Supplementary-Note-1-Theorem-2-Eqs-S3-S4`), non-empty `provenance`, `mode` (`synthetic_educational`), and `numerical_inputs`. Numerical fields are `n_raw_key_bits`, `k_parameter_sample_bits`, `sample_error_count`, `preparation_quality_q`, `q_tol`, `epsilon`, `epsilon_bar`, `epsilon_sec`, `epsilon_cor`, and `leak_ec_bits`. Missing numerical values yield `insufficient_inputs`; mathematical domain violations are rejected.

Optional `protocol_assumptions` accepts only named boolean or null declarations. False conditions yield `unsupported`; absent or null declarations yield `insufficient_evidence`; all true declarations yield `provisional_unreviewed`. None is physical validation. Real-session mode and unknown fields are rejected.

## Output and command line

```powershell
python -m from_scratch.finite_key_education demo
python -m from_scratch.finite_key_education assess .\synthetic-input.json --output .\assessment.json
```

Input may be one JSON object or a non-empty array of objects. Output is deterministic sorted JSON for a fixed input and runtime. Malformed or invalid values return a concise error and exit code 2. The demo declares assumptions true solely to demonstrate the output gate; its applicability remains provisional and uncertified. CLI paths are local file paths. The package writes no keys and makes no recommendation to accept a real session.

Every report contains theorem provenance, equation IDs, numeric components when available, allocation scope, assumption status, protocol abort status, and permanent `certified: false`, `expert_review_status: not_performed` boundaries. See the source schema and CLI for the exact versioned interface.
