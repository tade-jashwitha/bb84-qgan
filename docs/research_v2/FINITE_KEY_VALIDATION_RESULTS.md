# Phase 14 validation results

The formula was checked against TLGR (2012), Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4), in the article/full text cited by the [Phase 14 report](PHASE_14_REPORT.md). No numerical fixture is claimed to come from the publication. The implementation’s reference comparison is an algebraic identity and a separately evaluated formula expression in tests, not expert validation or a published benchmark.

## Fixed synthetic demonstration

Command:

```powershell
python -m from_scratch.finite_key_education demo
```

Synthetic values: `n=1,000,000`, `k=100,000`, 2,000 sample errors (`λ=0.02`), `q=1`, `Q_tol=0.03`, `ε=10⁻⁸`, `ε̄=10⁻⁸`, `ε_sec=10⁻⁶`, `ε_cor=10⁻¹⁰`, and `leak_EC=150,000` bits. Result: `μ≈0.0142347994`; `h(Q_tol+μ)≈0.261382528`; real expression `≈588532.1023`; floor `588532` bits for that chosen allocation. Sample check passes. The report still says `provisional_unreviewed`, `certified=false`, and expert review `not_performed`. It is illustrative arithmetic, not a result for the project simulator or any communication system.

## Tests

`python -m unittest tests.from_scratch.test_phase14_finite_key_education -v`: **7 passed**. Covers entropy endpoints and upper branch, invalid entropy domain, deterministic formula evaluation, independently restated μ identity and floor consistency, sample abort, assumption gates, missing inputs, schema/mode guards, evaluator type separation, invalid numeric domains, small-sample arithmetic, large-integer precision rejection, very small epsilon stability, deterministic CLI output, and local JSON output. Limitations: no published numeric fixture exists in this test suite; no directed-rounding reference is implemented.

Regression commands and results:

| Suite | Command | Result |
|---|---|---:|
| Original checkout | `python -m unittest discover -s tests -p 'test_*.py' -q` | 217 passed |
| Preserved Phase 9 worktree | `python -m unittest discover -s tests/from_scratch -p 'test_*.py' -q` | 139 passed |
| Phase 11 focused | `python -m unittest tests.from_scratch.test_phase11_defensive -q` | 10 passed |
| Phase 13 focused | `python -m unittest tests.from_scratch.test_phase13_defensive_assessment -q` | 19 passed |
| Phase 14 focused | `python -m unittest tests.from_scratch.test_phase14_finite_key_education -q` | 7 passed |

The 217, 139, 10, and 19 suites match the user-supplied Phase 13 baseline and were run separately; focused counts are not represented as part of the other suite totals. The 15 frozen original artifact SHA-256 values matched (15/15). The Phase 11 JSONL SHA-256 matched manifest `bc87d99433362ae83d2ad8494725b02562ae8be81596f63e465cf67e1aef23b7`. The Phase 11 baseline-results file SHA-1 Git blob ID still matches the starting commit (`69f2f8ee1d432a821895ff5aeab5d3ac13e940c5`).

An import guard allowed only Python standard-library imports while executing the demo; it completed and emitted the expected provisional, uncertified report. The evaluator adds no NumPy, PyTorch, PennyLane, Qiskit, SciPy, or scikit-learn dependency. Test results do not establish theorem applicability, source/device compliance, cryptographic correctness, or expert review.
