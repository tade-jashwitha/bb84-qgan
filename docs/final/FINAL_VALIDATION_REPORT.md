# Final validation report

The Phase 16 results below are historical source-branch validation. The release-candidate results at the end were rerun in the isolated snapshot-review worktree after excluding publication materials and correcting documentation; counts are not reused from the source branch.

## Phase 16 reruns

| Check | Command | Result |
|---|---|---|
| Original repository regression | `python -m unittest discover -s tests -p 'test_*.py' -q` from original checkout | 217 passed; 0 failed |
| Preserved Phase 9 regression | `python -m unittest discover -s tests/from_scratch -p 'test_*.py' -q` in preserved worktree | 139 passed |
| Phase 11 | `python -m unittest tests.from_scratch.test_phase11_defensive -q` | 10 passed |
| Phase 13 | `python -m unittest tests.from_scratch.test_phase13_defensive_assessment -q` | 19 passed |
| Phase 14 | `python -m unittest tests.from_scratch.test_phase14_finite_key_education -q` | 7 passed |
| Phase 15 | `python -m unittest frontend.tests.test_frontend_adapters frontend.tests.test_app_smoke -q` | 8 passed |
| Python syntax compilation | `python -m compileall -q from_scratch frontend` | Passed |

Focused phase suites are reported separately from the preserved Phase 9 suite; do not add them as if included in its discovery root. Regression counts are software evidence, not scientific replication.

Final separate totals: **217 + 139 + 10 + 19 + 7 + 8 = 400 passing tests**. The original suite was also repeated once from the research worktree (217 passed) as an extra check; that duplicate execution is excluded from the total.

## Demonstrations

All commands below completed with exit code 0 in the Phase 16 worktree on Python 3.11.9 and installed NumPy 2.4.6. They use seeded or fixed synthetic examples and did not train or overwrite historical research models:

```powershell
python -m from_scratch.demo
python -m from_scratch.demo_phase4
python -m from_scratch classical-demo
python -m from_scratch quantum-demo
python -m from_scratch training-demo
python -m from_scratch demo --seed 2026 --precision float64
python -m from_scratch verify
python -m from_scratch.defensive_assessment demo
python -m from_scratch.finite_key_education demo
```

The first eight are mathematical/synthetic examples; the finite-key CLI's output is explicitly educational and uncertified. `verify` repeats a fixed pipeline and checks a disposable model plus optimizer-state round trip.

## Integrity and dependencies

`frontend.adapters.core.verify_artifacts()` returned 15 expected frozen entries and 15 matches. It confirmed the Phase 11 dataset digest equals its manifest digest and its baseline Git blob equals the start-commit blob. It is read-only. Main checkout pre-existing modifications were preserved; the Phase 9 worktree was clean at the expected commit.

The production from-scratch boundary is Python + NumPy. Local environment package discovery also found research/reference packages (Torch, PennyLane, Qiskit, SciPy, scikit-learn), so presence in this machine is not evidence they are production dependencies. `frontend/requirements.txt` isolates Streamlit/Matplotlib. The Phase 9 NumPy-only audit and Phase 14 standard-library dependency checks are cited rather than reconstructed by package-presence inspection.

## Frontend and end-to-end

Phase 15 AppTest covered rendering/navigation and selected button/form interactions for all 11 pages; the fixed adapters call actual backends and read the Phase 11 records/results. Prior loopback startup/health checks returned HTTP 200. No actual browser or screenshot viewport review was available for Phase 16. Consequently layout, contrast, chart clipping and overflow are not visually accepted; manual checks are required before a live faculty presentation.

## Numerical claims

Framework parity summaries and exact fixture/error/tolerance values are maintained in [Phase 9 validation](../from_scratch/VALIDATION_RESULTS.md), which distinguishes deterministic numerical parity from aggregate stochastic parity and forward parity from gradient/update verification. No single aggregate “accuracy” number is asserted. Research results and limitations are in the evidence inventory.


## Exact master snapshot release-candidate validation

Candidate worktree: `bb84-qgan-snapshot-review`, based on master `57195923da0ef547e50146541ebdf5a0223eeba9` (308 tracked paths). It excludes the proposed manuscript, its six PDF/SVG figures, and the publication README; `publication/make_figures.py` remains as source. This is a local candidate, not a commit or publication.

| Check | Actual result |
|---|---:|
| Original regression suite | 217 passed, 0 failed |
| From-scratch suite | 183 passed, 0 failed (includes 8 quantile tests) |
| Frontend suite | 8 passed, 0 failed |
| Unique regression tests | 408 passed, 0 failed; quantile tests not double-counted |
| Isolated quantile reference suite | 8 passed (subset of the 183) |
| Mathematical/synthetic demonstrations | 9/9 exit code 0 |
| Frozen artifacts | 15/15 matched |
| Phase 11 dataset digest | `bc87d99433362ae83d2ad8494725b02562ae8be81596f63e465cf67e1aef23b7`; manifest match |
| Baseline-results Git blob | `69f2f8ee1d432a821895ff5aeab5d3ac13e940c5`; start-commit match |
| Syntax compilation | `compileall` passed for `src`, `from_scratch`, `frontend` |
| Dependency boundary | 2/2 tests passed |
| Frontend startup | Streamlit health endpoint HTTP 200 |
| Git whitespace | staged diff check passed after the four trailing-space corrections |

The frozen artifact verifier and Phase 11 tests ran after manuscript/figure exclusion; these materials are not inputs to those checks. Any further change to the candidate tree requires revalidation. Publication rights remain unconfirmed, so this report does not authorize a commit or push.
