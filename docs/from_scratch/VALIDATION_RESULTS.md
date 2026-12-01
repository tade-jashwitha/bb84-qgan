# Final validation results

## Test executions

The two suites have separate discovery roots and are reported separately; their counts are not added together as a unique-test total.

| Suite | Discovery/execution command | Discovered/executed | Passed | Failed | Errors | Skipped |
|---|---|---:|---:|---:|---:|---:|
| Original repository tests | `python -m unittest discover -s tests -p "test_*.py" -q` | 217 | 217 | 0 | 0 | 0 |
| From-scratch Phase 1–9 tests | `python -m unittest discover -s tests/from_scratch -p "test_*.py" -q` | 139 | 139 | 0 | 0 | 0 |

The Phase 8 baseline of 136 from-scratch tests consisted of 114 Phase 1–6 tests, 6 Phase 7A plain-function checks exposed through `test_phase7a_discovery.py`, 9 Phase 7B reference/integration tests, and 7 Phase 8 tests. Phase 9 adds one SciPy reference test for the project-owned special functions and two static dependency-audit guards, for a final total of 139. Each test is discovered once. The original 217-test suite is a separate top-level test set.

Final Phase 9 commands and outcomes:

```powershell
python -m unittest discover -s tests -p "test_*.py" -q
python -m unittest discover -s tests/from_scratch -p "test_*.py" -q
```

The original suite completed `Ran 217 tests in 144.626s — OK`. The complete Phase 1–9 from-scratch suite completed `Ran 139 tests in 49.986s — OK`. Both reported zero failures/errors/skips. The Phase 8 baseline was 136 tests; Phase 9 adds one project-owned special-function reference test and two static dependency-audit tests. Earlier runtimes vary by environment load and are not substituted for these final runs.

## Environments and dependency checks

- Reference/regression Python: Python `3.11.9`, NumPy `2.4.6`, PyTorch `2.5.1+cu121`, PennyLane `0.45.1`, Qiskit `2.6.0`, Qiskit Aer `0.18.0`, SciPy `1.17.1`, scikit-learn `1.9.1`.
- Independent environment: fresh Python 3.11 virtual environment with NumPy `2.4.6`; Torch, TensorFlow/Keras, JAX, Qiskit/Aer, PennyLane/Lightning, SciPy, scikit-learn and Autograd were absent. All 56 importable production modules loaded. Eleven CLI/standalone math commands passed: CLI help; integrated float64 demo; quantum, classical and training demos; repeatability/checkpoint verify; default integrated demo; and standalone Phase 3, 4, 5 and 6 demos. Safe `checkpoint-inspect` was also checked against a temporary synthetic NumPy checkpoint. All temporary state was removed.
- Production package import scan: only Python standard library and NumPy imports are present. No dynamic import, `eval`, or `exec` framework fallback was found. The `tools/from_scratch/inspect_reference_checkpoints.py` utility explicitly imports Torch only when invoked and loads with `weights_only=True`.

## Consolidated deterministic parity evidence

These rows retain each report's original precision, fixture, tolerance and reference. Errors across different dtypes or test cases must not be compared as though they were one benchmark. Maximum relative errors omit near-zero denominators where the cited report specifies a cutoff.

Phase 4's historical normal-CDF/Student-t CDF figures were measured before Phase 9 removed the standard-library `erfc`/`lgamma` calls. The Phase 9 rows below are the final source's remeasured errors and supersede those two historical values; no historical report was rewritten.

| Component | Reference and configuration | Precision | Maximum absolute error | Maximum relative error | RMSE | Tolerance | Status / limitation |
|---|---|---:|---:|---:|---:|---:|---|
| Single-gate statevectors | Qiskit; tested gate inputs | complex128 | `2.80e-17` | — | — | `1e-10` | Passed |
| Random gate sequences | Qiskit; 12 randomized sequences, 10 layers each | complex128 | `2.29e-16` | — | — | `1e-10` | Passed |
| Measurement probabilities for those sequences | Qiskit | float64 | `2.78e-16` | — | — | `1e-10` | Passed |
| Reduced density matrices | Qiskit partial trace fixtures | complex128 | `1.39e-17` | — | — | `1e-10` | Passed |
| PennyLane rotation/entangling sequence | Fixed circuit sequence | complex128 | `0` | — | — | `1e-10` | Passed for this sequence |
| Depolarizing density channel | Qiskit/Aer; p `{0,.02,.23,1}` and tested states | complex128 | `1.33e-15` | — | — | `1e-10` | Passed |
| Amplitude damping | Qiskit/Aer; gamma `{0,.17,.62,1}` | complex128 | `8.88e-16` | — | — | `1e-10` | Passed |
| Phase damping | Qiskit/Aer; lambda `{0,.13,.71,1}` | complex128 | `1.44e-15` | — | — | `1e-10` | Passed |
| Thermal relaxation | Aer SuperOp; T2/T1 `{.45,1,1.4,2}`, populations and zero-time cases | complex128 | `8.88e-16` density; `1.33e-15` SuperOp | — | — | `1e-10` | Passed under source model assumptions |
| Combined depolarizing→amplitude→phase | Qiskit/Aer channel composition | complex128 | `2.22e-15` | — | — | `1e-10` | Passed; original approximate QBER expression retained |
| Analytical noise QBER equations | Original equations | float64 | `2.08e-17` | — | — | `1e-10` | Passed |
| Deterministic BB84 states/probe matrices | Qiskit fixed inputs | complex128 | `0` | — | — | exact for fixed case | Passed; fixed sifting/QBER exact |
| Wilson interval/frozen feasibility | Original reference across both datasets (3,456 records) | float64 | `2.78e-17` max over all four fields | — | — | `1e-10` | Passed; all 3,456 feasibility labels exactly match; all 2,304 v2 perturbation labels recomputed |
| Normal CDF / inverse quantile (Phase 9 implementation) | SciPy fixtures | float64 | `1.67e-16` / `1.78e-15` | — | — | CDF `2e-15`, quantile `2e-12` | Passed with project-owned gamma-Q/erfc |
| Log-gamma / regularized gamma Q | SciPy special-function fixtures | float64 | `1.78e-15` / `3.61e-15` | — | — | `3e-14` | Passed |
| Student-t CDF / quantile (Phase 9 implementation) | SciPy fixtures | float64 | `3.33e-15` / `4.01e-13` | — | — | CDF `2e-12`, quantile `2e-10` | Passed with project-owned log-gamma |
| Feature normalization | Torch reference, compared float32 outputs | float32 | inverse round-trip `1.86e-9` z-score; `9.31e-10` min-max | — | — | `1e-7` in relevant phase checks | Passed |
| Paired sampler probabilities | Torch/reference fixture | float64 | `2.78e-17` | — | — | `1e-12` | Passed |
| Paired t p-value | SciPy benchmark fixture | float64 | `~7.2e-16` | — | — | source parity fixture | Passed |
| Classical generator forward | Torch, checkpoint-mapped fixed batch | float32 | `1.1921e-6` | `3.1564e-4` for `|ref|>1e-6` | `1.3285e-7` | phase tests | Passed; accumulation/casting differences |
| Discriminator forward | Torch, every layer/logit | float32 | `1.1921e-7` | `9.8275e-6` for `|ref|>1e-6` | `2.2733e-8` | phase tests | Passed |
| QGAN quantum state | PennyLane NumPy, global-phase aligned | complex128 | `1.2413e-16` | `1.9953e-16` | `5.5957e-17` | `1e-7` state/probability; state is complex128 | Passed; source model weights originated float32 |
| QGAN probabilities | PennyLane float64 vs manual float32 output | mixed float32/float64 | `2.6584e-8` | `5.2498e-8` | `8.5097e-9` | `1e-7` | Passed; dtypes intentionally differ |
| QGAN readout/policy | Torch source path, fixed checkpoint batch | float32 | max stage error `1.1921e-7` (readout logits); final policy `5.9605e-8` | max stage `1.1224e-6` | final policy `1.5856e-8` | `1e-6` | Passed; full stage values in Phase 6 table |
| cGAN parameter VJPs | Torch autograd, fixed input/masks | float64 | `1.71e-15` | `2.21e-13` | `3.67e-16` | `2e-9` | Passed |
| cGAN input VJP | Torch autograd | float64 | `8.33e-17` | `7.65e-14` | `3.22e-17` | `2e-9` | Passed |
| Discriminator parameter VJPs | Torch autograd, all layers | float64 | `4.44e-16` | `1.46e-14` | `1.32e-16` | `1e-10` | Passed |
| Spectral-normalization VJP | Actual Torch parametrization, detached vectors | float64 | `2.22e-16` | `1.94e-16` | `9.06e-17` | `1e-10` | Passed |
| Quantum rotation parameter shifts | PennyLane, entangled / CNOT-free | float64 | `2.78e-16` / `1.11e-16` | `4.81e-14` / `1.13e-13` | `1.16e-16` / `5.59e-17` | `2e-8` | Passed for supported circuit |
| Hybrid QGAN parameter gradients | PennyLane, entangled / CNOT-free | float64 | `2.22e-16` / `5.55e-17` | `1.02e-13` / `4.70e-13` | `3.46e-17` / `1.13e-17` | `rtol=8e-7, atol=8e-8` end-to-end | Passed; readout originates float32 |
| Hybrid QGAN input gradients | PennyLane, entangled / CNOT-free | float64 | `8.88e-15` / `8.88e-16` | `5.39e-15` / `2.28e-15` | `3.99e-15` / `5.62e-16` | `rtol=8e-7, atol=8e-8` | Passed |
| BCE / MSE gradients | Torch and centered finite differences | float64 | `1.39e-17` / `0` | `1.67e-16` / `0` | `6.94e-18` / `0` | Phase 7B Torch checks | Passed |
| Adam updates | Torch non-AMSGrad; six updates | float64 | `0` | `0` | `0` | `2e-14` | Passed for matched hyperparameters |
| Phase 8 checkpoint round-trip | NumPy model and Adam state | config dtype | exact arrays/state equality | exact | exact | exact | Passed; tests new format only, not Torch optimizer import |

## Statistical parity is not deterministic parity

The existing BB84 stochastic comparison fixes one scenario (PIR `alpha=0.8`, `beta=0.5`) and uses eight independent seeds, 1,800 transmitted pulses per seed per engine: 14,400 each. Manual: QBER `0.20561394` on 7,232 sifted bits; reference: `0.19585349` on 7,235 sifted bits; absolute gap `0.00976045`, within the predeclared four-standard-error pooled-binomial criterion. Sifting efficiencies are `0.50222222` and `0.50243056`; absolute gap `0.00020833`, within the corresponding binomial criterion. It compares aggregate rates, not RNG streams or bit strings. Noise-placement scenario at `p=0.2` passed its predeclared `0.02` sampled-QBER tolerance.

For the 100,000-draw weighted-sampling fixture `[0.1,0.2,0.7]`, observed frequencies were `[0.09948,0.20092,0.69960]`, maximum absolute deviation `0.00092`, within five binomial standard deviations. The Phase 4 sensitivity calculation shifted frozen v2 QBER by the observed Phase 3 gap in each direction: 347 labels changed for the positive shift, 296 for negative. This is a fixed sensitivity scenario, not an estimate that the actual dataset or scientific conclusion changes. Identical `(k,n,budget)` inputs reproduce all Wilson fields and feasibility labels exactly.

## Checkpoint provenance

The physical QGAN epoch-8 checkpoint SHA-256 is `f4374ea1e05f4218ce5a48712d7a439ae3a51b6181904afaf027b1199a6155c9`, matching the frozen CPU benchmark metadata. The separate checkpoint selection JSON references a different absent `qgan_v5_full_50epochs_seed42` file/hash. V4 epoch-10 warm-start and trained no-entanglement checkpoint are unavailable. Available `.pt` files contain Torch optimizer-state dictionaries. Their parameter naming/state migration into NumPy Adam was not validated. No checkpoint was changed or substituted.

## Artifact integrity

The before-Phase-9 and after-Phase-9 SHA-256 comparisons cover the 15 files listed in [PHASE_1_REPORT.md](PHASE_1_REPORT.md): two available checkpoints and 13 datasets/results/evaluation JSON/CSV files. Phase 8's pre-Phase-9 verification and Phase 9's final post-change verification both match `15/15`; the latter was run against every manifest path/hash. Paper and original-main user-edit files are not in those 15 frozen experimental artifacts.
