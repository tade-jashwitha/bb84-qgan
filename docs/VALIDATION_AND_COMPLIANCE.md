# Validation And Compliance

This consolidated reference replaces multiple development-era documents. Original local copies are preserved in the organization worktree but are not included as separate public files.


## Final validation report

The Phase 16 results below are historical source-branch validation. The release-candidate results at the end were rerun in the isolated snapshot-review worktree after excluding publication materials and correcting documentation; counts are not reused from the source branch.

### Phase 16 reruns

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

### Demonstrations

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

### Integrity and dependencies

`frontend.adapters.core.verify_artifacts()` returned 15 expected frozen entries and 15 matches. It confirmed the Phase 11 dataset digest equals its manifest digest and its baseline Git blob equals the start-commit blob. It is read-only. Main checkout pre-existing modifications were preserved; the Phase 9 worktree was clean at the expected commit.

The production from-scratch boundary is Python + NumPy. Local environment package discovery also found research/reference packages (Torch, PennyLane, Qiskit, SciPy, scikit-learn), so presence in this machine is not evidence they are production dependencies. `frontend/requirements.txt` isolates Streamlit/Matplotlib. The Phase 9 NumPy-only audit and Phase 14 standard-library dependency checks are cited rather than reconstructed by package-presence inspection.

### Frontend and end-to-end

Phase 15 AppTest covered rendering/navigation and selected button/form interactions for all 11 pages; the fixed adapters call actual backends and read the Phase 11 records/results. Prior loopback startup/health checks returned HTTP 200. No actual browser or screenshot viewport review was available for Phase 16. Consequently layout, contrast, chart clipping and overflow are not visually accepted; manual checks are required before a live faculty presentation.

### Numerical claims

Framework parity summaries and exact fixture/error/tolerance values are maintained in [Phase 9 validation](VALIDATION_AND_COMPLIANCE.md), which distinguishes deterministic numerical parity from aggregate stochastic parity and forward parity from gradient/update verification. No single aggregate “accuracy” number is asserted. Research results and limitations are in the evidence inventory.


### Exact master snapshot release-candidate validation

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


## Frontend visual validation

### Phase 16 result

No actual browser automation or screenshot capture tool was available in this environment. Therefore desktop, laptop, tablet and mobile visual acceptance remains **not performed**. Streamlit AppTest previously exercised app startup, page navigation/rendering, and selected interactions, and the local server health/root endpoints returned HTTP 200; neither is visual QA. No screenshots are included or implied.

The frontend has 11 pages (inventory and data boundaries: [Phase 15 report](DEVELOPMENT_HISTORY.md)). The UI uses Streamlit responsive primitives and Matplotlib for the Bloch sphere. Their rendered appearance still needs human review at actual viewport widths.

### Manual browser checklist

Before a faculty presentation, run `python -m pip install -r frontend/requirements.txt`, then from `frontend/` launch `python -m streamlit run app.py --server.address 127.0.0.1`. Use a current desktop browser; capture the browser name/version and viewport dimensions. Inspect all 11 navigation entries.

- Desktop 1440×900, laptop 1366×768, tablet 768×1024, mobile 390×844 (or record actual tested dimensions).
- Check no horizontal overflow, clipped code/math, overlapping columns, cropped charts, unreadable legends, and scroll traps.
- Verify headings/body/axis/tick/footer contrast in light/dark OS/browser settings and 100%, 125%, 200% zoom.
- Inspect gates/states complex numbers and Bloch sphere; noise/BB84 chart; statistics plots; GAN architecture diagram; training gradient chart; Phase 11 partition/baseline charts; assessment validation/errors; finite-key equations and permanent uncertified notice; validation hashes and caveats.
- Exercise valid and invalid numeric controls, zero/negative/out-of-range counts, submit/clear states, missing-result display where possible, and error/empty states.
- Confirm all security limitation text remains visible and no UI suggests key generation, certification, attack optimization, or hardware connection.
- Save screenshots for overview, one math page, benchmark, assessment and finite-key page; record date, browser, viewport and pass/fail notes.

Until this checklist is performed, do not describe the interface as visually validated or presentation-ready.


## Final validation results

### Test executions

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

### Environments and dependency checks

- Reference/regression Python: Python `3.11.9`, NumPy `2.4.6`, PyTorch `2.5.1+cu121`, PennyLane `0.45.1`, Qiskit `2.6.0`, Qiskit Aer `0.18.0`, SciPy `1.17.1`, scikit-learn `1.9.1`.
- Independent environment: fresh Python 3.11 virtual environment with NumPy `2.4.6`; Torch, TensorFlow/Keras, JAX, Qiskit/Aer, PennyLane/Lightning, SciPy, scikit-learn and Autograd were absent. All 56 importable production modules loaded. Eleven CLI/standalone math commands passed: CLI help; integrated float64 demo; quantum, classical and training demos; repeatability/checkpoint verify; default integrated demo; and standalone Phase 3, 4, 5 and 6 demos. Safe `checkpoint-inspect` was also checked against a temporary synthetic NumPy checkpoint. All temporary state was removed.
- Production package import scan: only Python standard library and NumPy imports are present. No dynamic import, `eval`, or `exec` framework fallback was found. The `tools/from_scratch/inspect_reference_checkpoints.py` utility explicitly imports Torch only when invoked and loads with `weights_only=True`.

### Consolidated deterministic parity evidence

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

### Statistical parity is not deterministic parity

The existing BB84 stochastic comparison fixes one scenario (PIR `alpha=0.8`, `beta=0.5`) and uses eight independent seeds, 1,800 transmitted pulses per seed per engine: 14,400 each. Manual: QBER `0.20561394` on 7,232 sifted bits; reference: `0.19585349` on 7,235 sifted bits; absolute gap `0.00976045`, within the predeclared four-standard-error pooled-binomial criterion. Sifting efficiencies are `0.50222222` and `0.50243056`; absolute gap `0.00020833`, within the corresponding binomial criterion. It compares aggregate rates, not RNG streams or bit strings. Noise-placement scenario at `p=0.2` passed its predeclared `0.02` sampled-QBER tolerance.

For the 100,000-draw weighted-sampling fixture `[0.1,0.2,0.7]`, observed frequencies were `[0.09948,0.20092,0.69960]`, maximum absolute deviation `0.00092`, within five binomial standard deviations. The Phase 4 sensitivity calculation shifted frozen v2 QBER by the observed Phase 3 gap in each direction: 347 labels changed for the positive shift, 296 for negative. This is a fixed sensitivity scenario, not an estimate that the actual dataset or scientific conclusion changes. Identical `(k,n,budget)` inputs reproduce all Wilson fields and feasibility labels exactly.

### Checkpoint provenance

The physical QGAN epoch-8 checkpoint SHA-256 is `f4374ea1e05f4218ce5a48712d7a439ae3a51b6181904afaf027b1199a6155c9`, matching the frozen CPU benchmark metadata. The separate checkpoint selection JSON references a different absent `qgan_v5_full_50epochs_seed42` file/hash. V4 epoch-10 warm-start and trained no-entanglement checkpoint are unavailable. Available `.pt` files contain Torch optimizer-state dictionaries. Their parameter naming/state migration into NumPy Adam was not validated. No checkpoint was changed or substituted.

### Artifact integrity

The before-Phase-9 and after-Phase-9 SHA-256 comparisons cover the 15 files listed in [PHASE_1_REPORT.md](DEVELOPMENT_HISTORY.md): two available checkpoints and 13 datasets/results/evaluation JSON/CSV files. Phase 8's pre-Phase-9 verification and Phase 9's final post-change verification both match `15/15`; the latter was run against every manifest path/hash. Paper and original-main user-edit files are not in those 15 frozen experimental artifacts.


## Built-In and External Function Inventory (`from_scratch/` and `frontend/`)

This inventory records the AST scan of **71** `from_scratch/` files and **17** `frontend/` non-test files at audit commit `4bffe1282a4042c9f6dde7d3e86feb4fd204bac1`; the verified quantile correction at `c37d65b` adds one `from_scratch/` module. Current totals are 72 core files and 46 NumPy-importing core files. The correction delta is recorded below.

---

### Classification Taxonomy

- **Category A — Elementary Python Operations:** Python built-ins (`abs`, `sum`, `min`, `max`, `len`, `round`, `sorted`, `enumerate`, `zip`, `map`, `isinstance`, `all`, `any`, `set`, `dict`, `list`, `tuple`, `range`, `int`, `float`, `complex`, `bool`, `str`) and scalar standard-library `math` / `itertools` primitives (`math.sqrt`, `math.sin`, `math.cos`, `math.exp`, `math.expm1`, `math.log`, `math.log1p`, `math.log2`, `math.floor`, `math.isfinite`, `math.isinf`, `math.isnan`, `math.isclose`, `itertools.permutations`, `itertools.product`).
- **Category B — Elementary NumPy Operations:** Array constructors (`np.array`, `np.asarray`, `np.zeros`, `np.ones`, `np.empty`, `np.full`, `np.eye`, `np.diag`, `np.arange`, `np.linspace`, `*_like`), array structural/manipulation ops (`np.concatenate`, `np.column_stack`, `np.stack`, `np.repeat`, `np.expand_dims`, `np.ix_`, `np.put_along_axis`, `np.where`, `np.clip`, `.reshape()`, `.astype()`, `.copy()`, `.T`, `.conj()`), elementary math/ufuncs (`np.abs`, `np.sqrt`, `np.exp`, `np.log`, `np.log1p`, `np.log2`, `np.sin`, `np.cos`, `np.tanh`, `np.vdot`, `np.outer`, `np.kron`, `np.trace`, `@`), reductions (`np.sum`, `np.mean`, `np.std`, `np.min`, `np.max`, `np.argmax`, `np.count_nonzero`, `np.flatnonzero`), and elementwise predicates (`np.all`, `np.any`, `np.allclose`, `np.isclose`, `np.isfinite`, `np.isin`, `np.array_equal`, `np.issubdtype`, `np.iscomplexobj`, `np.result_type`).
- **Category C — Higher-Level Numerical, PRNG, or Statistical Algorithms:** Matrix norms (`np.linalg.norm`), sorting (`np.argsort`), project-owned quantile interpolation (`linear_quantile`; NumPy only in isolated reference tests), histogram binning (`np.histogram`), and PRNG engine/distribution samplers (`np.random.SeedSequence`, `np.random.default_rng`, `.spawn()`, `.integers()`, `.random()`, `.normal()`, `.standard_normal()`, `.uniform()`, `.choice()`, `.permutation()`).
- **Category D — Predefined Quantum Computing or Machine Learning Algorithms:** `torch.*`, `qiskit.*`, `qiskit_aer.*`, `pennylane.*`, `scipy.*`, `sklearn.*`.
- **Category E — Infrastructure, Serialization, Testing, Frontend & Visualization:** `json`, `hashlib`, `os`, `pathlib`, `shutil`, `tempfile`, `platform`, `argparse`, `dataclasses`, `types`, `collections`, `datetime`, `contextlib`, `io`, `re`, `html`, `np.savez_compressed`, `np.load`, `np.set_printoptions`, `np.array2string`, `streamlit.*`, `matplotlib.pyplot.*`.

---

### 1. Category A — Elementary Python & Scalar `math` Functions

| Function | Call Count (`from_scratch/`) | Call Count (`frontend/`) | Representative Locations | Purpose |
|---|---:|---:|---|---|
| `math.sqrt` | 31 | 2 | `quantum/gates.py:29`, `quantum/noise_models.py:60`, `finite_key_education/engine.py:183`, `frontend/pages/04_statistics.py:49` | Scalar square roots in gates, Kraus weights, Wilson margin, TLGR $\mu$ |
| `math.isfinite` | 31 | 0 | `config.py:40`, `quantum/noise_models.py:42`, `statistics/special_functions.py:27` | Scalar input finiteness guards |
| `math.log` | 9 | 0 | `statistics/special_functions.py:30`, `statistics/normal_distribution.py:40`, `finite_key_education/engine.py:186` | Natural logarithm in Lanczos/lentz special functions and TLGR |
| `math.sin` | 8 | 0 | `bb84/eavesdropping_models.py:32`, `quantum/gates.py:36`, `statistics/special_functions.py:30` | Scalar sine for probe unitaries, RX/RY gates, Euler reflection |
| `math.cos` | 7 | 0 | `bb84/eavesdropping_models.py:32`, `quantum/gates.py:36` | Scalar cosine for probe unitaries and RX/RY gates |
| `math.log2` | 6 | 1 | `math/probability.py:72`, `finite_key_education/engine.py:32,190`, `frontend/pages/04_statistics.py:37` | Base-2 logarithm for Shannon binary entropy and TLGR terms |
| `math.isinf` | 6 | 0 | `quantum/noise_models.py:127,149`, `statistics/special_functions.py:56` | Infinite $T_1/T_2$/tail limit checks |
| `math.isnan` | 6 | 0 | `quantum/noise_models.py:97`, `statistics/normal_distribution.py:10`, `statistics/hypothesis_tests.py:49` | NaN rejection guards |
| `math.isclose` | 6 | 0 | `defensive/dataset.py:162,164,168,170,189` | Dataset validation consistency assertions |
| `math.exp` | 4 | 0 | `statistics/normal_distribution.py:48`, `statistics/hypothesis_tests.py:40`, `statistics/special_functions.py:67,91` | Exponential in normal PDF and gamma/beta prefactors |
| `math.expm1` | 1 | 0 | `quantum/noise_models.py:129` | Numerically stable $1 - e^{-t/T_1}$ via $-\text{expm1}(-t/T_1)$ |
| `math.floor` | 1 | 0 | `finite_key_education/engine.py:198` | Integer floor of finite-key length bound |
| `math.log1p` | 1 | 0 | `statistics/hypothesis_tests.py:40` | Stable $\log(1-x)$ in regularized incomplete beta prefactor |
| `itertools.permutations` | 1 | 0 | `math/linear_algebra.py:59` | Leibniz determinant formula up to $4\times 4$ |
| `itertools.product` | 1 | 0 | `quantum/channels.py:138` | Cartesian product $\{L_j K_i\}$ for Kraus composition |

*(Note: Standard Python built-ins `abs`, `all`, `any`, `sum`, `min`, `max`, `len`, `round`, `sorted`, `enumerate`, `zip`, `map`, `isinstance`, `range`, `set`, `dict`, `list`, `tuple`, `int`, `float`, `complex`, `bool`, `str` are used throughout as ordinary Python language operations.)*

---

### 2. Category B — Elementary NumPy Operations

#### 2.1 Array Construction, Shape & Type Utilities
| Function / Method | Count (`from_scratch/`) | Count (`frontend/`) | Representative Locations |
|---|---:|---:|---|
| `np.asarray` | 133 | 1 | Throughout `math/`, `quantum/`, `bb84/`, `models/`, `training/`, `statistics/`, `dataset/` |
| `np.array` | 43 | 17 | `quantum/gates.py:23`, `quantum/noise_models.py:70`, `bb84/eavesdropping_models.py:33`, `frontend/adapters/core.py:145` |
| `np.zeros` | 10 | 0 | `quantum/statevector.py:42`, `quantum/density.py:30`, `quantum/channels.py:78`, `bb84/protocol_simulator.py:80`, `defensive/baselines.py:23` |
| `np.zeros_like` | 21 | 0 | `quantum/channels.py:39`, `models/gumbel.py:24`, `training/adam_optimizer.py:28`, `defensive/baselines.py:45` |
| `np.ones` | 5 | 0 | `models/layers.py:39,87`, `defensive/baselines.py:23,62` |
| `np.ones_like` | 4 | 1 | `training/synthetic_training_step.py:56,72`, `synthetic_demo_pipeline.py:163`, `frontend/pages/02_quantum_gates_states.py:71` |
| `np.empty` | 8 | 0 | `bb84/state_preparation.py:45`, `bb84/protocol_simulator.py:77`, `dataset/sampling.py:26`, `defensive/baselines.py:110` |
| `np.empty_like` | 4 | 0 | `models/activations.py:19`, `training/parameter_shift_gradients.py:20,22` |
| `np.full` | 4 | 0 | `bb84/protocol_simulator.py:78,79`, `defensive/baselines.py:61`, `synthetic_demo_pipeline.py:101` |
| `np.eye` | 9 | 1 | `quantum/gates.py:21`, `quantum/channels.py:18,53`, `bb84/eavesdropping_models.py:75`, `frontend/pages/03_noise_bb84.py:52` |
| `np.diag` | 8 | 2 | `quantum/density.py:122`, `quantum/channels.py:168`, `bb84/protocol_simulator.py:95,103,114` |
| `np.arange` | 3 | 0 | `dataset/batch_iterator.py:35`, `synthetic_demo_pipeline.py:67`, `training/losses.py:59` |
| `np.linspace` | 0 | 3 | `frontend/adapters/core.py:144`, `frontend/pages/02_quantum_gates_states.py:70` |
| `np.concatenate` | 10 | 0 | `models/classical_conditional_generator.py:21,59`, `models/conditional_discriminator.py:43`, `models/quantum_probability_readout.py:17`, `training/manual_backpropagation.py:35,76` |
| `np.column_stack` | 2 | 0 | `defensive/baselines.py:23,62` |
| `np.stack` | 4 | 0 | `models/parameterized_quantum_circuit.py:51`, `defensive/baselines.py:94` |
| `np.repeat` | 2 | 0 | `synthetic_demo_pipeline.py:88,104` |
| `np.expand_dims` | 1 | 0 | `models/gumbel.py:25` |
| `np.ix_` | 1 | 0 | `math/linear_algebra.py:88` (principal minor slicing for PSD check up to $4\times 4$) |
| `np.put_along_axis` | 1 | 0 | `models/gumbel.py:25` (one-hot scattering for hard Gumbel-Softmax) |
| `.copy()` / `.astype()` / `.reshape()` / `.tolist()` | 82 / 21 / 17 / 11 | used | Array ownership, dtype casting, shape manipulation |
| `np.dtype` / `np.result_type` / `np.issubdtype` / `np.iscomplexobj` | 7 / 5 / 2 / 1 | 0 | Type inspection and promotion |

#### 2.2 Elementary Arithmetic, Matrix Ops, Ufuncs, Reductions & Predicates
| Function / Method | Count (`from_scratch/`) | Count (`frontend/`) | Representative Locations |
|---|---:|---:|---|
| `@` (matmul) & `.T` & `.conj()` | pervasive (10 `.conj()`) | used | `quantum/density.py`, `quantum/channels.py`, `models/layers.py`, `training/gradient_utilities.py`, `defensive/baselines.py` |
| `np.vdot` | 1 | 0 | `quantum/statevector.py:33` ($\langle \psi | \psi \rangle$ squared norm check) |
| `np.outer` | 3 | 3 | `quantum/density.py:17,32` ($|\psi\rangle\langle\psi|$), `training/gradient_utilities.py:34` ($u v^T$), `frontend/pages/02_quantum_gates_states.py:71` (Bloch wireframe) |
| `np.kron` | 4 | 1 | `quantum/statevector.py:66` (tensor product), `bb84/protocol_simulator.py:51,112`, `frontend/pages/02_quantum_gates_states.py:31` |
| `np.trace` | 1 | 1 | `demo.py:73` (`from_scratch`), `frontend/pages/03_noise_bb84.py:52` (display only; `math/linear_algebra.py:matrix_trace` uses pure Python sum) |
| `np.abs`, `np.sqrt` | 10, 11 | 0 | `quantum/statevector.py:129`, `models/layers.py:50,76`, `training/adam_optimizer.py:48`, `defensive/baselines.py:34,55,80,109,119` |
| `np.exp`, `np.log`, `np.log1p`, `np.log2` | 10, 2, 1, 6 | 0 | `models/activations.py`, `models/gumbel.py`, `training/losses.py`, `bb84/protocol_metrics.py`, `dataset/sampling.py` |
| `np.sin`, `np.cos`, `np.tanh` | 6, 2, 1 | 3, 2, 0 | `bb84/eavesdropping_models.py`, `bb84/protocol_metrics.py`, `models/activations.py`, `training/losses.py` |
| `np.clip`, `np.where`, `np.maximum` | 5, 7, 9 | 0 | `models/activations.py`, `bb84/state_preparation.py`, `bb84/measurement.py`, `training/losses.py`, `defensive/baselines.py` |
| `np.sum` / `.sum()` | 14 / 29 | 3 / used | `math/probability.py`, `models/activations.py`, `training/gradient_utilities.py`, `statistics/hypothesis_tests.py` |
| `np.mean` / `.mean()`, `np.std` / `.std()` | 18 / 27, 2 / 3 | 3 / used | `models/layers.py` (`LayerNorm`), `dataset/normalization.py`, `defensive/baselines.py`, `statistics/hypothesis_tests.py` |
| `np.min` / `.min()`, `np.max` / `.max()`, `np.argmax` / `.argmax()` | 1 / 1, 7 / 7, 2 / 2 | 0 | `dataset/normalization.py`, `models/activations.py`, `models/gumbel.py`, `training/losses.py` |
| `np.count_nonzero`, `np.flatnonzero`, `np.rint` | 4, 1, 1 | 0 | `bb84/measurement.py`, `bb84/protocol_simulator.py`, `statistics/hypothesis_tests.py:108` |
| `np.all`, `np.any`, `np.isfinite`, `np.isin`, `np.array_equal`, `np.allclose`, `np.isclose` | 44, 18, 62, 7, 8, 4, 1 | `allclose` (1), `array_equal` (1) | Validation guards across all modules |
| `np.char.strip`, `np.char.upper` | 3, 3 | 0 | `bb84/measurement.py:39-40`, `bb84/protocol_simulator.py:185` |

---

### 3. Category C — Higher-Level Numerical, PRNG, or Statistical Algorithms

| Function / Method | Count | Exact Location(s) | Mathematical / Algorithmic Role | Audit Note |
|---|---:|---|---|---|
| `np.linalg.norm` | 2 | `from_scratch/synthetic_demo_pipeline.py:130, 131` | Computes L2 norm of Adam first-moment arrays in demo output summary | **Flagged:** Unused in core training (`clip_grad_norm` & `_unit` compute L2 norm manually); trivial to replace. |
| `np.argsort(..., kind="mergesort")` | 1 | `from_scratch/statistics/hypothesis_tests.py:97` | Mergesort indices of `|differences|` for midrank assignment in `wilcoxon_signed_rank` | Algorithmic sorting primitive; Python `sorted()` is an exact equivalent. |
| `np.quantile` | 0 production; 8 reference tests | `tests/from_scratch/test_quantiles.py` | Oracle used only to verify expected values and invalid-input behavior | No production call remains. `from_scratch/statistics/quantiles.py:10` implements sorting and linear interpolation. |
| `np.histogram` | 1 | `frontend/pages/07_defensive_dataset.py:23` | Bins 360 observed QBER values into 20 intervals for bar-chart display | UI visualization binning only; not in `from_scratch/`. |
| `np.random.SeedSequence` & `.spawn()` & `.generate_state()` | 5 / 4 / 5 | `bb84/protocol_simulator.py:71-72`, `defensive/dataset.py:94-95`, `synthetic_demo_pipeline.py:30,71`, `reproducibility.py:18,20` | Cryptographic/hashing seed tree splitting into independent RNG streams | Infrastructure for independent reproducible streams. |
| `np.random.default_rng` (PCG64) & `.random()` | 19 & 10 | `bb84/`, `math/probability.py`, `models/`, `dataset/` | Uniform `[0, 1)` variates (`PCG64` PRNG) | Inverse-CDF categorical sampling in `sample_categorical` uses only `.random()`. |
| `rng.integers()` | 4 | `bb84/state_preparation.py:18,24`, `bb84/measurement.py:16`, `dataset/batch_iterator.py:32` | Uniform discrete random bits, bases, and indices | Elementary uniform integer sampling from `PCG64`. |
| `rng.uniform()`, `rng.normal()`, `rng.standard_normal()` | 3, 3, 2 | `models/parameters.py:65-66`, `models/hybrid_quantum_generator.py:17`, `synthetic_demo_pipeline.py:89`, `defensive/baselines.py:34-35`, `training/manual_training_demo.py:53` | Continuous uniform & Gaussian variates (Ziggurat/Box-Muller) | Gaussian samplers (`normal`, `standard_normal`) use NumPy's Ziggurat algorithm instead of explicit Box-Muller. |
| `rng.choice()`, `rng.permutation()` | 1, 1 | `defensive/baselines.py:111`, `dataset/batch_iterator.py:33` | Bootstrap resampling with replacement (`choice`) and epoch shuffling (`permutation`) | Built-in NumPy PRNG resampling / Fisher-Yates shuffle. |

---

### 4. Category D — Predefined Quantum Computing or Machine Learning Frameworks

| Package | `from_scratch/` Count | `frontend/` Count | `tools/from_scratch/` Count | Preserved `src/` & `experiments/` |
|---|---:|---:|---:|---|
| `torch` | **0** | **0** | **1** (`inspect_reference_checkpoints.py:11,17`, lazy CLI only) | Used as historical reference baseline |
| `qiskit` / `qiskit_aer` | **0** | **0** | **0** | Used as historical reference baseline |
| `pennylane` | **0** | **0** | **0** | Used as historical reference baseline |
| `scipy` | **0** | **0** | **0** | Used as historical reference baseline |
| `sklearn` | **0** | **0** | **0** | Referenced in legacy/benchmark environment |

---

### 5. Category E — Infrastructure, Serialization, Frontend & Visualization

- **Serialization & Hashing:** `json.load/loads/dump/dumps`, `hashlib.sha256`, `hashlib.sha1` (`frontend/adapters/core.py` Git blob check), `np.savez_compressed`, `np.load(..., allow_pickle=False)`.
- **Filesystem, OS & CLI:** `pathlib.Path`, `os.environ.get`, `os.rename`, `shutil.rmtree`, `tempfile.mkdtemp`, `tempfile.TemporaryDirectory`, `platform.platform`, `platform.python_version`, `argparse.ArgumentParser`, `sys.stderr`.
- **Data Modeling & Stdlib:** `dataclasses` (`dataclass`, `field`, `asdict`, `is_dataclass`, `replace`), `collections` (`OrderedDict`, `defaultdict`, `Counter`), `types.MappingProxyType`, `datetime`, `contextlib.redirect_stdout`, `io.StringIO`, `re`.
- **Frontend & Plotting (strictly inside `frontend/`):** `streamlit.*` (page navigation, layout, forms, metrics, charts, code/latex rendering), `matplotlib.pyplot.figure/close` (`frontend/pages/02_quantum_gates_states.py:69,74`), `html.escape`, `np.array2string`, `np.set_printoptions` (`from_scratch/training/manual_training_demo.py:52`).

---

### 6. Ambiguous Functions Requiring Faculty Clarification

1. **`np.linalg.norm` (`from_scratch/synthetic_demo_pipeline.py:130–131`):** Technically belongs to `numpy.linalg`, even though it is only called to print two diagnostic norms in a demo dictionary (not in training). Should it be replaced with `math.sqrt(float(np.sum(x * x)))` to leave zero `numpy.linalg.*` calls?
2. **NumPy PRNG Distribution Samplers (`rng.normal`, `rng.standard_normal`, `rng.choice`, `rng.permutation`):** While `sample_categorical` implements inverse-CDF sampling explicitly from `rng.random()`, weight initialization (`_mlp_init`, `hybrid_quantum_generator.py`), bootstrap (`evaluate_regression`), and shuffling (`BatchIterator`) call NumPy's `Generator` distribution methods directly. Should Box-Muller / Fisher-Yates also be written explicitly from `rng.random()`?
3. **`np.argsort` (`hypothesis_tests.py:97`):** Sorting (`mergesort`) remains a NumPy algorithmic primitive in the Wilcoxon ranking path. The percentile calculations formerly using `np.quantile` now call project-owned `linear_quantile`; its sort uses Python `sorted()` and its interpolation is explicit. Faculty can clarify whether the remaining `np.argsort` must also be replaced.
4. **`np.allclose` / `np.isclose` (`math/linear_algebra.py`, `quantum/channels.py`, `quantum/density.py`, `models/parameterized_quantum_circuit.py`):** Used purely for tolerance checks (`|A - B| <= atol`). Acceptable as elementary array comparison, or preferred as `np.max(np.abs(A - B)) <= atol`?
5. **Transcendental Functions (`math.exp`, `math.log`, `math.sin`, `math.cos`, `math.sqrt` & NumPy equivalents):** Treated as Category A/B elementary hardware/math primitives. Confirm that Taylor-series/CORDIC reimplementation of `sin`/`cos`/`exp`/`log` is **not** expected.


### 7. Quantile correction delta (verified at `c37d65b`)

The new `from_scratch/statistics/quantiles.py` implements explicit sorting and linear interpolation. It adds one source file and no production `np.quantile` call. `np.quantile` remains only in `tests/from_scratch/test_quantiles.py` as a reference oracle; the Phase 11 evaluator calls `linear_quantile`. The correction adds basic NumPy input/output operations (`asarray`, `iscomplexobj`, `isfinite`, `any`); those are Category B validation/container primitives. The 400 existing regression tests and eight new quantile tests pass (408 total, counted once).


## External Dependency Classification & Isolation Verification

This document verifies all direct and transitive dependencies across the `research-enhancement-v2` worktree (`4bffe1282a4042c9f6dde7d3e86feb4fd204bac1`) and separates the from-scratch mathematical production path from frontend adapters, optional inspection tools, reference validation tests, and the preserved historical research environment.

---

### 1. Summary of Subsystem Dependency Boundaries

| Subsystem | Direct Production Dependencies | Transitive Dependencies | Framework Dependencies (`torch`, `qiskit`, `pennylane`, `scipy`, `sklearn`) | Isolation Status |
|---|---|---|---|---|
| **`from_scratch/`** *(72 files at correction commit c37d65b)* | Python 3.11 standard library, `numpy` (`2.4.6`) | None beyond Python runtime & `numpy` C/BLAS runtime | **None (0 imports, 0 dynamic imports)** | Verified via AST scan (`test_phase9_dependency_audit.py`) and independent-venv testing in Phase 9 |
| **`frontend/`** *(17 non-test files)* | Python stdlib, `numpy`, `from_scratch`, `streamlit` (`>=1.50,<2.0`), `matplotlib` (`>=3.8,<4.0`) | Streamlit UI stack (Altair, Tornado, Pandas, Pillow, etc.), Matplotlib backends | **None** | Strictly isolated from `from_scratch/`; `from_scratch/` never imports `frontend/` |
| **`tools/from_scratch/inspect_reference_checkpoints.py`** *(1 file)* | Python stdlib + lazy `torch` inside `describe()` | PyTorch (when invoked) | `torch` (lazy, optional, `weights_only=True`) | CLI inspection tool only; never imported by `from_scratch/` or `frontend/` |
| **`publication/make_figures.py`** *(1 file)* | Python stdlib, `matplotlib` | Matplotlib backends | **None** | Offline figure-generation script reading frozen Phase 11 JSON/JSONL |
| **`tests/from_scratch/`** *(35 test modules) | `unittest`, `numpy`, `from_scratch` + optional reference imports in parity tests | Same as tested subsystem | `torch`, `qiskit`, `qiskit_aer`, `pennylane`, `scipy` **only in isolated reference parity tests** | Never imported by `from_scratch/` or `frontend/` |
| **`src/` & `experiments/` & `tests/test_*.py`** | `torch`, `qiskit`, `qiskit_aer`, `pennylane`, `pennylane-lightning`, `scipy`, `numpy`, `matplotlib`, `psutil` | Full ML/QKD stack | **Yes (original reference implementation)** | Preserved intact for reference parity and 217-test baseline regression |

---

### 2. Direct & Transitive Verification of `from_scratch/`

#### 2.1 Exact Import Roots in `from_scratch/` (AST Verified Across All 72 Files)
- **Standard Library (`sys.stdlib_module_names`):** `__future__`, `abc`, `argparse`, `collections`, `dataclasses`, `datetime`, `hashlib`, `itertools`, `json`, `math`, `os`, `pathlib`, `platform`, `shutil`, `sys`, `tempfile`, `time`, `types`, `typing`.
- **Third-Party Library:** `numpy` (imported in 46 of 72 files).
- **Project Internal:** `from_scratch.*` only.
- **Dynamic Code Execution Guards:** `test_no_runtime_dynamic_import_or_eval_escape_hatch` in `tests/from_scratch/test_phase9_dependency_audit.py` verifies zero occurrences of `__import__`, `eval`, `exec`, or `importlib.import_module` across all 72 files.

#### 2.2 Verification That Heavy Frameworks Are Not Required in Production
- **PyTorch (`torch`):** Not imported or called anywhere in `from_scratch/` or `frontend/`. Replaced by `from_scratch/models/` (NumPy forward layers, spectral normalization, LayerNorm, Gumbel-Softmax, V4 encoder/readout) and `from_scratch/training/` (manual VJPs, losses, `AdamOptimizer`, `clip_grad_norm`).
- **Qiskit & Qiskit Aer (`qiskit`, `qiskit_aer`):** Not imported or called anywhere in `from_scratch/` or `frontend/`. Replaced by `from_scratch/quantum/` (explicit complex128 gates, bit-masked statevector evolution, density matrices, partial trace, Kraus channels, thermal/depolarizing/damping noise profiles) and `from_scratch/bb84/`.
- **PennyLane (`pennylane`):** Not imported or called anywhere in `from_scratch/` or `frontend/`. Replaced by `from_scratch/models/parameterized_quantum_circuit.py` (`V4ParameterizedCircuit`) and `from_scratch/training/parameter_shift_gradients.py` (`parameter_shift_vjp`).
- **SciPy (`scipy`):** Not imported or called anywhere in `from_scratch/` or `frontend/`. Replaced by `from_scratch/statistics/special_functions.py` (Lanczos log-gamma, Lentz regularized gamma-Q, erfc), `normal_distribution.py` (Acklam + Newton normal quantile), `confidence_intervals.py` (Wilson interval), and `hypothesis_tests.py` (Lentz incomplete beta, Student-t CDF/quantile, exact DP Wilcoxon signed-rank). Note that even standard-library `math.erfc` and `math.lgamma` were removed in Phase 9.
- **scikit-learn (`sklearn`):** Not imported anywhere in `from_scratch/` or `frontend/`. Phase 11 regression baselines (`_linear_train`, `_mlp_train` in `from_scratch/defensive/baselines.py`) use explicit NumPy gradient descent and manual ReLU backprop + Adam.

---

### 3. Environment Separation & Machine Package Presence Notice

On the audit workstation (`Python 3.11.9`, Windows), the active global Python environment contains all packages from both `requirements.txt` (`torch 2.5.1+cu121`, `qiskit 2.6.0`, `qiskit_aer 0.18.0`, `pennylane 0.45.1`, `scipy 1.17.1`, `sklearn 1.9.1`, `numpy 2.4.6`) and `frontend/requirements.txt` (`streamlit 1.65.0`, `matplotlib 3.11.2`).

As documented in the current validation tables above and in `docs/MATHEMATICAL_REFERENCE.md`:
- Presence of these packages on the host machine is required **only** to execute the preserved original 217-test suite (`tests/test_*.py`), the isolated reference parity tests inside `tests/from_scratch/*_reference_parity.py` and `test_phase7b_reference.py`, and the optional `tools/from_scratch/inspect_reference_checkpoints.py` CLI.
- Phase 9 verified in an isolated clean Python 3.11 virtual environment containing **only `numpy 2.4.6`** (with Torch, Qiskit, Aer, PennyLane, SciPy, scikit-learn, TensorFlow, JAX, and Autograd absent) that all `from_scratch` production modules imported and all 11 CLI/standalone math commands passed.
- **Frontend isolation:** `frontend/requirements.txt` contains only `streamlit>=1.50,<2.0` and `matplotlib>=3.8,<4.0`. `frontend/pages/02_quantum_gates_states.py` uses `matplotlib.pyplot` solely for rendering the 3D Bloch sphere wireframe; all quantum math in `frontend/` calls `from_scratch/` via `frontend/adapters/core.py` or directly from `from_scratch.*`.

---

### 4. Reference-Only Parity Tests vs. Production Modules

The following test files inside `tests/from_scratch/` import external reference libraries solely to assert numerical parity against the preserved original baseline:
- `test_reference_parity.py`, `test_noise_reference_parity.py`, `test_bb84_reference_parity.py` $\to$ `qiskit`, `qiskit_aer`, `pennylane`
- `test_cgan_reference_parity.py`, `test_qgan_reference_parity.py`, `test_phase7b_reference.py`, `test_sampling.py` $\to$ `torch`, `pennylane`
- `test_statistics.py` $\to$ `scipy` (for `test_project_owned_special_functions_against_scipy` and benchmark parity fixtures)

These imports are strictly confined to test suites and never enter `from_scratch/` or `frontend/`.


### 5. Quantile Correction Dependency Boundary

The manual percentile implementation is `from_scratch/statistics/quantiles.py:10`; its production use is in `from_scratch/defensive/baselines.py`. No production `np.quantile` call remains. The NumPy implementation is imported only as an oracle in the eight-test module `tests/from_scratch/test_quantiles.py`. Basic NumPy array conversion and validation remain core dependencies as documented above.


## Final BB84-QGAN From-Scratch Implementation Compliance Report

**Audit Date:** 2026-12-01
**Target Branch:** `research-enhancement-v2`
**Audited Commit:** `4bffe1282a4042c9f6dde7d3e86feb4fd204bac1`
**Permanent Worktree:** `C:\Users\lenovo\BB84_QGAN_Publication\.research-worktrees\research-enhancement-v2`
**Audit Scope:** Read-only inspection of all production Python modules (`from_scratch/` and `frontend/`), dependency verification, formula-to-code audit, hardcoding check, pure-Python feasibility assessment, regression suites, and frozen artifact verification.

---

### 1. Executive Summary & Compliance Verdict

#### Overall Assessment

| Interpretation Standard | Verdict | Summary Basis |
|---|---|---|
| **NumPy-Permitted Mathematical Implementation** *(Python stdlib + NumPy arrays/elementary operations)* | **COMPLIANT (with minor flagged Category C utilities)** | Zero imports or calls to PyTorch, Qiskit, Qiskit Aer, PennyLane, SciPy, or scikit-learn exist anywhere in `from_scratch/` or `frontend/`. All quantum gates, statevector/density evolution, partial trace, Kraus channels, special functions (Lanczos log-gamma, Lentz continued-fraction gamma/beta, Acklam normal quantile), Wilson intervals, hypothesis tests (Student-t, exact DP Wilcoxon signed-rank), neural layers, spectral normalization power iteration, Gumbel-Softmax, parameter-shift VJPs, manual backpropagation, Adam, ridge gradient descent, MLP training, defensive assessment, and finite-key arithmetic are explicitly coded. Only minor boundary utilities (`np.linalg.norm` in `synthetic_demo_pipeline.py` demo summary, `np.argsort`, `np.histogram`, and NumPy `Generator` distribution samplers) warrant faculty confirmation. |
| **Strict Pure-Python Interpretation** *(Zero external numerical libraries, including NumPy)* | **NON-COMPLIANT (by design)** | The `from_scratch/` package intentionally uses NumPy (`numpy 2.4.6`) for multidimensional arrays, complex arithmetic, `@` matrix multiplication, `.T`/`.conj()`, `np.kron`, `np.outer`, `np.sum`/`np.mean`/`np.std`, transcendental ufuncs, and `PCG64` RNG (`np.random.default_rng`). Replacing NumPy across all 45 modules that import it would degrade computational throughput by ~10x–100x without changing the underlying mathematical equations. |

**Key Bottom Line:** Do not claim complete library independence because **NumPy remains an explicit production dependency** of `from_scratch/` and `frontend/`. Complete framework independence (zero PyTorch, Qiskit, Aer, PennyLane, SciPy, scikit-learn) **is verified** for the entire production path.

---

### 2. Production Codebase Inspection Totals

Every production Python file in the worktree (excluding `__pycache__` and test suites) was parsed via Python AST and inspected directly at the function-body level:

| Subsystem | Python Files | Classes | Function / Method Definitions | Total Lines |
|---|---:|---:|---:|---:|
| **`from_scratch/` (Production Mathematical Core & CLIs)** | **72** | **39** | **307** *(299 top-level/methods + 8 nested helpers)* | **5,906** |
| **`frontend/` (Streamlit Laboratory & Adapters, excl. `frontend/tests/`)** | **17** | **0** | **14** *(13 top-level + 1 nested)* | **796** |
| **Combined Production Codebase (`from_scratch/` + `frontend/`)** | **89** | **39** | **321** *(312 top-level/methods + 9 nested)* | **6,702** |
| **`tools/from_scratch/inspect_reference_checkpoints.py`** *(optional standalone utility)* | 1 | 0 | 2 | 51 |

> **Note:** Preserved historical files in `src/` and `experiments/` are **not** part of the `from_scratch/` production execution path; they remain untouched as the original framework-based reference baseline.

---

### 3. Summary of Algorithm Verification (All 28 Required Algorithms)

All 28 mathematical algorithms listed in the audit specification were traced to exact source files, classes/functions, and line ranges (see [`COMPLETE_FORMULA_TO_CODE_MAPPING.md`](MATHEMATICAL_REFERENCE.md) for formulas, line numbers, external calls, and parity tolerances):

1. **Fully Implemented from Scratch (with Category A `math` + Category B elementary NumPy):**
   - Quantum gate construction (`I`, `X`, `Y`, `Z`, `H`, `RX`, `RY`, `RZ`, `CNOT`, `U_FPB`, `U_CR`).
   - Quantum state evolution (bit-masked paired amplitude updates for 1- and 2-qubit gates).
   - Born probability calculations (`|psi_j|^2`, `Re(rho_ii)`).
   - Density matrix construction (pure `psi psi†`, weighted mixture, Hermiticity & unit trace).
   - Partial trace (explicit global-index bit decomposition).
   - Kraus channel evolution, completeness (`sum K_i† K_i = I`), embedding, and composition.
   - QBER computation, basis splitting, and analytical channel QBER formulas.
   - Binary Shannon entropy, truncated TLGR entropy, and derivative.
   - Empirical plug-in Conditional Mutual Information `I(A; E | B_pub)`.
   - Wilson score confidence intervals and tri-state feasibility classification.
   - Probability distributions: Lanczos `log_gamma_positive`, Lentz `regularized_gamma_q`, `complementary_error_function`, `normal_cdf`, Acklam + Newton `normal_quantile`, `normalize_weights`, `sample_categorical`, `softmax`. *(No `math.erfc` or `math.lgamma` or `scipy` calls remain.)*
   - Hypothesis tests: Lentz `regularized_incomplete_beta`, `student_t_cdf`, `student_t_two_sided_pvalue`, bisection `student_t_quantile`, exact DP `wilcoxon_signed_rank` (for `n <= 50`) + normal tie-corrected approximation (`n > 50`), `paired_statistical_comparison`.
   - Neural linear layers (`Linear`), activations (`relu`, `leaky_relu`, `sigmoid`, `tanh`, `softmax`, `gumbel_softmax`), `LayerNorm`, `Dropout`, `SpectralNormLinear` with power iteration.
   - Classical `ConditionalGenerator` & `ConditionalDiscriminator` forward passes with canonical 5D masking.
   - Hybrid `ConditionalQuantumGenerator` (`V4QuantumEncoder`, `V4ParameterizedCircuit`, `V4QuantumReadout`).
   - Classical & physical losses (`binary_cross_entropy_with_logits`, `mean_squared_error`, `feasibility_loss_v3`, `physical_objective_v5`, `compose_v5_generator_loss`).
   - Manual backpropagation (`linear_backward`, `layer_norm_backward`, `softmax_backward`, `spectral_norm_backward`, `conditional_generator_backward`, `conditional_discriminator_backward`, `conditional_quantum_generator_backward`).
   - Quantum parameter-shift differentiation (`parameter_shift_vjp` with `shift = pi/2`).
   - Global L2 gradient clipping (`clip_grad_norm` implemented manually without `np.linalg.norm`).
   - `AdamOptimizer` (bias-corrected moments, weight decay, PyTorch epsilon placement).
   - Ridge regression (`_linear_train` via explicit full-batch gradient descent, avoiding `np.linalg.inv`/`solve`).
   - Defensive MLP training (`_mlp_init`, `_mlp_forward`, `_mlp_train` with manual ReLU backprop and manual Adam).
   - Defensive statistical assessment (`assess_observation`, Bonferroni basis differences, strict schema validation).
   - Educational finite-key equations (TLGR Eqs. S3–S4 arithmetic, epsilon allocation checks, assumption gating).

2. **Minor Higher-Level / Boundary Calls Identified (Category C / Ambiguous):**
   - `numpy.linalg.norm` in `from_scratch/synthetic_demo_pipeline.py:130–131` (demo summary diagnostic norm of Adam `m` only; training core `clip_grad_norm` computes L2 norm manually).
   - `numpy.argsort(..., kind="mergesort")` in `from_scratch/statistics/hypothesis_tests.py:97` (ranking inside `wilcoxon_signed_rank`).
   - Quantiles: project-owned `linear_quantile` in `from_scratch/statistics/quantiles.py`; no production `np.quantile` call remains. Sorting uses Python `sorted()` and the default NumPy linear interpolation convention is implemented explicitly.
   - `numpy.histogram` in `frontend/pages/07_defensive_dataset.py:23` (UI binning only).
   - NumPy `Generator` (`PCG64`) distribution samplers (`rng.normal`, `rng.standard_normal`, `rng.uniform`, `rng.choice`, `rng.permutation`, `rng.integers`, `rng.random`) across initialization, sampling, and bootstrap routines.

---

### 4. Dependency & Isolation Verification

- **Production core (`from_scratch/`):** Static AST scan and `tests/from_scratch/test_phase9_dependency_audit.py` confirm **0 imports** of `torch`, `qiskit`, `qiskit_aer`, `pennylane`, `scipy`, `sklearn`, `streamlit`, or `matplotlib`, and **0 dynamic escapes** (`__import__`, `eval`, `exec`, `importlib.import_module`).
- **Frontend (`frontend/`):** Uses `streamlit` (`1.65.0` installed), `matplotlib` (`3.11.2` installed, on `02_quantum_gates_states.py` only), `numpy`, and stdlib; never imported by `from_scratch/`.
- **Optional Tool (`tools/from_scratch/inspect_reference_checkpoints.py`):** Lazily imports `torch` inside `describe()` to read legacy `.pt` headers with `weights_only=True`; isolated from production.
- **Preserved Research Environment:** Original `src/`, `experiments/`, `checkpoints/`, and `results/` remain untouched.

---

### 5. Hardcoding Verification Summary

Inspection of all 88 production files confirms that all mathematical outputs (amplitudes, density matrices, Born probabilities, Kraus outputs, QBER, Wilson bounds, CMI, special functions, p-values, GAN/QGAN tensors, parameter-shift gradients, Adam updates, ridge/MLP weights, and finite-key bounds) are **computed dynamically**.

Legitimate fixed constants and synthetic inputs were distinguished from fraudulent hardcoding:
- **Exact mathematical/quantum constants:** Pauli/Hadamard/CNOT matrices, Lanczos coefficients, Acklam rational coefficients, `z=1.95996...` derived dynamically from `normal_quantile`.
- **Analytic Z-basis Helstrom identity (`from_scratch/bb84/eavesdropping_models.py:69–75`):** `controlled_rotation_eve_basis()` returns `np.eye(2, dtype=np.complex128)` directly because for $U_{\text{CR}}(\theta)$, $\rho_{E|0} - \rho_{E|1} = \text{diag}(\sin^2\theta, -\sin^2\theta)$ is strictly diagonal in the $Z$-basis for all $\theta$. This avoids an unnecessary eigensolver call, though it would not generalize if a non-diagonal probe unitary were passed.
- **Frozen normalizer & encoder buffers:** `ConditionNormalizer` defaults (`TRAIN_C01_C16_*`) and `V4QuantumEncoder` buffers (`[0.08, 0.02]`, `[0.03, 0.02]`) match frozen C01–C16/V4 training provenance; `fit_from_training_records` recomputes statistics dynamically.
- **Synthetic demo & frozen artifacts:** Fixed demo inputs (`demo*.py`, `synthetic_demo_pipeline.py`, `defensive_assessment/cli.py`, `finite_key_education/cli.py`) are explicitly labeled synthetic; Phase 11 (`results/defensive_v1/`) and Phase 10 (`results/final_bb84_*`) artifacts are read-only verified outputs, never presented as freshly calculated when read from disk.

---

### 6. Validation & Integrity Verification (Executed 2026-12-01)

#### 6.1 Existing Regression Suites and New Quantile Reference Tests (No Double-Counting)

In this worktree, `tests/from_scratch/` contains 139 Phase 1-9 tests, 36 focused Phase 11/13/14 tests, and 8 new quantile reference tests (183 discovered total). The six existing regression groups account for 400 unique tests; the quantile suite adds 8.

| # | Suite Scope | Command Executed in Worktree | Unique Tests | Passed | Failed / Errors |
|---|---|---|---:|---:|---:|
| 1 | Original repository suite (`tests/test_*.py`) | `python -m unittest discover -s tests -p "test_*.py" -q` | 217 | 217 | 0 |
| 2 | Preserved Phase 1-9 from-scratch core, excluding Phases 11, 13, 14 and quantiles | Unittest discovery filtered by those four module names | 139 | 139 | 0 |
| 3 | Phase 11 defensive dataset & baselines | `python -m unittest tests.from_scratch.test_phase11_defensive -q` | 10 | 10 | 0 |
| 4 | Phase 13 defensive statistical assessment | `python -m unittest tests.from_scratch.test_phase13_defensive_assessment -q` | 19 | 19 | 0 |
| 5 | Phase 14 finite-key educational arithmetic | `python -m unittest tests.from_scratch.test_phase14_finite_key_education -q` | 7 | 7 | 0 |
| 6 | Phase 15 Streamlit frontend adapters & AppTest smoke | `python -m unittest frontend.tests.test_frontend_adapters frontend.tests.test_app_smoke -q` | 8 | 8 | 0 |
| 7 | New manual quantile reference tests | `python -m unittest tests.from_scratch.test_quantiles -q` | 8 | 8 | 0 |
| - | **Total Unique Passing Tests** | **400 existing + 8 new; no double-counting** | **408** | **408** | **0** |

#### 6.2 Compilation, Artifact Integrity, Phase 11 & Demo Checks

- **Syntax compilation:** `python -m compileall -q from_scratch frontend` exited with code `0`.
- **15 Frozen Research Artifacts (`frontend.adapters.core.verify_artifacts()`):** **15/15 matched** SHA-256 digests (`2` checkpoints + `13` datasets/results/evaluation files).
- **Phase 11 Dataset & Baselines Integrity:**
  - `defensive_dataset_v1.jsonl` SHA-256: `bc87d99433362ae83d2ad8494725b02562ae8be81596f63e465cf67e1aef23b7` (**MATCHES** `manifest.json`).
  - `validate_dataset`: `360` records, `360` unique IDs, `359` unique feature vectors (`1` documented duplicate), `0` cross-partition feature vectors, `360` unique seeds; partitions `train=72, validation=18, test=18, heldout_distribution=12` groups.
  - `baseline_results.json` Git blob SHA-1: `69f2f8ee1d432a821895ff5aeab5d3ac13e940c5` (**MATCHES** start commit). Test MAE: direct `0.0060478`, ridge `0.0070439`; Held-out MAE: direct `0.0055007`, ridge `0.0060401`.
- **All 9 Synthetic Demonstrations Executed (`exit code 0`):** `from_scratch.demo`, `from_scratch.demo_phase4`, `classical-demo`, `quantum-demo`, `training-demo`, `demo --seed 2026 --precision float64`, `verify` (model + Adam checkpoint round-trip exact), `defensive_assessment demo`, `finite_key_education demo`.

---

### 7. Recommendations

1. **Clarify Category C Boundary Items with Faculty:** Obtain explicit sign-off on whether `np.linalg.norm` (used only in `synthetic_demo_pipeline.py:130–131` diagnostic summary), `np.argsort`, `np.histogram`, and NumPy's `Generator` (`normal`, `uniform`, `choice`, `permutation`) are permitted under the NumPy-allowed standard.
2. **Low-Effort Cleanup (Only If Requested Later):** Replacing `np.linalg.norm(...)` in `synthetic_demo_pipeline.py:130–131` with `math.sqrt(float(np.sum(m * m)))` takes 2 lines and eliminates the sole `numpy.linalg` import/call in the entire repository.
3. **Preserve Strict Scope Boundaries:** Continue keeping `from_scratch` mathematically independent of PyTorch/Qiskit/PennyLane/SciPy, keep `frontend` isolated, and retain the explicit limitation notices that neither Phase 13 nor Phase 14 certifies QKD security.


### Quantile correction (2026-12-01)

Before correction, the only production `np.quantile` calls were in Phase 11 evaluation. Both used NumPy's default `method="linear"`, `axis=None`, and no `keepdims`: seven signed-error quantiles at q = 0, .05, .25, .5, .75, .95, 1 and two bootstrap endpoints at q = .025 and .975. They now call `linear_quantile`, which sorts values explicitly and applies h = (n - 1)q, j = floor(h), gamma = h - j, then x[j] + gamma(x[j+1] - x[j]) with NumPy's numerically stable upper-end form when gamma >= .5. Endpoints and one-element samples return their sole order statistic. Supported inputs are nonempty finite real numeric samples (flattened, matching NumPy axis=None) and finite scalar or 1-D q values in [0,1].

Eight isolated reference tests compare supported numeric cases with `np.quantile` and cover endpoints, interpolation, repeated/equal values, one-element arrays, multidimensional flattening, and seeded random samples. Invalid probabilities and invalid inputs are also tested; both implementations reject out-of-range/nonfinite probabilities and empty samples, while the project helper explicitly rejects nonfinite samples and multidimensional q as outside its supported domain. The Phase 11 direct-observation evaluation was recomputed from its frozen records, without fitting models; all 26 metrics in each of train, validation, test, and held-out partitions matched the frozen `baseline_results.json` within 1e-14 (zero mismatches). Frozen result files were not written.


## Strict Pure-Python Feasibility Assessment (NumPy Operations)

> **Audit Policy Note:** Do not assume that faculty prohibit NumPy unless explicitly confirmed. During this audit, no NumPy operations were replaced. This analysis evaluates the technical, numerical, performance, and pedagogical trade-offs of replacing each NumPy operation with pure-Python loops.

---

### 1. Summary Overview

Across `from_scratch/`, **46 of 72** Python files import `numpy` after addition of the explicit quantile module. Modules that already operate in **strict pure Python + `math`** (zero NumPy) include:
- `from_scratch/statistics/special_functions.py`
- `from_scratch/statistics/normal_distribution.py`
- `from_scratch/statistics/confidence_intervals.py`
- `from_scratch/defensive_assessment/engine.py` and `schema.py`
- `from_scratch/finite_key_education/engine.py` and `schema.py`
- `from_scratch/dataset/partitioning.py` and `loader.py`

In contrast, `quantum/`, `bb84/`, `models/`, `training/`, and `defensive/baselines.py` rely on NumPy arrays for tensor/matrix representation and vectorized BLAS operations.

---

### 2. Operation-by-Operation Assessment (All 10 Required Operations)

#### 2.1 Matrix Multiplication (`@`)
- **Current Implementation:** Operator `@` on NumPy arrays in `quantum/density.py:48`, `quantum/channels.py:41, 121, 138`, `quantum/statevector.py:122`, `models/layers.py:31, 102, 103, 105, 112`, `training/gradient_utilities.py:9`, `defensive/baselines.py:25, 26, 39, 49, 50, 51, 62`.
- **Possible Pure-Python Equivalent:** Nested `for i`, `for j`, `sum(A[i][k] * B[k][j] for k in range(K))` over Python `list[list[float | complex]]`.
- **Mathematical Purpose:** Unitary density evolution $U\rho U^\dagger$, Kraus maps $K_i \rho K_i^\dagger$, affine neural forward passes $X W^T + b$, reverse-mode weight/input gradients $G W$ and $G^T X$, and spectral power iteration $W v$.
- **Performance Implications:** **Severe degradation (20x–200x slower).** A single $128 \times 128$ forward/backward pass in `ConditionalGenerator` (`B=64`) drops from microseconds in BLAS `sgemm`/`dgemm` to tens of milliseconds in interpreted Python loops; 1,200 ridge epochs or 900 MLP epochs in Phase 11 would slow dramatically.
- **Numerical Precision Implications:** Pure-Python `float` (`float64`) summation order differs slightly from BLAS SIMD reduction and cannot natively emulate `np.float32` accumulation without explicit struct/rounding emulation, altering `float32` checkpoint parity (`1e-6` vs. Torch).
- **Educational Justification:** **Low.** Matrix multiplication is already mathematically transparent as `@` and `Linear.__call__`; replacing BLAS `@` with triple loops obscures batch structure and adds massive runtime friction without teaching new mathematics. *(Note: `quantum/statevector.py:apply_single_qubit_gate` already uses an explicit bit-pair loop over $2\times 2$ amplitudes rather than building a full $2^n\times 2^n$ matrix!)*

#### 2.2 Transpose (`.T`)
- **Current Implementation:** `.T` view on 2D NumPy arrays (`models/layers.py:31, 103, 112`, `training/gradient_utilities.py:9`, `defensive/baselines.py:26, 49, 50, 51`).
- **Possible Pure-Python Equivalent:** `[[A[r][c] for r in range(rows)] for c in range(cols)]` or `[list(col) for col in zip(*A)]`.
- **Mathematical Purpose:** Evaluates $W^T$ in $Y = X W^T + b$, $W^T u$ in spectral power iteration, $G^T X$ in weight gradients, and $X^T r$ in ridge regression.
- **Performance Implications:** Moderate cost — NumPy `.T` is an $O(1)$ stride metadata view; Python list transposition allocates $O(R \cdot C)$ new lists and copies references every forward/backward step.
- **Numerical Precision Implications:** None (exact index permutation $A^T_{ij} = A_{ji}$).
- **Educational Justification:** **Low.** Index swapping is elementary and self-evident from `.T`.

#### 2.3 Conjugate Transpose (`.conj().T`)
- **Current Implementation:** `value.conj().T` in `math/linear_algebra.py:29`, `quantum/statevector.py:74`, `quantum/density.py:46, 48`, `quantum/channels.py:41, 121`, `quantum/noise_models.py:228` (`vm.conj()`).
- **Possible Pure-Python Equivalent:** `[[A[r][c].conjugate() for r in range(rows)] for c in range(cols)]`.
- **Mathematical Purpose:** Hermitian adjoint $A^\dagger$ for checking $\rho = \rho^\dagger$, unitarity $U^\dagger U = I$, Kraus completeness $\sum K_i^\dagger K_i = I$, and channel evolution $K_i \rho K_i^\dagger$.
- **Performance Implications:** Minimal for $2\times 2$ and $4\times 4$ quantum matrices, though ~5x–15x slower than NumPy array operations over thousands of BB84 pulses.
- **Numerical Precision Implications:** None (`complex.conjugate()` is exact IEEE-754 sign negation of imaginary part).
- **Educational Justification:** **Low.** For $2\times 2$ and $4\times 4$ operators, `.conj().T` maps directly to textbook Dirac notation $A^\dagger$.

#### 2.4 Tensor Products (`np.kron`)
- **Current Implementation:** `np.kron` in `quantum/statevector.py:66` (`tensor_product`) and `bb84/protocol_simulator.py:51, 112` (building $H \otimes I$, $I \otimes H$, and $E_{\text{basis}} \otimes I$ on 2-qubit spaces).
- **Possible Pure-Python Equivalent:** Explicit 2- or 4-loop block indexing: `(A \otimes B)[r_A * R_B + r_B][c_A * C_B + c_B] = A[r_A][c_A] * B[r_B][c_B]`.
- **Mathematical Purpose:** Forms composite multi-qubit Hilbert space vectors $|\psi_A\rangle \otimes |\psi_B\rangle$ and local-wire operators $U \otimes I$.
- **Performance Implications:** Very small impact for 2-qubit ($4\times 4$) systems; noticeable if scaled to $n \ge 6$ qubits.
- **Numerical Precision Implications:** None (exact scalar multiplications).
- **Educational Justification:** **Moderate.** Writing a 10-line explicit `kron(A, B)` helper can clarify Kronecker index arithmetic for students, though `quantum/channels.py:_embedded_operator` already demonstrates explicit bitwise operator embedding without calling `np.kron`.

#### 2.5 Outer Products (`np.outer`)
- **Current Implementation:** `np.outer` in `quantum/density.py:17, 32` ($|\psi\rangle\langle\psi|$) and `training/gradient_utilities.py:34` ($u v^T$ in `spectral_norm_backward`). (Also used in `frontend/pages/02_quantum_gates_states.py:71` for 3D Bloch wireframe plotting.)
- **Possible Pure-Python Equivalent:** `[[a[i] * b[j] for j in range(len(b))] for i in range(len(a))]`.
- **Mathematical Purpose:** Pure-state density projection $|\psi\rangle\langle\psi| = \psi \psi^\dagger$ and rank-1 spectral gradient correction $u v^T$.
- **Performance Implications:** Negligible on 2- or 4-element quantum statevectors; moderate cost on $128\times 128$ discriminator weight matrices during `spectral_norm_backward`.
- **Numerical Precision Implications:** None.
- **Educational Justification:** **Low-to-Moderate.** A nested list comprehension is concise, yet `np.outer(psi, psi.conj())` already reads almost identically to $|\psi\rangle\langle\psi|$.

#### 2.6 Summation (`np.sum`, `.sum()`)
- **Current Implementation:** `np.sum` / `.sum()` across `math/probability.py:84`, `models/layers.py:76`, `models/activations.py:39`, `training/gradient_utilities.py:9, 19, 20, 26, 34, 42`, `statistics/hypothesis_tests.py:103, 109`, `bb84/protocol_simulator.py:115, 139`, `defensive/baselines.py:49, 51, 117`. *(Note: `math/linear_algebra.py:21` and `math/probability.py:18, 35` already use Python `sum()`.)*
- **Possible Pure-Python Equivalent:** `sum(x for ...)` or `math.fsum(...)`.
- **Mathematical Purpose:** Partition functions $\sum e^{x_i}$, bias gradients $\sum_b G_{b,j}$, squared L2 norms $\sum |g|^2$, rank sums $W^+$, and trace sums.
- **Performance Implications:** Moderate-to-high on batched neural tensors ($B \times 128$); negligible on small 1D vectors.
- **Numerical Precision Implications:** NumPy uses pairwise summation (better accuracy than naive left-to-right Python `sum()` for large arrays); Python `math.fsum()` is exact rounded float64 but much slower and real-only.
- **Educational Justification:** **Low.** Summation notation $\sum$ is already idiomatic.

#### 2.7 Mean (`np.mean`, `.mean()`)
- **Current Implementation:** `np.mean` / `.mean()` in `models/layers.py:48, 49` (`LayerNorm`), `training/gradient_utilities.py:17`, `training/losses.py:15, 69, 70, 104`, `dataset/normalization.py:52`, `statistics/hypothesis_tests.py:137, 146`, `defensive/baselines.py:16, 71, 80, 109, 117, 119, 121, 122`.
- **Possible Pure-Python Equivalent:** `sum(xs) / len(xs)` (or axis-wise loop over rows/columns).
- **Mathematical Purpose:** Sample mean $\mu = \frac{1}{N}\sum x_i$ in `LayerNorm`, loss reductions, feature standardization, paired differences, and MAE/bias metrics.
- **Performance Implications:** Moderate overhead on batch-level `LayerNorm` and 1,000-rep bootstrap metrics.
- **Numerical Precision Implications:** Naive Python `sum / len` is slightly more prone to cancellation/accumulation drift on large arrays than NumPy pairwise reduction, and cannot directly match `np.float32` `LayerNorm` parity without explicit casting.
- **Educational Justification:** **Low.** $\frac{1}{n}\sum x_i$ is trivial; `np.mean` clearly signals sample averaging.

#### 2.8 Variance / Standard Deviation (`np.mean((a - mean)**2)`, `np.std`)
- **Current Implementation:** Explicit formula `np.mean((a - mean) ** 2, axis=-1, keepdims=True)` in `models/layers.py:49` (`LayerNorm`) and `np.mean(centered * centered, ...)` in `training/gradient_utilities.py:17`; `np.std(..., ddof=0)` in `dataset/normalization.py:52`, `defensive/baselines.py:16`, and `np.std(..., ddof=1)` in `statistics/hypothesis_tests.py:138`.
- **Possible Pure-Python Equivalent:** Two-pass loop: `mu = sum(x)/n`; `var = sum((xi - mu)**2 for xi in x) / (n - ddof)`; `sd = math.sqrt(var)`.
- **Mathematical Purpose:** Feature standardization (`ddof=0` in `ConditionNormalizer` and `_scale_fit`), `LayerNorm` variance (`ddof=0`), and sample SD (`ddof=1` in paired $t$-test).
- **Performance Implications:** Small for 1D paired tests ($n=8$); moderate for `LayerNorm` over batches.
- **Numerical Precision Implications:** Both use the numerically stable **two-pass** centered algorithm $\frac{1}{n-\text{ddof}}\sum (x_i - \bar{x})^2$ rather than the unstable one-pass $\mathbb{E}[x^2] - \mathbb{E}[x]^2$ formula.
- **Educational Justification:** **Low.** `LayerNorm` already writes out `mean((a - mean)**2)` explicitly rather than calling `np.var`.

#### 2.9 Vector Norms (`np.linalg.norm`, `np.sqrt(np.sum(v*v))`)
- **Current Implementation:**
  - Core training (`training/gradient_utilities.py:42`, `clip_grad_norm`) and spectral norm (`models/layers.py:76`, `_unit`): **manual** `float(sum(np.sum(np.abs(g)**norm_type) for g in gs.values())**(1.0/norm_type))` and `np.sqrt(np.sum(v * v))`.
  - Demo summary (`synthetic_demo_pipeline.py:130–131`): calls `np.linalg.norm(...)` on Adam's first-moment array.
- **Possible Pure-Python Equivalent:** `math.sqrt(sum(float(x) * float(x) for x in flat))` (or `math.hypot(*flat)`).
- **Mathematical Purpose:** Euclidean / $L_p$ norm $\|v\|_2 = \sqrt{\sum_i v_i^2}$ for unit normalization in spectral power iteration, global gradient clipping, and diagnostic reporting.
- **Performance Implications:** Minimal for 1D vectors; replacing `np.linalg.norm` in `synthetic_demo_pipeline.py:130–131` with `math.sqrt(float(np.sum(m * m)))` has zero performance penalty.
- **Numerical Precision Implications:** `np.linalg.norm` handles overflow scaling internally; manual `sqrt(sum(x*x))` is exact for normal float ranges here (gradient/moment values $\sim 10^{-5}$ to $10^1$).
- **Educational Justification:** **High for removing `np.linalg.norm` in `synthetic_demo_pipeline.py`** (for consistency with `clip_grad_norm` and `_unit`, which already avoid `np.linalg`); **Low** for replacing elementary `np.sum(v * v)`.

#### 2.10 Array Reshaping (`.reshape()`, `.ravel()`, `np.expand_dims`)
- **Current Implementation:** `.reshape()` (17 calls in `from_scratch/`, e.g., `dataset/sampling.py:71–73`, `training/losses.py:53–54`, `training/manual_backpropagation.py:85, 88`, `defensive/baselines.py:39`), `np.expand_dims` (`models/gumbel.py:25`), `[None, :]` / `[:, None]` slicing.
- **Possible Pure-Python Equivalent:** Re-indexing nested lists via `[flat[i*cols:(i+1)*cols] for i in range(rows)]`.
- **Mathematical Purpose:** Aligns 1D/2D tensor shapes `(B, 1)`, `(B, 5)`, `(n, 2)` for broadcasting and batch matrix operations.
- **Performance Implications:** NumPy `.reshape()` is typically an $O(1)$ metadata view; pure-Python list slicing copies elements into newly allocated list objects.
- **Numerical Precision Implications:** None.
- **Educational Justification:** **None.** Shape alignment is data plumbing, not a mathematical algorithm.

---

### 3. Overall Feasibility Conclusion

- **Already Pure Python where Most Beneficial:** Scalar special functions (`log_gamma_positive`, `regularized_gamma_q`, `erfc`, `normal_cdf`, `normal_quantile`), `wilson_interval`, `defensive_assessment`, and `finite_key_education` are already implemented in pure Python + `math` without NumPy.
- **Where NumPy Is Technically Justified:** Multi-dimensional tensors, complex $2^n$ Hilbert statevectors/density matrices, `Channel`/`Kraus` evolution, batched GAN/QGAN forward & backward passes, and 1,000-trial BB84/Phase 11 runs rely on NumPy as an elementary array substrate. Rewriting all 45 NumPy modules into nested Python loops is technically feasible in principle, **not** recommended without an explicit faculty prohibition on NumPy, and unnecessary for pedagogical clarity because every equation is already exposed explicitly above the elementary array layer.


#### 2.11 Quantile Interpolation
- **Current Implementation:** `linear_quantile` in `from_scratch/statistics/quantiles.py:10` sorts finite real samples using Python `sorted()` and interpolates order statistics using NumPy's default linear convention.
- **Mathematical Rule:** For sorted values and q in [0,1], set h=(n-1)q, j=floor(h), gamma=h-j; interpolate between x[j] and x[j+1], with endpoint/single-sample handling.
- **Purpose:** Signed-error percentiles and group-bootstrap confidence endpoints in the Phase 11 evaluation summary.
- **Performance / Precision:** O(n log n) sort and O(1) per requested q; float64 output and reference tolerance 1e-15 on tested fixtures.
- **Educational Judgment:** Implemented directly; NumPy is used only for basic array conversion/validation and isolated reference tests. The supported domain is documented in the correction note.


## Quantile implementation correction

**Base audit:** `77383fd79accb90ed3188ea66e2ec938ff1d3587`
**Scope:** minimal replacement of the two NumPy quantile calculations in the Phase 11 evaluation path.

### Original conventions and call sites

Both original calls used NumPy `quantile` defaults: `method="linear"`, `axis=None` (flatten), and `keepdims=False`.

- `from_scratch/defensive/baselines.py`: seven signed-error percentiles at `q = [0, .05, .25, .5, .75, .95, 1]`.
- The same evaluator: the group-bootstrap 95% percentile interval at `q = .025` and `.975`.

The input vectors are one-dimensional float arrays in normal production use. Bootstrap values come from the existing seeded `rng.choice` procedure; that resampling implementation is unchanged.

### Explicit algorithm and supported domain

The implementation is `linear_quantile` in `from_scratch/statistics/quantiles.py`. Sort the flattened samples into `x[0] <= ... <= x[n-1]`. For probability `q`, compute:

```text
h = (n - 1) * q
j = floor(h)
gamma = h - j
Q(q) = x[j] + gamma * (x[j + 1] - x[j])  when j < n - 1
Q(1) = x[n - 1]
```

When `gamma >= 0.5`, the implementation evaluates the algebraically equivalent upper-end form `x[j+1] - (1-gamma)*(x[j+1]-x[j])`, matching NumPy's interpolation strategy and reducing rounding loss. If the two indices coincide, it returns that order statistic. A one-sample input returns that value for every valid `q`.

Supported values are nonempty, finite, real numeric samples of any shape (flattened, matching default `axis=None`). `q` must be a finite scalar or one-dimensional sequence within `[0, 1]`. Scalar `q` returns a Python float; sequence `q` returns a float64 array. Empty, complex, nonfinite, nonnumeric samples and out-of-domain or multidimensional `q` are rejected. NumPy is used for basic array conversion, shape/value checks, and output array construction; sorting and quantile interpolation are project code.

### Reference tests and numerical comparison

`tests/from_scratch/test_quantiles.py` contains eight isolated tests. It compares with the original `np.quantile` using `rtol=0` and `atol=1e-15` for boundary and interior probabilities, repeated and all-equal values, a one-element sample, multidimensional flattening, and deterministic random samples from sizes 1 through 1000. The tests also cover invalid probabilities and invalid supported-domain cases. Both implementations reject out-of-range, NaN, and infinite quantile probabilities. For an empty sample, NumPy 2.4.6 raises `IndexError` while this API raises its documented `ValueError`; both reject it. Complex/nonfinite values and multidimensional `q` are outside the new helper's domain and rejected explicitly.

Result: **8/8 quantile reference tests passed**.

### Existing defensive result consistency

Without fitting or retraining any model, the direct-observation QBER estimator was recalculated from the frozen Phase 11 records for train, validation, test, and held-out partitions. The updated evaluation function reproduced all 26 metric fields in each partition from `baseline_results.json` within absolute tolerance `1e-14`, with zero mismatches. This includes the seven signed-error order statistics and the seeded group-bootstrap percentile interval.

The ridge and MLP models were not rerun or retrained. Their frozen summaries and all research artifacts remain byte-for-byte unchanged; their changed metric post-processing is covered by the isolated quantile oracle tests.

### Integrity and regression validation

The correction is complete only with these checks recorded in the final audit:

- Six deduplicated existing regression groups: 400 passed.
- New quantile reference tests: 8 passed.
- Combined total: **408 passed**, with the new tests reported separately and counted once.
- Frozen artifact hashes: 15/15 match.
- Phase 11 dataset digest matches its manifest; baseline-results Git blob matches the recorded start-commit blob.

No historical `src/` implementation, dataset, baseline-results file, checkpoint, model architecture, or training procedure was changed. No push or merge was performed.


## Remaining Implementation Gaps & Audit Clarifications

This document lists all verified technical boundaries, remaining higher-level library primitives, analytical shortcuts, and research-lineage gaps discovered during the Phase 16 compliance audit (`4bffe1282a4042c9f6dde7d3e86feb4fd204bac1`).

---

### 1. NumPy & Category C Boundary Items in `from_scratch/` and `frontend/`

1. **NumPy Dependency Remains:** `from_scratch/` imports `numpy` in 46 of 72 files. Complete library independence (strict pure Python with zero third-party packages) does **not** hold and must not be claimed.
2. **`np.linalg.norm` in Synthetic Demo Summary (`from_scratch/synthetic_demo_pipeline.py:130–131`):**
   - `run_demo()` calls `np.linalg.norm` twice to summarize the L2 norm of Adam's first-moment tensor (`g_first_moment_norm`, `d_first_moment_norm`).
   - Meanwhile, the training modules (`clip_grad_norm` in `training/gradient_utilities.py:42` and `_unit` in `models/layers.py:76`) already compute vector/global L2 norms manually without `numpy.linalg`.
   - **Impact:** Zero effect on production math or training; easily replaceable with `math.sqrt(float(np.sum(m * m)))` if faculty requires zero `numpy.linalg` calls.
3. **`np.argsort` in Wilcoxon Signed-Rank Test (`from_scratch/statistics/hypothesis_tests.py:97`):**
   - Uses `np.argsort(absvals, kind="mergesort")` to rank non-zero absolute differences. Python's built-in `sorted(range(n), key=...)` is a trivial standard-library alternative if required.
4. **Resolved: explicit Phase 11 percentile routine (`from_scratch/statistics/quantiles.py:10`):**
   - `linear_quantile` replaces the former NumPy calls. Eight isolated reference tests and exact direct-observation metric comparisons verify the correction. No production quantile gap remains; see the compliance report for the supported domain.
5. **`np.histogram` in Frontend (`frontend/pages/07_defensive_dataset.py:23`):**
   - Used solely to bin 360 observed QBER values into 20 intervals for a Streamlit bar chart; isolated outside `from_scratch/`.
6. **NumPy `Generator` (`PCG64`) Distribution & Resampling Methods:**
   - `sample_categorical` (`math/probability.py`) and `sample_indices` (`dataset/sampling.py`) implement inverse-CDF categorical sampling using only `rng.random()`.
   - However, `rng.normal()` (`defensive/baselines.py:34–35`, `training/manual_training_demo.py:53`), `rng.standard_normal()` (`models/hybrid_quantum_generator.py:17`, `synthetic_demo_pipeline.py:89`), `rng.uniform()` (`models/parameters.py:65–66`), `rng.choice()` (`defensive/baselines.py:111`), and `rng.permutation()` (`dataset/batch_iterator.py:33`) invoke NumPy's `PCG64` distribution/shuffle routines rather than explicit Box-Muller or Fisher-Yates loops.

---

### 2. Algorithmic Scope & Analytical Shortcuts

1. **`controlled_rotation_eve_basis` Analytical Z-Basis Return (`from_scratch/bb84/eavesdropping_models.py:69–75`):**
   - Returns `np.eye(2, dtype=np.complex128)` directly rather than solving a $2\times 2$ eigenvalue problem dynamically.
   - **Mathematical validity:** For `ControlledRotationModel`, $\rho_{E|0} = \text{diag}(1,0)$ and $\rho_{E|1} = \text{diag}(\cos^2\theta, \sin^2\theta)$, so $\rho_{E|0} - \rho_{E|1} = \text{diag}(\sin^2\theta, -\sin^2\theta)$ is strictly diagonal in the $Z$-basis for all $\theta$. It is **not** a bug or fabricated output for CR probes, though passing an arbitrary non-diagonal probe unitary would require computing the $2\times 2$ eigenvectors explicitly (closed-form $2\times 2$ eigendecomposition is straightforward because `linear_algebra.py` already computes closed-form $2\times 2$ eigenvalues).
2. **PSD Validation Dimension Cap (`from_scratch/math/linear_algebra.py:78–79`, `density.py:73–74`):**
   - `is_positive_semidefinite` and `validate_density(..., check_positivity=True)` support up to $4 \times 4$ matrices (1 and 2 qubits) via closed-form $2\times 2$ eigenvalues and Leibniz principal minors (`permutations`), raising `NotImplementedError` for dimension $> 4$. General $n$-qubit eigendecomposition (e.g., Jacobi/QR) is intentionally omitted.
3. **Gate & Circuit Scope:**
   - `from_scratch/quantum/` supports 1- and 2-qubit gates (`I, X, Y, Z, H, RX, RY, RZ, CNOT`, probe unitaries); `V4ParameterizedCircuit` is fixed to 2 qubits (`n_qubits=2`) and assumes each rotation parameter appears once per forward pass (`parameter_shift_vjp`).
4. **Statistical & Loss Boundaries:**
   - `conditional_mutual_information` (`bb84/protocol_metrics.py`) computes uncorrected plug-in CMI (does not include a standalone 100-permutation bias-adjustment module inside `from_scratch/`).
   - `physical_objective_v5` treats `condition` and `qber_target` as fixed constants w.r.t. generator gradients, matching the preserved `src/qgan/physical_objective_v5.py` contract.

---

### 3. Excluded Production Training & Policy-Engine Paths

1. **No Full-Scale Retraining Loop in `from_scratch/`:** `from_scratch/training/synthetic_training_step.py` implements `controlled_v5_step` for controlled synthetic updates and verification; a full multi-epoch `train_cgan` / `train_qgan_v5_physical` orchestrator reading `full_training_dataset_v2.json` and writing `.pt` checkpoints was intentionally omitted to avoid altering or overwriting frozen research checkpoints.
2. **No Runtime `cGANPolicyEngine` (`src/cgan/policy_engine.py`) in `from_scratch/`:** Consistent with defensive security constraints (no new adaptive attack-generation tools), `from_scratch/` implements forward models and backward math for reproducibility parity without re-implementing the runtime K=16 attack selection engine.
3. **Legacy Torch Checkpoint Converter Gap:** Available `.pt` files can be inspected via `tools/from_scratch/inspect_reference_checkpoints.py` (which uses optional `torch`), and their model weights map to `from_scratch` NumPy models in parity tests, but automated Torch-to-NPZ optimizer-state migration is unvalidated (`VALIDATION_RESULTS.md:80`).

---

### 4. Scientific, Lineage & Security Applicability Gaps (Preserved)

1. **Historical Checkpoint Selection Discrepancy:** `results/qgan_v5_checkpoint_selection.json` references an absent `checkpoints/qgan_v5_full_50epochs_seed42/qgan_v5_epoch_008.pt` path/hash, whereas the available frozen QGAN checkpoint is `checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt` (`F4374EA1...`). Preserved unaltered.
2. **Missing Standalone 160-Run Benchmark Reproduction Script:** Preserved from `README.md` / Phase 10 audit; `experiments/` lacks a single turnkey script regenerating all 160 `FINAL01`–`FINAL08` trials + 100-permutation audit from scratch.
3. **Phase 11 Direct-QBER Finding:** On the Phase 11 benign-channel dataset (`360` records), direct observed QBER (`MAE 0.00605` test / `0.00550` held-out) outperforms ridge regression (`0.00704` / `0.00604`) and NumPy MLP (`0.04297` / `0.03676`), demonstrating no learned-estimator advantage on that task.
4. **Phase 13 & Phase 14 Security Boundaries:** Phase 13 provides descriptive binomial Wilson intervals only; Phase 14 evaluates a single caller-supplied feasible allocation of TLGR (2012) Eqs. S3–S4 under unverified simulator assumptions. Neither certifies QKD security (`certified: False`), and independent cryptography expert review has not been performed.
5. **Frontend Visual Acceptance:** `frontend/` has passed AppTest smoke/adapter tests (`8/8`) and loopback HTTP checks, but automated browser/screenshot viewport inspection was not available (`FRONTEND_VISUAL_VALIDATION.md`).


## Phase 13 validation and Phase 11 compatibility evaluation

### Frozen input integrity

Before implementation, all 15 original Phase 1 frozen checkpoint/result artifacts matched the SHA-256 values recorded in docs/DEVELOPMENT_HISTORY.md (15/15). The Phase 11 JSONL hash matched results/defensive_v1/manifest.json: bc87d99433362ae83d2ad8494725b02562ae8be81596f63e465cf67e1aef23b7. Dataset and Phase 11 results were read only.

### Compatibility method

experiments/evaluate_phase13_assessment.py maps Phase 11 transmitted, sifted, total-error, and per-basis counts into the Phase 13 schema. It does not read hidden channel category, noise parameters, expected-QBER target, model predictions, or training partitions for fitting or tuning. This checks descriptive compatibility only.

The script checks direct-ratio equality and Wilson endpoint consistency. It reports counts and interval widths by transmitted-signal group (512, 2,048, 4,096), partition counts, runtime, and classification frequency at two illustrative values fixed before the pass (0.05 and 0.10). These are sensitivity descriptions, not universal QKD limits; they were not chosen to optimize test results.

### Results

- Valid assessments: **360/360**; invalid: **0**.
- Direct QBER equals error_count/sifted_count on every record; maximum absolute difference: **0**.
- Wilson endpoints agree with stored Phase 11 intervals on every record; maximum absolute difference: **0** (tolerance 1e-12).
- Mean Wilson widths: **0.05487** at transmitted count 512 (118 records), **0.02571** at 2,048 (109), and **0.01774** at 4,096 (133). Intervals narrow with sample size in these data.
- At illustrative limit 0.05: 157 within, 60 inconclusive, 143 elevated, 0 insufficient.
- At illustrative limit 0.10: 230 within, 65 inconclusive, 65 elevated, 0 insufficient.
- The recorded pass took **0.0695 s** total, about **0.000193 s per record**, on this environment; these local timings are not portable.
- Arithmetic uses IEEE-754 double precision Python floats. Direct ratios and Wilson endpoints showed zero discrepancy here; this is compatibility evidence, not a formal numerical proof.

The inconclusive counts show expected overlap between uncertainty intervals and the example limits; they are not tuned performance targets.

Machine-readable output: results/defensive_assessment_v1/compatibility.json. Reproduce with:

    python experiments/evaluate_phase13_assessment.py

### Focused tests

python -m unittest tests.from_scratch.test_phase13_defensive_assessment -v: **19 passed, 0 failed**. Coverage includes input fields and counts, confidence, zero observations/errors, all errors, metrics, interval-boundary decisions, overlap, basis counts/contrasts, missing optionals, deterministic JSON, CLI behavior, security metadata, and forbidden-dependency imports.

Original, preserved from-scratch, and Phase 11 suite results are recorded in PHASE_13_REPORT.md. Focused Phase 11 tests are reported separately.


## Phase 14 validation results

The formula was checked against TLGR (2012), Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4), in the article/full text cited by the [Phase 14 report](DEVELOPMENT_HISTORY.md). No numerical fixture is claimed to come from the publication. The implementation’s reference comparison is an algebraic identity and a separately evaluated formula expression in tests, not expert validation or a published benchmark.

### Fixed synthetic demonstration

Command:

```powershell
python -m from_scratch.finite_key_education demo
```

Synthetic values: `n=1,000,000`, `k=100,000`, 2,000 sample errors (`λ=0.02`), `q=1`, `Q_tol=0.03`, `ε=10⁻⁸`, `ε̄=10⁻⁸`, `ε_sec=10⁻⁶`, `ε_cor=10⁻¹⁰`, and `leak_EC=150,000` bits. Result: `μ≈0.0142347994`; `h(Q_tol+μ)≈0.261382528`; real expression `≈588532.1023`; floor `588532` bits for that chosen allocation. Sample check passes. The report still says `provisional_unreviewed`, `certified=false`, and expert review `not_performed`. It is illustrative arithmetic, not a result for the project simulator or any communication system.

### Tests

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
