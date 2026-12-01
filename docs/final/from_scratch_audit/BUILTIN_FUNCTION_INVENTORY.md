# Built-In and External Function Inventory (`from_scratch/` and `frontend/`)

This inventory records the AST scan of **71** `from_scratch/` files and **17** `frontend/` non-test files at audit commit `4bffe1282a4042c9f6dde7d3e86feb4fd204bac1`; the verified quantile correction at `c37d65b` adds one `from_scratch/` module. Current totals are 72 core files and 46 NumPy-importing core files. The correction delta is recorded below.

---

## Classification Taxonomy

- **Category A — Elementary Python Operations:** Python built-ins (`abs`, `sum`, `min`, `max`, `len`, `round`, `sorted`, `enumerate`, `zip`, `map`, `isinstance`, `all`, `any`, `set`, `dict`, `list`, `tuple`, `range`, `int`, `float`, `complex`, `bool`, `str`) and scalar standard-library `math` / `itertools` primitives (`math.sqrt`, `math.sin`, `math.cos`, `math.exp`, `math.expm1`, `math.log`, `math.log1p`, `math.log2`, `math.floor`, `math.isfinite`, `math.isinf`, `math.isnan`, `math.isclose`, `itertools.permutations`, `itertools.product`).
- **Category B — Elementary NumPy Operations:** Array constructors (`np.array`, `np.asarray`, `np.zeros`, `np.ones`, `np.empty`, `np.full`, `np.eye`, `np.diag`, `np.arange`, `np.linspace`, `*_like`), array structural/manipulation ops (`np.concatenate`, `np.column_stack`, `np.stack`, `np.repeat`, `np.expand_dims`, `np.ix_`, `np.put_along_axis`, `np.where`, `np.clip`, `.reshape()`, `.astype()`, `.copy()`, `.T`, `.conj()`), elementary math/ufuncs (`np.abs`, `np.sqrt`, `np.exp`, `np.log`, `np.log1p`, `np.log2`, `np.sin`, `np.cos`, `np.tanh`, `np.vdot`, `np.outer`, `np.kron`, `np.trace`, `@`), reductions (`np.sum`, `np.mean`, `np.std`, `np.min`, `np.max`, `np.argmax`, `np.count_nonzero`, `np.flatnonzero`), and elementwise predicates (`np.all`, `np.any`, `np.allclose`, `np.isclose`, `np.isfinite`, `np.isin`, `np.array_equal`, `np.issubdtype`, `np.iscomplexobj`, `np.result_type`).
- **Category C — Higher-Level Numerical, PRNG, or Statistical Algorithms:** Matrix norms (`np.linalg.norm`), sorting (`np.argsort`), project-owned quantile interpolation (`linear_quantile`; NumPy only in isolated reference tests), histogram binning (`np.histogram`), and PRNG engine/distribution samplers (`np.random.SeedSequence`, `np.random.default_rng`, `.spawn()`, `.integers()`, `.random()`, `.normal()`, `.standard_normal()`, `.uniform()`, `.choice()`, `.permutation()`).
- **Category D — Predefined Quantum Computing or Machine Learning Algorithms:** `torch.*`, `qiskit.*`, `qiskit_aer.*`, `pennylane.*`, `scipy.*`, `sklearn.*`.
- **Category E — Infrastructure, Serialization, Testing, Frontend & Visualization:** `json`, `hashlib`, `os`, `pathlib`, `shutil`, `tempfile`, `platform`, `argparse`, `dataclasses`, `types`, `collections`, `datetime`, `contextlib`, `io`, `re`, `html`, `np.savez_compressed`, `np.load`, `np.set_printoptions`, `np.array2string`, `streamlit.*`, `matplotlib.pyplot.*`.

---

## 1. Category A — Elementary Python & Scalar `math` Functions

| Function | Call Count (`from_scratch/`) | Call Count (`frontend/`) | Representative Locations | Purpose |
|---|---:|---:|---|---|
| `math.sqrt` | 31 | 2 | `quantum/gates.py:29`, `quantum/noise_models.py:60`, `finite_key_education/engine.py:183`, `frontend/pages/04_statistics.py:49` | Scalar square roots in gates, Kraus weights, Wilson margin, TLGR $\mu$ |
| `math.isfinite` | 31 | 0 | `config.py:40`, `quantum/noise_models.py:42`, `statistics/special.py:27` | Scalar input finiteness guards |
| `math.log` | 9 | 0 | `statistics/special.py:30`, `statistics/distributions.py:40`, `finite_key_education/engine.py:186` | Natural logarithm in Lanczos/lentz special functions and TLGR |
| `math.sin` | 8 | 0 | `bb84/attacks.py:32`, `quantum/gates.py:36`, `statistics/special.py:30` | Scalar sine for probe unitaries, RX/RY gates, Euler reflection |
| `math.cos` | 7 | 0 | `bb84/attacks.py:32`, `quantum/gates.py:36` | Scalar cosine for probe unitaries and RX/RY gates |
| `math.log2` | 6 | 1 | `math/probability.py:72`, `finite_key_education/engine.py:32,190`, `frontend/pages/04_statistics.py:37` | Base-2 logarithm for Shannon binary entropy and TLGR terms |
| `math.isinf` | 6 | 0 | `quantum/noise_models.py:127,149`, `statistics/special.py:56` | Infinite $T_1/T_2$/tail limit checks |
| `math.isnan` | 6 | 0 | `quantum/noise_models.py:97`, `statistics/distributions.py:10`, `statistics/hypothesis_tests.py:49` | NaN rejection guards |
| `math.isclose` | 6 | 0 | `defensive/dataset.py:162,164,168,170,189` | Dataset validation consistency assertions |
| `math.exp` | 4 | 0 | `statistics/distributions.py:48`, `statistics/hypothesis_tests.py:40`, `statistics/special.py:67,91` | Exponential in normal PDF and gamma/beta prefactors |
| `math.expm1` | 1 | 0 | `quantum/noise_models.py:129` | Numerically stable $1 - e^{-t/T_1}$ via $-\text{expm1}(-t/T_1)$ |
| `math.floor` | 1 | 0 | `finite_key_education/engine.py:198` | Integer floor of finite-key length bound |
| `math.log1p` | 1 | 0 | `statistics/hypothesis_tests.py:40` | Stable $\log(1-x)$ in regularized incomplete beta prefactor |
| `itertools.permutations` | 1 | 0 | `math/linalg.py:59` | Leibniz determinant formula up to $4\times 4$ |
| `itertools.product` | 1 | 0 | `quantum/channels.py:138` | Cartesian product $\{L_j K_i\}$ for Kraus composition |

*(Note: Standard Python built-ins `abs`, `all`, `any`, `sum`, `min`, `max`, `len`, `round`, `sorted`, `enumerate`, `zip`, `map`, `isinstance`, `range`, `set`, `dict`, `list`, `tuple`, `int`, `float`, `complex`, `bool`, `str` are used throughout as ordinary Python language operations.)*

---

## 2. Category B — Elementary NumPy Operations

### 2.1 Array Construction, Shape & Type Utilities
| Function / Method | Count (`from_scratch/`) | Count (`frontend/`) | Representative Locations |
|---|---:|---:|---|
| `np.asarray` | 133 | 1 | Throughout `math/`, `quantum/`, `bb84/`, `models/`, `training/`, `statistics/`, `dataset/` |
| `np.array` | 43 | 17 | `quantum/gates.py:23`, `quantum/noise_models.py:70`, `bb84/attacks.py:33`, `frontend/adapters/core.py:145` |
| `np.zeros` | 10 | 0 | `quantum/statevector.py:42`, `quantum/density.py:30`, `quantum/channels.py:78`, `bb84/engine.py:80`, `defensive/baselines.py:23` |
| `np.zeros_like` | 21 | 0 | `quantum/channels.py:39`, `models/gumbel.py:24`, `training/optimizers.py:28`, `defensive/baselines.py:45` |
| `np.ones` | 5 | 0 | `models/layers.py:39,87`, `defensive/baselines.py:23,62` |
| `np.ones_like` | 4 | 1 | `training/step.py:56,72`, `pipeline.py:163`, `frontend/pages/02_quantum_gates_states.py:71` |
| `np.empty` | 8 | 0 | `bb84/alice.py:45`, `bb84/engine.py:77`, `dataset/sampling.py:26`, `defensive/baselines.py:110` |
| `np.empty_like` | 4 | 0 | `models/activations.py:19`, `training/quantum_gradients.py:20,22` |
| `np.full` | 4 | 0 | `bb84/engine.py:78,79`, `defensive/baselines.py:61`, `pipeline.py:101` |
| `np.eye` | 9 | 1 | `quantum/gates.py:21`, `quantum/channels.py:18,53`, `bb84/attacks.py:75`, `frontend/pages/03_noise_bb84.py:52` |
| `np.diag` | 8 | 2 | `quantum/density.py:122`, `quantum/channels.py:168`, `bb84/engine.py:95,103,114` |
| `np.arange` | 3 | 0 | `dataset/batch_iterator.py:35`, `pipeline.py:67`, `training/losses.py:59` |
| `np.linspace` | 0 | 3 | `frontend/adapters/core.py:144`, `frontend/pages/02_quantum_gates_states.py:70` |
| `np.concatenate` | 10 | 0 | `models/cgan.py:21,59`, `models/discriminator.py:43`, `models/quantum_output.py:17`, `training/backward.py:35,76` |
| `np.column_stack` | 2 | 0 | `defensive/baselines.py:23,62` |
| `np.stack` | 4 | 0 | `models/quantum_circuit.py:51`, `defensive/baselines.py:94` |
| `np.repeat` | 2 | 0 | `pipeline.py:88,104` |
| `np.expand_dims` | 1 | 0 | `models/gumbel.py:25` |
| `np.ix_` | 1 | 0 | `math/linalg.py:88` (principal minor slicing for PSD check up to $4\times 4$) |
| `np.put_along_axis` | 1 | 0 | `models/gumbel.py:25` (one-hot scattering for hard Gumbel-Softmax) |
| `.copy()` / `.astype()` / `.reshape()` / `.tolist()` | 82 / 21 / 17 / 11 | used | Array ownership, dtype casting, shape manipulation |
| `np.dtype` / `np.result_type` / `np.issubdtype` / `np.iscomplexobj` | 7 / 5 / 2 / 1 | 0 | Type inspection and promotion |

### 2.2 Elementary Arithmetic, Matrix Ops, Ufuncs, Reductions & Predicates
| Function / Method | Count (`from_scratch/`) | Count (`frontend/`) | Representative Locations |
|---|---:|---:|---|
| `@` (matmul) & `.T` & `.conj()` | pervasive (10 `.conj()`) | used | `quantum/density.py`, `quantum/channels.py`, `models/layers.py`, `training/gradient_utils.py`, `defensive/baselines.py` |
| `np.vdot` | 1 | 0 | `quantum/statevector.py:33` ($\langle \psi | \psi \rangle$ squared norm check) |
| `np.outer` | 3 | 3 | `quantum/density.py:17,32` ($|\psi\rangle\langle\psi|$), `training/gradient_utils.py:34` ($u v^T$), `frontend/pages/02_quantum_gates_states.py:71` (Bloch wireframe) |
| `np.kron` | 4 | 1 | `quantum/statevector.py:66` (tensor product), `bb84/engine.py:51,112`, `frontend/pages/02_quantum_gates_states.py:31` |
| `np.trace` | 1 | 1 | `demo.py:73` (`from_scratch`), `frontend/pages/03_noise_bb84.py:52` (display only; `math/linalg.py:matrix_trace` uses pure Python sum) |
| `np.abs`, `np.sqrt` | 10, 11 | 0 | `quantum/statevector.py:129`, `models/layers.py:50,76`, `training/optimizers.py:48`, `defensive/baselines.py:34,55,80,109,119` |
| `np.exp`, `np.log`, `np.log1p`, `np.log2` | 10, 2, 1, 6 | 0 | `models/activations.py`, `models/gumbel.py`, `training/losses.py`, `bb84/metrics.py`, `dataset/sampling.py` |
| `np.sin`, `np.cos`, `np.tanh` | 6, 2, 1 | 3, 2, 0 | `bb84/attacks.py`, `bb84/metrics.py`, `models/activations.py`, `training/losses.py` |
| `np.clip`, `np.where`, `np.maximum` | 5, 7, 9 | 0 | `models/activations.py`, `bb84/alice.py`, `bb84/bob.py`, `training/losses.py`, `defensive/baselines.py` |
| `np.sum` / `.sum()` | 14 / 29 | 3 / used | `math/probability.py`, `models/activations.py`, `training/gradient_utils.py`, `statistics/hypothesis_tests.py` |
| `np.mean` / `.mean()`, `np.std` / `.std()` | 18 / 27, 2 / 3 | 3 / used | `models/layers.py` (`LayerNorm`), `dataset/normalization.py`, `defensive/baselines.py`, `statistics/hypothesis_tests.py` |
| `np.min` / `.min()`, `np.max` / `.max()`, `np.argmax` / `.argmax()` | 1 / 1, 7 / 7, 2 / 2 | 0 | `dataset/normalization.py`, `models/activations.py`, `models/gumbel.py`, `training/losses.py` |
| `np.count_nonzero`, `np.flatnonzero`, `np.rint` | 4, 1, 1 | 0 | `bb84/bob.py`, `bb84/engine.py`, `statistics/hypothesis_tests.py:108` |
| `np.all`, `np.any`, `np.isfinite`, `np.isin`, `np.array_equal`, `np.allclose`, `np.isclose` | 44, 18, 62, 7, 8, 4, 1 | `allclose` (1), `array_equal` (1) | Validation guards across all modules |
| `np.char.strip`, `np.char.upper` | 3, 3 | 0 | `bb84/bob.py:39-40`, `bb84/engine.py:185` |

---

## 3. Category C — Higher-Level Numerical, PRNG, or Statistical Algorithms

| Function / Method | Count | Exact Location(s) | Mathematical / Algorithmic Role | Audit Note |
|---|---:|---|---|---|
| `np.linalg.norm` | 2 | `from_scratch/pipeline.py:130, 131` | Computes L2 norm of Adam first-moment arrays in demo output summary | **Flagged:** Unused in core training (`clip_grad_norm` & `_unit` compute L2 norm manually); trivial to replace. |
| `np.argsort(..., kind="mergesort")` | 1 | `from_scratch/statistics/hypothesis_tests.py:97` | Mergesort indices of `|differences|` for midrank assignment in `wilcoxon_signed_rank` | Algorithmic sorting primitive; Python `sorted()` is an exact equivalent. |
| `np.quantile` | 0 production; 8 reference tests | `tests/from_scratch/test_quantiles.py` | Oracle used only to verify expected values and invalid-input behavior | No production call remains. `from_scratch/statistics/quantiles.py:10` implements sorting and linear interpolation. |
| `np.histogram` | 1 | `frontend/pages/07_defensive_dataset.py:23` | Bins 360 observed QBER values into 20 intervals for bar-chart display | UI visualization binning only; not in `from_scratch/`. |
| `np.random.SeedSequence` & `.spawn()` & `.generate_state()` | 5 / 4 / 5 | `bb84/engine.py:71-72`, `defensive/dataset.py:94-95`, `pipeline.py:30,71`, `reproducibility.py:18,20` | Cryptographic/hashing seed tree splitting into independent RNG streams | Infrastructure for independent reproducible streams. |
| `np.random.default_rng` (PCG64) & `.random()` | 19 & 10 | `bb84/`, `math/probability.py`, `models/`, `dataset/` | Uniform `[0, 1)` variates (`PCG64` PRNG) | Inverse-CDF categorical sampling in `sample_categorical` uses only `.random()`. |
| `rng.integers()` | 4 | `bb84/alice.py:18,24`, `bb84/bob.py:16`, `dataset/batch_iterator.py:32` | Uniform discrete random bits, bases, and indices | Elementary uniform integer sampling from `PCG64`. |
| `rng.uniform()`, `rng.normal()`, `rng.standard_normal()` | 3, 3, 2 | `models/parameters.py:65-66`, `models/qgan.py:17`, `pipeline.py:89`, `defensive/baselines.py:34-35`, `training/demo.py:53` | Continuous uniform & Gaussian variates (Ziggurat/Box-Muller) | Gaussian samplers (`normal`, `standard_normal`) use NumPy's Ziggurat algorithm instead of explicit Box-Muller. |
| `rng.choice()`, `rng.permutation()` | 1, 1 | `defensive/baselines.py:111`, `dataset/batch_iterator.py:33` | Bootstrap resampling with replacement (`choice`) and epoch shuffling (`permutation`) | Built-in NumPy PRNG resampling / Fisher-Yates shuffle. |

---

## 4. Category D — Predefined Quantum Computing or Machine Learning Frameworks

| Package | `from_scratch/` Count | `frontend/` Count | `tools/from_scratch/` Count | Preserved `src/` & `experiments/` |
|---|---:|---:|---:|---|
| `torch` | **0** | **0** | **1** (`inspect_reference_checkpoints.py:11,17`, lazy CLI only) | Used as historical reference baseline |
| `qiskit` / `qiskit_aer` | **0** | **0** | **0** | Used as historical reference baseline |
| `pennylane` | **0** | **0** | **0** | Used as historical reference baseline |
| `scipy` | **0** | **0** | **0** | Used as historical reference baseline |
| `sklearn` | **0** | **0** | **0** | Referenced in legacy/benchmark environment |

---

## 5. Category E — Infrastructure, Serialization, Frontend & Visualization

- **Serialization & Hashing:** `json.load/loads/dump/dumps`, `hashlib.sha256`, `hashlib.sha1` (`frontend/adapters/core.py` Git blob check), `np.savez_compressed`, `np.load(..., allow_pickle=False)`.
- **Filesystem, OS & CLI:** `pathlib.Path`, `os.environ.get`, `os.rename`, `shutil.rmtree`, `tempfile.mkdtemp`, `tempfile.TemporaryDirectory`, `platform.platform`, `platform.python_version`, `argparse.ArgumentParser`, `sys.stderr`.
- **Data Modeling & Stdlib:** `dataclasses` (`dataclass`, `field`, `asdict`, `is_dataclass`, `replace`), `collections` (`OrderedDict`, `defaultdict`, `Counter`), `types.MappingProxyType`, `datetime`, `contextlib.redirect_stdout`, `io.StringIO`, `re`.
- **Frontend & Plotting (strictly inside `frontend/`):** `streamlit.*` (page navigation, layout, forms, metrics, charts, code/latex rendering), `matplotlib.pyplot.figure/close` (`frontend/pages/02_quantum_gates_states.py:69,74`), `html.escape`, `np.array2string`, `np.set_printoptions` (`from_scratch/training/demo.py:52`).

---

## 6. Ambiguous Functions Requiring Faculty Clarification

1. **`np.linalg.norm` (`from_scratch/pipeline.py:130–131`):** Technically belongs to `numpy.linalg`, even though it is only called to print two diagnostic norms in a demo dictionary (not in training). Should it be replaced with `math.sqrt(float(np.sum(x * x)))` to leave zero `numpy.linalg.*` calls?
2. **NumPy PRNG Distribution Samplers (`rng.normal`, `rng.standard_normal`, `rng.choice`, `rng.permutation`):** While `sample_categorical` implements inverse-CDF sampling explicitly from `rng.random()`, weight initialization (`_mlp_init`, `qgan.py`), bootstrap (`evaluate_regression`), and shuffling (`BatchIterator`) call NumPy's `Generator` distribution methods directly. Should Box-Muller / Fisher-Yates also be written explicitly from `rng.random()`?
3. **`np.argsort` (`hypothesis_tests.py:97`):** Sorting (`mergesort`) remains a NumPy algorithmic primitive in the Wilcoxon ranking path. The percentile calculations formerly using `np.quantile` now call project-owned `linear_quantile`; its sort uses Python `sorted()` and its interpolation is explicit. Faculty can clarify whether the remaining `np.argsort` must also be replaced.
4. **`np.allclose` / `np.isclose` (`math/linalg.py`, `quantum/channels.py`, `quantum/density.py`, `models/quantum_circuit.py`):** Used purely for tolerance checks (`|A - B| <= atol`). Acceptable as elementary array comparison, or preferred as `np.max(np.abs(A - B)) <= atol`?
5. **Transcendental Functions (`math.exp`, `math.log`, `math.sin`, `math.cos`, `math.sqrt` & NumPy equivalents):** Treated as Category A/B elementary hardware/math primitives. Confirm that Taylor-series/CORDIC reimplementation of `sin`/`cos`/`exp`/`log` is **not** expected.


## 7. Quantile correction delta (verified at `c37d65b`)

The new `from_scratch/statistics/quantiles.py` implements explicit sorting and linear interpolation. It adds one source file and no production `np.quantile` call. `np.quantile` remains only in `tests/from_scratch/test_quantiles.py` as a reference oracle; the Phase 11 evaluator calls `linear_quantile`. The correction adds basic NumPy input/output operations (`asarray`, `iscomplexobj`, `isfinite`, `any`); those are Category B validation/container primitives. The 400 existing regression tests and eight new quantile tests pass (408 total, counted once).
