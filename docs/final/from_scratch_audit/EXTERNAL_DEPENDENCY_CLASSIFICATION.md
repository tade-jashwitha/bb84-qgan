# External Dependency Classification & Isolation Verification

This document verifies all direct and transitive dependencies across the `research-enhancement-v2` worktree (`4bffe1282a4042c9f6dde7d3e86feb4fd204bac1`) and separates the from-scratch mathematical production path from frontend adapters, optional inspection tools, reference validation tests, and the preserved historical research environment.

---

## 1. Summary of Subsystem Dependency Boundaries

| Subsystem | Direct Production Dependencies | Transitive Dependencies | Framework Dependencies (`torch`, `qiskit`, `pennylane`, `scipy`, `sklearn`) | Isolation Status |
|---|---|---|---|---|
| **`from_scratch/`** *(72 files at correction commit c37d65b)* | Python 3.11 standard library, `numpy` (`2.4.6`) | None beyond Python runtime & `numpy` C/BLAS runtime | **None (0 imports, 0 dynamic imports)** | Verified via AST scan (`test_phase9_dependency_audit.py`) and independent-venv testing in Phase 9 |
| **`frontend/`** *(17 non-test files)* | Python stdlib, `numpy`, `from_scratch`, `streamlit` (`>=1.50,<2.0`), `matplotlib` (`>=3.8,<4.0`) | Streamlit UI stack (Altair, Tornado, Pandas, Pillow, etc.), Matplotlib backends | **None** | Strictly isolated from `from_scratch/`; `from_scratch/` never imports `frontend/` |
| **`tools/from_scratch/inspect_reference_checkpoints.py`** *(1 file)* | Python stdlib + lazy `torch` inside `describe()` | PyTorch (when invoked) | `torch` (lazy, optional, `weights_only=True`) | CLI inspection tool only; never imported by `from_scratch/` or `frontend/` |
| **`publication/make_figures.py`** *(1 file)* | Python stdlib, `matplotlib` | Matplotlib backends | **None** | Offline figure-generation script reading frozen Phase 11 JSON/JSONL |
| **`tests/from_scratch/`** *(35 test modules) | `unittest`, `numpy`, `from_scratch` + optional reference imports in parity tests | Same as tested subsystem | `torch`, `qiskit`, `qiskit_aer`, `pennylane`, `scipy` **only in isolated reference parity tests** | Never imported by `from_scratch/` or `frontend/` |
| **`src/` & `experiments/` & `tests/test_*.py`** | `torch`, `qiskit`, `qiskit_aer`, `pennylane`, `pennylane-lightning`, `scipy`, `numpy`, `matplotlib`, `psutil` | Full ML/QKD stack | **Yes (original reference implementation)** | Preserved intact for reference parity and 217-test baseline regression |

---

## 2. Direct & Transitive Verification of `from_scratch/`

### 2.1 Exact Import Roots in `from_scratch/` (AST Verified Across All 72 Files)
- **Standard Library (`sys.stdlib_module_names`):** `__future__`, `abc`, `argparse`, `collections`, `dataclasses`, `datetime`, `hashlib`, `itertools`, `json`, `math`, `os`, `pathlib`, `platform`, `shutil`, `sys`, `tempfile`, `time`, `types`, `typing`.
- **Third-Party Library:** `numpy` (imported in 46 of 72 files).
- **Project Internal:** `from_scratch.*` only.
- **Dynamic Code Execution Guards:** `test_no_runtime_dynamic_import_or_eval_escape_hatch` in `tests/from_scratch/test_phase9_dependency_audit.py` verifies zero occurrences of `__import__`, `eval`, `exec`, or `importlib.import_module` across all 72 files.

### 2.2 Verification That Heavy Frameworks Are Not Required in Production
- **PyTorch (`torch`):** Not imported or called anywhere in `from_scratch/` or `frontend/`. Replaced by `from_scratch/models/` (NumPy forward layers, spectral normalization, LayerNorm, Gumbel-Softmax, V4 encoder/readout) and `from_scratch/training/` (manual VJPs, losses, `AdamOptimizer`, `clip_grad_norm`).
- **Qiskit & Qiskit Aer (`qiskit`, `qiskit_aer`):** Not imported or called anywhere in `from_scratch/` or `frontend/`. Replaced by `from_scratch/quantum/` (explicit complex128 gates, bit-masked statevector evolution, density matrices, partial trace, Kraus channels, thermal/depolarizing/damping noise profiles) and `from_scratch/bb84/`.
- **PennyLane (`pennylane`):** Not imported or called anywhere in `from_scratch/` or `frontend/`. Replaced by `from_scratch/models/quantum_circuit.py` (`V4ParameterizedCircuit`) and `from_scratch/training/quantum_gradients.py` (`parameter_shift_vjp`).
- **SciPy (`scipy`):** Not imported or called anywhere in `from_scratch/` or `frontend/`. Replaced by `from_scratch/statistics/special.py` (Lanczos log-gamma, Lentz regularized gamma-Q, erfc), `distributions.py` (Acklam + Newton normal quantile), `confidence.py` (Wilson interval), and `hypothesis_tests.py` (Lentz incomplete beta, Student-t CDF/quantile, exact DP Wilcoxon signed-rank). Note that even standard-library `math.erfc` and `math.lgamma` were removed in Phase 9.
- **scikit-learn (`sklearn`):** Not imported anywhere in `from_scratch/` or `frontend/`. Phase 11 regression baselines (`_linear_train`, `_mlp_train` in `from_scratch/defensive/baselines.py`) use explicit NumPy gradient descent and manual ReLU backprop + Adam.

---

## 3. Environment Separation & Machine Package Presence Notice

On the audit workstation (`Python 3.11.9`, Windows), the active global Python environment contains all packages from both `requirements.txt` (`torch 2.5.1+cu121`, `qiskit 2.6.0`, `qiskit_aer 0.18.0`, `pennylane 0.45.1`, `scipy 1.17.1`, `sklearn 1.9.1`, `numpy 2.4.6`) and `frontend/requirements.txt` (`streamlit 1.65.0`, `matplotlib 3.11.2`).

As documented in `docs/final/FINAL_VALIDATION_REPORT.md` and `docs/from_scratch/VALIDATION_RESULTS.md`:
- Presence of these packages on the host machine is required **only** to execute the preserved original 217-test suite (`tests/test_*.py`), the isolated reference parity tests inside `tests/from_scratch/*_reference_parity.py` and `test_phase7b_reference.py`, and the optional `tools/from_scratch/inspect_reference_checkpoints.py` CLI.
- Phase 9 verified in an isolated clean Python 3.11 virtual environment containing **only `numpy 2.4.6`** (with Torch, Qiskit, Aer, PennyLane, SciPy, scikit-learn, TensorFlow, JAX, and Autograd absent) that all `from_scratch` production modules imported and all 11 CLI/standalone math commands passed.
- **Frontend isolation:** `frontend/requirements.txt` contains only `streamlit>=1.50,<2.0` and `matplotlib>=3.8,<4.0`. `frontend/pages/02_quantum_gates_states.py` uses `matplotlib.pyplot` solely for rendering the 3D Bloch sphere wireframe; all quantum math in `frontend/` calls `from_scratch/` via `frontend/adapters/core.py` or directly from `from_scratch.*`.

---

## 4. Reference-Only Parity Tests vs. Production Modules

The following test files inside `tests/from_scratch/` import external reference libraries solely to assert numerical parity against the preserved original baseline:
- `test_reference_parity.py`, `test_noise_reference_parity.py`, `test_bb84_reference_parity.py` $\to$ `qiskit`, `qiskit_aer`, `pennylane`
- `test_cgan_reference_parity.py`, `test_qgan_reference_parity.py`, `test_phase7b_reference.py`, `test_sampling.py` $\to$ `torch`, `pennylane`
- `test_statistics.py` $\to$ `scipy` (for `test_project_owned_special_functions_against_scipy` and benchmark parity fixtures)

These imports are strictly confined to test suites and never enter `from_scratch/` or `frontend/`.


## 5. Quantile Correction Dependency Boundary

The manual percentile implementation is `from_scratch/statistics/quantiles.py:10`; its production use is in `from_scratch/defensive/baselines.py`. No production `np.quantile` call remains. The NumPy implementation is imported only as an oracle in the eight-test module `tests/from_scratch/test_quantiles.py`. Basic NumPy array conversion and validation remain core dependencies as documented above.
