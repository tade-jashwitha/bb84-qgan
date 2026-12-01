# Remaining Implementation Gaps & Audit Clarifications

This document lists all verified technical boundaries, remaining higher-level library primitives, analytical shortcuts, and research-lineage gaps discovered during the Phase 16 compliance audit (`4bffe1282a4042c9f6dde7d3e86feb4fd204bac1`).

---

## 1. NumPy & Category C Boundary Items in `from_scratch/` and `frontend/`

1. **NumPy Dependency Remains:** `from_scratch/` imports `numpy` in 46 of 72 files. Complete library independence (strict pure Python with zero third-party packages) does **not** hold and must not be claimed.
2. **`np.linalg.norm` in Synthetic Demo Summary (`from_scratch/pipeline.py:130–131`):**
   - `run_demo()` calls `np.linalg.norm` twice to summarize the L2 norm of Adam's first-moment tensor (`g_first_moment_norm`, `d_first_moment_norm`).
   - Meanwhile, the training modules (`clip_grad_norm` in `training/gradient_utils.py:42` and `_unit` in `models/layers.py:76`) already compute vector/global L2 norms manually without `numpy.linalg`.
   - **Impact:** Zero effect on production math or training; easily replaceable with `math.sqrt(float(np.sum(m * m)))` if faculty requires zero `numpy.linalg` calls.
3. **`np.argsort` in Wilcoxon Signed-Rank Test (`from_scratch/statistics/hypothesis_tests.py:97`):**
   - Uses `np.argsort(absvals, kind="mergesort")` to rank non-zero absolute differences. Python's built-in `sorted(range(n), key=...)` is a trivial standard-library alternative if required.
4. **Resolved: explicit Phase 11 percentile routine (`from_scratch/statistics/quantiles.py:10`):**
   - `linear_quantile` replaces the former NumPy calls. Eight isolated reference tests and exact direct-observation metric comparisons verify the correction. No production quantile gap remains; see the compliance report for the supported domain.
5. **`np.histogram` in Frontend (`frontend/pages/07_defensive_dataset.py:23`):**
   - Used solely to bin 360 observed QBER values into 20 intervals for a Streamlit bar chart; isolated outside `from_scratch/`.
6. **NumPy `Generator` (`PCG64`) Distribution & Resampling Methods:**
   - `sample_categorical` (`math/probability.py`) and `sample_indices` (`dataset/sampling.py`) implement inverse-CDF categorical sampling using only `rng.random()`.
   - However, `rng.normal()` (`defensive/baselines.py:34–35`, `training/demo.py:53`), `rng.standard_normal()` (`models/qgan.py:17`, `pipeline.py:89`), `rng.uniform()` (`models/parameters.py:65–66`), `rng.choice()` (`defensive/baselines.py:111`), and `rng.permutation()` (`dataset/batch_iterator.py:33`) invoke NumPy's `PCG64` distribution/shuffle routines rather than explicit Box-Muller or Fisher-Yates loops.

---

## 2. Algorithmic Scope & Analytical Shortcuts

1. **`controlled_rotation_eve_basis` Analytical Z-Basis Return (`from_scratch/bb84/attacks.py:69–75`):**
   - Returns `np.eye(2, dtype=np.complex128)` directly rather than solving a $2\times 2$ eigenvalue problem dynamically.
   - **Mathematical validity:** For `ControlledRotationModel`, $\rho_{E|0} = \text{diag}(1,0)$ and $\rho_{E|1} = \text{diag}(\cos^2\theta, \sin^2\theta)$, so $\rho_{E|0} - \rho_{E|1} = \text{diag}(\sin^2\theta, -\sin^2\theta)$ is strictly diagonal in the $Z$-basis for all $\theta$. It is **not** a bug or fabricated output for CR probes, though passing an arbitrary non-diagonal probe unitary would require computing the $2\times 2$ eigenvectors explicitly (closed-form $2\times 2$ eigendecomposition is straightforward because `linalg.py` already computes closed-form $2\times 2$ eigenvalues).
2. **PSD Validation Dimension Cap (`from_scratch/math/linalg.py:78–79`, `density.py:73–74`):**
   - `is_positive_semidefinite` and `validate_density(..., check_positivity=True)` support up to $4 \times 4$ matrices (1 and 2 qubits) via closed-form $2\times 2$ eigenvalues and Leibniz principal minors (`permutations`), raising `NotImplementedError` for dimension $> 4$. General $n$-qubit eigendecomposition (e.g., Jacobi/QR) is intentionally omitted.
3. **Gate & Circuit Scope:**
   - `from_scratch/quantum/` supports 1- and 2-qubit gates (`I, X, Y, Z, H, RX, RY, RZ, CNOT`, probe unitaries); `V4ParameterizedCircuit` is fixed to 2 qubits (`n_qubits=2`) and assumes each rotation parameter appears once per forward pass (`parameter_shift_vjp`).
4. **Statistical & Loss Boundaries:**
   - `conditional_mutual_information` (`bb84/metrics.py`) computes uncorrected plug-in CMI (does not include a standalone 100-permutation bias-adjustment module inside `from_scratch/`).
   - `physical_objective_v5` treats `condition` and `qber_target` as fixed constants w.r.t. generator gradients, matching the preserved `src/qgan/physical_objective_v5.py` contract.

---

## 3. Excluded Production Training & Policy-Engine Paths

1. **No Full-Scale Retraining Loop in `from_scratch/`:** `from_scratch/training/step.py` implements `controlled_v5_step` for controlled synthetic updates and verification; a full multi-epoch `train_cgan` / `train_qgan_v5_physical` orchestrator reading `full_training_dataset_v2.json` and writing `.pt` checkpoints was intentionally omitted to avoid altering or overwriting frozen research checkpoints.
2. **No Runtime `cGANPolicyEngine` (`src/cgan/policy_engine.py`) in `from_scratch/`:** Consistent with defensive security constraints (no new adaptive attack-generation tools), `from_scratch/` implements forward models and backward math for reproducibility parity without re-implementing the runtime K=16 attack selection engine.
3. **Legacy Torch Checkpoint Converter Gap:** Available `.pt` files can be inspected via `tools/from_scratch/inspect_reference_checkpoints.py` (which uses optional `torch`), and their model weights map to `from_scratch` NumPy models in parity tests, but automated Torch-to-NPZ optimizer-state migration is unvalidated (`VALIDATION_RESULTS.md:80`).

---

## 4. Scientific, Lineage & Security Applicability Gaps (Preserved)

1. **Historical Checkpoint Selection Discrepancy:** `results/qgan_v5_checkpoint_selection.json` references an absent `checkpoints/qgan_v5_full_50epochs_seed42/qgan_v5_epoch_008.pt` path/hash, whereas the available frozen QGAN checkpoint is `checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt` (`F4374EA1...`). Preserved unaltered.
2. **Missing Standalone 160-Run Benchmark Reproduction Script:** Preserved from `README.md` / Phase 10 audit; `experiments/` lacks a single turnkey script regenerating all 160 `FINAL01`–`FINAL08` trials + 100-permutation audit from scratch.
3. **Phase 11 Direct-QBER Finding:** On the Phase 11 benign-channel dataset (`360` records), direct observed QBER (`MAE 0.00605` test / `0.00550` held-out) outperforms ridge regression (`0.00704` / `0.00604`) and NumPy MLP (`0.04297` / `0.03676`), demonstrating no learned-estimator advantage on that task.
4. **Phase 13 & Phase 14 Security Boundaries:** Phase 13 provides descriptive binomial Wilson intervals only; Phase 14 evaluates a single caller-supplied feasible allocation of TLGR (2012) Eqs. S3–S4 under unverified simulator assumptions. Neither certifies QKD security (`certified: False`), and independent cryptography expert review has not been performed.
5. **Frontend Visual Acceptance:** `frontend/` has passed AppTest smoke/adapter tests (`8/8`) and loopback HTTP checks, but automated browser/screenshot viewport inspection was not available (`FRONTEND_VISUAL_VALIDATION.md`).
