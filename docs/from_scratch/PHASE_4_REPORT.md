# Phase 4 Report: Mathematical Statistics and Dataset Pipeline

## State and preservation

- Starting branch/commit: `from-scratch-implementation` at `bc8995935cc92a15ea758bdb964c148fa205d02a` (Phase 3).
- Prior phase checkpoints: Phase 1 `0f6951aaa8a01075da387f8f4b05f6455cd6cc1a`; Phase 2 `583109a03d95f8a6a66f246991c1e069a5011440`; Phase 3 `bc8995935cc92a15ea758bdb964c148fa205d02a`.
- Before implementation verification: original suite 217/217 passed; Phase 1–3 suite 64/64 passed.
- Work is isolated in `C:\Users\lenovo\BB84_QGAN_from-scratch-implementation`. The original `main` checkout's five modified cGAN files and untracked `complete_hardcoded_pipeline.py` remain untouched.
- Frozen training datasets, checkpoint files, evaluation outputs, and paper were read-only throughout; no dataset generation or training ran.

## Original architecture inspected

`src/dataset/statistics.py` manually implements Wilson score bounds, feasibility partitioning, and pass/abort Wilson frequencies, but obtains general normal quantiles from `scipy.special.erfinv` (with fixed 90/95/99% values and an approximation fallback). The generator uses the two-sided 95% Wilson interval, feasibility inequalities (U\le Q_{budget}), (L>Q_{budget}), and an independent sample abort rule `qber_test > q_budget`.

`src/dataset/schema.py` provides the versioned dataclass/JSON schema and serialization. `src/cgan/dataset.py` maps record conditions to two observable features and policies to five masked features, filters by partition/feasibility/Null policy, and uses `exp(info_gain/tau)` with a `1e-4` temperature floor. PyTorch supplies Dataset, DataLoader, and replacement WeightedRandomSampler. `src/cgan/normalization.py` uses float32 Torch operations for raw, z-score, and min-max transforms; population statistics; a `1e-6` standard-deviation/range floor; and no clipping. Defaults are fixed C01–C16 training values. The user-owned local edits to these files were inspected read-only; their mathematical behavior is preserved.

`experiments/benchmark_baselines.py` uses SciPy paired t-tests, Student-t quantiles, and Wilcoxon signed-rank (`zero_method="wilcox"`, two-sided). The manual benchmark routines reproduce the zero-variance shortcut, rank ties/zeros, and SciPy auto-mode exact/asymptotic split. SciPy remains only in reference tests.

## Frozen data inventory

Counts were read from actual JSON records and cross-checked with declared metadata:

| Dataset | Records | Train | Validation | Test | Conditions / attacks / seeds |
|---|---:|---:|---:|---:|---|
| `results/full_training_dataset.json` | 1,152 | 768 | 192 | 192 | 24 / 16 / 3 |
| `results/full_training_dataset_v2.json` | 2,304 | 1,920 | 192 | 192 | 48 / 16 / 3 |

The original file has 16 train conditions (C01–C16), four validation (C17–C20), and four test (C21–C24). V2 adds 24 train-only conditions C25–C48, so it has 40 train conditions plus the same 4+4 validation/test conditions. Each condition has 16 attack configurations and three simulation seeds (48 records per condition). Both files have unique sample IDs, consistent container totals, and no partition-overlap or condition-group leakage. V2 family counts are Null 144, Probe 1,008, PIR 1,152.

Each record has `sample_id`, `condition_id`, `attack_id`, `attack_family`, `attack_parameters`, `condition`, `raw_observation`, `derived_evaluation`, and `metadata`. The condition fields are condition ID, `p_depol`, `q_env`, `q_budget`, `gamma_noise_hat`, `sigma_calib`, calibration count/seed fields, and optional `partition`. Raw fields preserve transmitted/sifted/test/key counts, overall and per-basis error/QBER values, Eve information gain, and `protocol_abort`. Derived fields preserve Wilson center/bounds/margin, confidence, feasibility category, budget margin, and strict stealth flag. Metadata preserves simulator/Alice/Bob seeds, generator version, UTC timestamp, and execution duration.

The input order is `[q_budget, gamma_noise_hat]` (2); policy target order is `[w_PIR, w_Probe, w_PIR*alpha, w_PIR*beta, w_Probe*theta_norm]` (5); info gain is one scalar. The physical `p_depol` and `q_env` fields do not enter the model condition vector. Existing partitions are retained; no new splits were made.

Normalization defaults remain the source C01–C16 values: means `[0.08, 0.013625]`; population standard deviations `[0.021213203435596427, 0.010833613779344410]`; ranges `[0.05,0.11]` and `[0.0,0.036]`. Fitting only on v2 training records yields means approximately `[0.08,0.013625]`, population standard deviations `[0.018165902124585066,0.011905224693385612]`, and the same min/max. The implementation preserves the source defaults and only uses newly fitted values when explicitly requested with train-partition records.

## Feasibility sensitivity

On every frozen record, the manual Wilson lower/upper bounds and center/margin equal the original reference at float64 precision; all 2,304 v2 serialized feasibility labels recompute exactly. The Phase 3 pooled QBER gap was 0.00976045. Applying that fixed offset to the frozen v2 sample QBERs with each original (n_{test}) and (Q_{budget}) changes 347 labels for the positive shift and 296 for the negative shift. This shows that sampling changes of that scale can affect records near boundaries. It does not indicate a mathematical implementation mismatch: identical ((k,n,Q_{budget})) tuples classify identically. The perturbation is a sensitivity scenario, not a prediction of actual research label changes.

## Implemented modules

`from_scratch/statistics/` contains standard normal CDF/quantile, Wilson intervals, feasibility/abort decisions, empirical pass/abort intervals, regularized incomplete beta, Student-t CDF/quantile/tails, paired t/CI/effect summaries, and exact/asymptotic Wilcoxon signed-rank calculations. `from_scratch/dataset/` contains the schema validator, read-only loader/metadata inspection, canonical NumPy feature mapping, fixed/train-only normalizer, partition integrity checks, weighted sampling, policy datasets, and batch iterator. `from_scratch/demo_phase4.py` supplies a fixed synthetic integration path.

All production functions use Python and NumPy. PyTorch, SciPy, and original project routines appear only in isolated parity tests.

## Verification results

### Test suites

| Suite | Passed | Failed | Errors | Skipped |
|---|---:|---:|---:|---:|
| Original reference suite (before Phase 4) | 217 | 0 | 0 | 0 |
| Original reference suite (after Phase 4) | 217 | 0 | 0 | 0 |
| Phase 1 | 28 | 0 | 0 | 0 |
| Phase 2 | 23 | 0 | 0 | 0 |
| Phase 3 | 13 | 0 | 0 | 0 |
| Phase 4 | 24 | 0 | 0 | 0 |
| Combined from-scratch suite | 88 | 0 | 0 | 0 |

Phase 4 and combined suites use the root `tests/from_scratch` discovery. The benchmark comparison test compares every returned field at `1e-12` numerical tolerance to accommodate floating point evaluation order; rounded source fields remain equivalent.

### Numerical parity

- Normal CDF max absolute error vs. SciPy: `1.39e-17`; inverse quantile: `1.78e-15`.
- Student-t CDF max absolute error: `2.22e-15`; quantile: `4.02e-13`.
- Wilson center, bounds, and margin: exactly equal on all 2,304 records from both frozen datasets; feasibility labels equal on every record.
- Raw, z-score, and min-max normalized inputs and their inverse transforms match Torch reference values exactly on compared float32 outputs. Float32 round-trip maximum errors: `1.86e-9` (z-score), `9.31e-10` (min-max).
- Policy arrays, sample weights, and fixed-index batches match; normalized sample probabilities differ by at most `2.78e-17`.
- Weighted sampler fixture probabilities `[0.1, 0.2, 0.7]`; in 100,000 seeded draws observed frequencies were `[0.09948, 0.20092, 0.69960]` (maximum absolute deviation `0.00092`, within the test's five-standard-deviation bound).
- Paired t-test p-value maximum difference from SciPy on the benchmark fixture was approximately `7.2e-16`; Wilcoxon statistic and p-value matched. The manual wrapper reproduces the source rounding and zero-variance behavior.

### Data and artifact integrity

Both frozen datasets were loaded read-only, schema-validated, and checked for IDs, partition separation, and condition grouping. SHA-256 remains `07c03e810470b3376eb48c51c13138dcf347d915f78e911f74a81e96f27cfb80` for `full_training_dataset.json` and `1af48dcb4a2e8926be580c31be83700cf6e1e3d83742e29f51cf80ba6e88c423` for v2. All 15 previously recorded frozen dataset, checkpoint, result, and evaluation artifact hashes matched with zero mismatches. The documented missing checkpoint-path discrepancy remains unchanged.

The original `main` checkout remains at its existing branch and commit with the same five modified tracked cGAN files and one untracked user script; Phase 4 was confined to the isolated worktree. `git diff --check` passed. The Phase 4 demo ran while an import guard rejected Qiskit, Qiskit Aer, PennyLane, PyTorch, SciPy, and scikit-learn; all values were calculated dynamically.

### Files added

- `from_scratch/statistics/{__init__.py,distributions.py,confidence.py,hypothesis_tests.py}`
- `from_scratch/dataset/{__init__.py,schema.py,loader.py,normalization.py,partitioning.py,sampling.py,batch_iterator.py}`
- `from_scratch/demo_phase4.py`
- `tests/from_scratch/{test_statistics.py,test_dataset_schema.py,test_dataset_loader.py,test_normalization.py,test_sampling.py,test_dataset_reference_parity.py}`
- `docs/from_scratch/{PHASE_4_REPORT.md,STATISTICS_AND_DATASET_MATHEMATICS.md}`

The production `from_scratch` package imports only the standard library, NumPy, and other `from_scratch` modules. Reference frameworks are used only in test modules.

Standalone command:

```powershell
python -m from_scratch.demo_phase4
```

The demo calculates its interval, classification, features, transformations, and batch from synthetic inputs at runtime; it does not read/write or regenerate frozen datasets.

## Retraining, limitations, and next phase

No retraining, frozen-data regeneration, or reevaluation of saved experimental outputs is required for this infrastructure-only phase. Neural models were not integrated or modified. Before a later manual GAN implementation is used to reproduce research claims, its learned pipeline and benchmark outputs will need regression evaluation against stored checkpoints and evidence.

Known limits are documented in the mathematics note: source-specific statistical procedures are supported, while no general-purpose statistics package is being built; paired comparison and Wilcoxon match the current benchmark's scalar paired workflow; the data path intentionally reads schema 1.0.0 only and does not migrate or write datasets. Recommended Phase 5 scope is mathematical classical/quantum GAN layers and forward-pass equivalence; do not begin it before Phase 4 review.
