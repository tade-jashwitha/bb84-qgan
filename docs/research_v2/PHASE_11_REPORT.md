# Phase 11 report: independent defensive dataset and classical baselines

Date: 2026-11-30
Branch: `research-enhancement-v2`
Base commit: `a7b2011bd0c8a20e1c6fd64367791c7f3e5c0cfd`
Worktree: `C:\Users\lenovo\BB84_QGAN_Publication\.research-worktrees\research-enhancement-v2`

## Objective and Phase 10 findings addressed

This phase establishes a separate synthetic defensive benchmark for estimating expected ordinary-channel BB84 QBER from Alice/Bob's observed finite counts. It does not produce attack configurations, policies, adaptive strategies, or attack labels. It does not interpret channel class as adversary presence/absence.

The implementation responds to Phase 10 findings as follows:

- The overlapping legacy v1/v2 datasets remain untouched and are excluded from Phase 11.
- A new generator uses deterministic whole channel-configuration groups and an independent three-seed schedule, avoiding the four-group legacy test limitation.
- Statistical estimates and confidence intervals are tested before machine learning; the direct observed statistic is the best evaluated estimator.
- Dataset version, schemas, software provenance, deterministic seeds, partitions, hashes, and explicit limitations are recorded.
- No performance, QKD security, physical generalization, or quantum-advantage claim is made.

All 12 Phase 10 documents were read before implementation. The Phase 10 roadmap's prerequisites about a simulator-defined defensive observation task and independent grouped partitions were addressed synthetically. Physical data governance, an external device/site, and a finite-key protocol profile remain outside this phase.

## Dataset and quality

Dataset version **1.0.0** contains **360** records from **120** deterministic scenario groups and six benign channel categories: ideal, depolarizing, amplitude damping, phase damping, thermal relaxation, and a supported depolarizing+amplitude+phase damping combination. It spans **512, 2,048, and 4,096** transmitted signals per run. There are 216 training, 54 validation, 54 test, and 36 held-out-condition records (72/18/18/12 groups). Each scenario uses three distinct simulation seeds. The held-out channel conditions are disjoint configurations within the same designed parameter support; this is not an external or stronger-noise distribution shift.

The 16 learner inputs are observed counts, QBERs, and overall/basis Wilson bounds. The target is the channel-map expected mean QBER computed from the Kraus operators. Hidden category and channel parameters remain evaluation-only. No target or channel parameters are model features.

The quality audit found 360 unique record IDs, 360 unique simulation seeds, no exact duplicate records, and 359 unique observed feature vectors (one pair of independent runs shares a naturally repeated sufficient-statistic vector). No feature-vector tie crosses partitions. There are no missing/nonfinite values, invalid probability or count ranges, inconsistent overall/basis QBER or Wilson metadata, unbalanced basis count totals, scenario-group split overlap, or target leakage. Scaling is fitted only on the training set. The final dataset SHA-256 is recorded in `results/defensive_v1/manifest.json` and must agree with the reproducibility check below.

## Baselines and mathematical implementation

The evaluated models are a training-mean constant prior, direct observed QBER \(k/n\), ridge linear regression, and a small 16→8 ReLU→1 MLP. The constant and direct statistic have zero trainable parameters; ridge has 17; the MLP has 145.

Core algorithms use Python and NumPy. Ridge minimizes regularized MSE using an explicit full-batch gradient and 1,200 fixed updates. The MLP uses explicit MSE gradients, ReLU backpropagation, and Adam moment/bias-correction updates. Its learning rate is 0.006; validation chooses among 150, 400, or 900 epochs for each predetermined initialization seed (11, 29, 47). Standardization uses training-only means and scales. No high-level framework is used by production baselines.

## Results

The predeclared primary metric is MAE against the exact simulator expectation. On the 54-record held-out test partition:

| Baseline | Parameters | MAE | RMSE | Bias | MAE, test minus train |
|---|---:|---:|---:|---:|---:|
| Training constant prior | 0 | 0.08156 | 0.10606 | -0.06096 | 0.04180 |
| Direct observed QBER | 0 | **0.00605** | **0.00999** | 0.00069 | 0.00003 |
| Ridge regression | 17 | 0.00704 | 0.01070 | -0.00061 | 0.00102 |
| MLP, mean over 3 seeds | 145 | 0.04297 | 0.06953 | -0.00514 | 0.02756 |

The group-bootstrap 95% MAE intervals are [0.00364, 0.00861] for the direct estimate and [0.00514, 0.00910] for ridge. MLP seed-specific test MAEs are 0.04916, 0.04815, and 0.03161. All three seeds selected 900 epochs using validation data; the unfavorable learned-model results are retained.

On 36 held-out channel-condition records, direct QBER MAE is 0.00550 (group-bootstrap interval [0.00253, 0.00850]); ridge is 0.00604; and MLP mean MAE is 0.03676. The direct estimator remains best. Its 95% Wilson interval covers the simulator expectation in 52/54 test records (96.3%) and 35/36 held-out-condition records (97.2%). Test coverage by sample size is 13/14 (512), 18/19 (2,048), and 21/21 (4,096). Mean interval widths decrease with signal count. These denominators are small, so the empirical coverage is imprecise.

The full generation run took about **9.5 CPU minutes** in the recorded Windows, Python 3.11.9, NumPy 2.4.6 environment; fitting the selected baseline set took **1.84 CPU seconds**, including the validation epoch grid. Trainable counts and train/inference timings are included in `baseline_results.json`. Readable calculated figures are `test_mae.png` and `interval_coverage.png`.

## Reproducibility and integrity

The configuration uses named SeedSequence streams and distinct seeds for each scenario replicate; the manifest records the RNG mapping, root seeds, software versions, source/generator/engine hashes, configuration hash, and data hash. Pilot generation (120 records at 128 signals) completed first and exercised the schema. The full configuration was regenerated in memory and its canonical JSONL SHA-256 matched the saved manifest: `bc87d99433362ae83d2ad8494725b02562ae8be81596f63e465cf67e1aef23b7` (360/360 records).

The 15 frozen Phase 1 dataset/checkpoint/result hashes matched before and after Phase 11: **15/15, zero mismatches**. No original checkpoint, dataset, evaluation result, or manuscript was modified. Phase 9 source implementations remain unchanged. The original `main` worktree's five pre-existing modified CGAN files and untracked pipeline script remain present; the only Git metadata addition is a local exclude entry for the permanent research-worktree folder.

## Test results

- Original repository suite: **217 passed, 0 failed** (`python -m unittest discover -s tests -p 'test_*.py' -q`).
- Existing Phase 1–9 from-scratch suite: **139 passed, 0 failed** in the preserved `from-scratch-implementation` worktree at `4a70b6010f62f9726bc8b86714b782f8e3d4a345`.
- New Phase 11 focused tests: **10 passed, 0 failed** (`python -m unittest tests.from_scratch.test_phase11_defensive -q`). These cover schema/ranges, seed and generation reproducibility, partition/feature/target separation, train-only normalization, duplicate and leakage detection, regression/metric math, and NumPy-only execution.

Each suite is reported separately; the Phase 11 focused tests are not counted again in either existing-suite result.

## Limitations and next phase

This is one idealized simulator over a designed grid, with no physical device/site, loss/detector/source effects, calibration drift, composable finite-key proof, reconciliation leakage, or privacy amplification. Wilson coverage is descriptive, not a QKD guarantee. QBER does not identify a unique channel cause and cannot prove that an adversary is present or absent. The learned baselines did not beat the direct statistic.

Phase 12 should separately select and expert-review a published finite-key theorem for a fully specified protocol before any key-security calculation. A later defensive monitor may start with transparent counts and intervals, abstain outside its support, and evaluate drift using external device/session data if such data are authorized. This report does not start Phase 12.

## Completion record

**Phase 11 complete.** All required data-quality, reproducibility, baseline, and test checks passed. The final branch commit is reported in the completion message.
