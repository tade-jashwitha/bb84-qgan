# Research And Reproducibility

This consolidated reference replaces multiple development-era documents. Original local copies are preserved in the organization worktree but are not included as separate public files.


## Research evidence inventory

| Evidence class | What is supported | Source and configuration | Limit |
|---|---|---|---|
| Mathematical implementation correctness | Tested gates, states, channels, statistics, network operations, loss/gradient/optimizer paths in stated domains | Phase 9 `VALIDATION_RESULTS.md`, 139 from-scratch tests | Fixture/source-contract correctness, not arbitrary-domain verification |
| Reference numerical parity | Per-operation errors/tolerances against Torch, PennyLane, Qiskit/Aer and SciPy fixtures | Phase 9 validation table, dtype and fixture stated per row | Tolerance and implementation-specific; not independent scientific validation |
| Checkpoint-backed forward equivalence | Available cGAN E10 and physical QGAN E8 forward paths on mapped fixed batches | Phase 5/6/9 parity records and frozen checkpoint hashes | Does not establish missing checkpoint lineage or historical training reconstruction |
| Controlled gradients and optimizer | Manual VJPs, supported parameter shifts, BCE/MSE, clipping, Adam updates on fixed fixtures | Phase 7B/9 reports; Adam six-update comparison | Parameter-shift rule limited to supported occurrence pattern; Torch optimizer-state import not validated |
| Synthetic reproducibility | Seeded fixed pipeline exact repeat and new JSON+NPZ model/Adam state round-trip | `python -m from_scratch verify`, Phase 8/9 | Synthetic disposable model, not research training replay |
| Historical generative experiment | Stored cGAN/QGAN trials and ablation as reported in Phase 10 | Frozen CSV/JSON, 8 conditions × 10 trials for primary stored comparison | Simulated, narrow conditions; model/checkpoint lineage gaps; no QML advantage claim |
| Independent defensive benchmark | 360 records, 120 groups, 6 benign categories; test and heldout-condition MAE | Phase11 JSONL and baseline JSON; manifest; generator `phase11.1`; seeds 1729/2603/3911 | Heldout conditions remain within designed simulator support, not external device/site data |
| Conditional finite-key arithmetic | Formula arithmetic for a fixed synthetic input schema | Phase14 evaluator, TLGR 2012 Supp. Note 1 Thm 2 S3/S4 | No protocol transcript, assumption verification, key extraction, or certification |
| Unsupported claims | No proof of QKD security, external operational monitoring, quantum advantage, or physical generalization | Explicit limitations documents | Must remain stated as not established |

### Phase 11 exact score record

Target: simulator-computed expected mean benign-channel QBER; score: mean absolute error in probability units, not percent. Primary test split: 54 records / 18 whole scenario groups. Held-out-condition split: 36 records / 12 whole groups.

| Method | Test MAE | Held-out-condition MAE |
|---|---:|---:|
| Training-mean constant prior | 0.08156 | 0.07453 |
| Direct observed QBER | **0.00605** | **0.00550** |
| Ridge regression | 0.00704 | 0.00604 |
| NumPy MLP (3-seed mean) | 0.04297 | 0.03676 |

The exact source is `results/defensive_v1/baseline_results.json`; it records MAE/RMSE/bias, group bootstrap intervals, seed-specific MLP details, counts and runtime. The direct statistic beats learned baselines. No resplitting or model tuning was done in Phase 16.

### Original generative evidence

The Phase 10 audit describes the stored primary comparison: cGAN E10 mean empirical Eve-information 0.0444647 and QBER 0.031588, 80/80 simulator trials labeled feasible; QGAN V5 E8 mean empirical Eve-information 0.0668932 and QBER 0.040189, 78/80 feasible, across eight conditions and ten trials per condition. The paired condition-level bootstrap interval and sign-flip result appear in Phase 10. These are empirical simulator quantities under that saved protocol; feasibility is not a cryptographic guarantee. The ablation is small and not fully controlled.

### Reproducibility provenance

Dataset SHA-256: `bc87d99433362ae83d2ad8494725b02562ae8be81596f63e465cf67e1aef23b7`; source manifest: `results/defensive_v1/manifest.json`. Frozen-file expected/current matches and baseline Git object are checked by the Phase 15 adapter verifier and reported in Phase 16. Units/configuration and uncertainty are detailed in Phase 11 report and baseline JSON; do not convert MAE fractions into percentages without multiplying by 100 and labeling the unit.


## Scientific claims and limitations

### Supported statements

- The repository contains a tested, source-specific Python/NumPy implementation of the documented mathematical operations and seeded demos.
- Available mapped checkpoint forward values and controlled numerical/gradient/optimizer fixtures match their references within the recorded dtypes/tolerances.
- The frozen original simulated comparison and Phase 11 synthetic defensive benchmark have the values in the evidence inventory.
- For the Phase 11 task, observed QBER outperformed the tested learned estimators on test and held-out-condition groups.

### Claims explicitly not established

- No quantum advantage, improved generalization from quantum computation, or advantage over a fair/tuned classical model is established.
- No formal QKD security certification, composable key, privacy amplification, reconciliation, authentication protocol, or security theorem applicability is established.
- No independent hardware/site validation or external distribution-shift robustness is established.
- Full historical research training trajectory, missing QGAN selection checkpoint, or trained CNOT-free checkpoint is not independently reconstructed/available.
- No independent expert review or publication acceptance is claimed.

### Essential caveats

All project datasets and primary experiments are simulated. Historical datasets have overlap limitations and must not be pooled as independent replications. The two-qubit QGAN is classically simulated. Phase 11 held-out configurations stay in the generator's designed parameter support; the benchmark has one duplicated observed feature vector though no cross-partition feature ties. Wilson intervals are ordinary binomial confidence intervals, not composable QKD security bounds. The Phase 14 TLGR evaluator is synthetic-only, conditionally educational and always uncertified; the selected theorem's protocol premises are not verified. The original complete training trajectory has not been independently reconstructed. The trained CNOT-free checkpoint is unavailable.

### Language rules for reports and demonstrations

Say “empirical simulator result,” “synthetic demonstration,” “observed QBER,” or “conditional theorem arithmetic” as appropriate. Do not call a feasibility label a secure-key result, a Wilson interval a finite-key bound, or a benchmark score quantum advantage. Explain that NumPy is used as an elementary numerical dependency and that manually implemented means refers to the project's algorithmic operations, not absence of numerical libraries.


## Limitations, checkpoint lineage, and reproducibility

### What the evidence supports

1. **Architecture-level mathematical equivalence:** source-specific forward equations, unitary/channel maps, statistical routines, and supported manual derivatives are implemented and compared to framework references on stated fixtures.
2. **Available checkpoint-backed forward equivalence:** the available cGAN and physical QGAN files map into the manual forward models by verified parameter names/shapes/dtypes, and fixed-batch outputs match within phase-specific float tolerances.
3. **Controlled gradient/optimizer equivalence:** fixed-input/mask/parameter gradients and Adam updates match Torch/PennyLane references for supported paths; synthetic updates exercise the original V5 objective/order.
4. **Historical training reproduction:** **not established**. Available optimizer dictionaries have not been fully mapped into NumPy Adam and no full training trajectory was resumed or matched.
5. **Independent research-performance reproduction:** **not established**. No independent attack search, production-scale experiment, reevaluation, or retraining was run in this project phase.

These are separate claims. A pass at one level does not imply a pass at a later level.

### Checkpoint provenance

- The available `checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt` hash is `f4374ea1e05f4218ce5a48712d7a439ae3a51b6181904afaf027b1199a6155c9`; this is the hash/path recorded in `results/cgan_vs_qgan_v5_cpu_benchmark.json` for the available physical-run QGAN E8 checkpoint.
- `results/qgan_v5_checkpoint_selection.json` points to `checkpoints/qgan_v5_full_50epochs_seed42/qgan_v5_epoch_008.pt` and a different hash. That file is absent. The two metadata records are not interchangeable.
- The physical checkpoint metadata names `checkpoints/qgan_v4_dataset_v2_run1/qgan_v4_epoch_010.pt` as its V4 warm start; that warm-start file is absent.
- The trained no-entanglement checkpoint is absent. The CNOT-free architecture was checked with independent/source-compatible parameter initialization; no trained-checkpoint result is claimed for it.
- Both available `.pt` checkpoints contain Torch generator/discriminator optimizer state dictionaries. Phase 7/8 did not establish tensor-name mapping, moment-state equivalence, per-parameter step semantics, or resumed trajectory equality in NumPy Adam.
- The JSON+NPZ checkpoint is a new safe format for NumPy models. It does not read, convert, or substitute research `.pt` checkpoints.

### Reproducibility

`create_rng_streams` derives named streams from a root `SeedSequence`; the integrated Phase 8 demo records seed, effective model seeds, engine child seeds, NumPy/Python versions, configuration, git commit and input provenance. Same seed/config repeats bit-for-bit in the same Python/NumPy environment. Framework RNGs have different algorithms, so stochastic parity uses independent seeds and statistical acceptance, not identical sample strings.

Direct model/protocol constructors that are called without an injected seed or generator intentionally use NumPy's default RNG and are not deterministic. For reproducible runs, provide the seed/RNG explicitly. The test suite uses fixed input arrays, fixed masks/uniforms or named streams as appropriate.

### Supported scope and limits

- Statevector simulation has exponential `2^n` storage and is intended for the small circuits in this project; the QGAN uses exactly two qubits.
- The custom PSD test is limited to dimension four. It rejects larger matrices rather than depending on an eigensolver.
- Noise, attacks, benchmark statistics, and dataset schema are source-specific; this is not a general quantum or statistics library.
- Dataset reader validates schema `1.0.0` and preserves existing partitions; it is not a schema migrator or dataset writer.
- The supported parameter-shift proof relies on the source circuit's single-occurrence Pauli rotations. It is not generalized to repeated parameter occurrences or arbitrary generators.
- The Gumbel hard argmax is discontinuous. The straight-through estimator is a defined surrogate gradient and is checked against the reference autograd convention, not centered finite differences through argmax.
- JSON/NPZ SHA-256 catches corruption but does not authenticate a checkpoint against malicious replacement of both files.
- Float32 forward parity can show small accumulation/casting differences. Comparisons always report dtype and use the pre-existing per-phase tolerance; tolerances were not enlarged to force passing results.

### Research preservation

The original main checkout's user changes remain at their recorded baseline; the implementation and documentation are on the isolated branch. Fifteen frozen checkpoint/dataset/result/evaluation artifacts are hashed against the Phase 1 manifest before and after final changes. No existing model was retrained, no dataset or result was regenerated, the paper was not edited, and no branch was pushed or merged.


## Phase 11 classical defensive baseline results

### Fixed task and protocol

The prediction target is the known Kraus-map expected mean QBER for benign channels. Each model receives the same 16 observed count/rate/interval features. There are 216 training, 54 validation, 54 untouched test, and 36 held-out-condition records. Test data did not select hyperparameters. Metrics use scenario-group bootstrap intervals (1,000 resamples, fixed seed 73). The three MLP initialization seeds are retained individually.

### In-range independent test groups

| Baseline | Parameters | MAE | RMSE | Bias | Group-bootstrap 95% interval for MAE |
|---|---:|---:|---:|---:|---:|
| Training constant prior | 0 | 0.08156 | 0.10606 | -0.06096 | [0.05510, 0.11391] |
| Direct observed QBER \(k/n\) | 0 | **0.00605** | **0.00999** | 0.00069 | [0.00364, 0.00861] |
| Ridge linear regression | 17 | 0.00704 | 0.01070 | -0.00061 | [0.00514, 0.00910] |
| Small MLP, mean across 3 seeds | 145 | 0.04297 | 0.06953 | -0.00514 | Seed-level values below |

The MLP test MAEs for seeds 11, 29, and 47 are 0.04916, 0.04815, and 0.03161. Each selected 900 epochs on validation. The direct observed estimate is the strongest point-estimation baseline; neither learned model improves it on the fixed test groups.

### Held-out channel-condition groups

The held-out set is a set of disjoint channel configurations within the same designed parameter support, not an external-site or stronger-noise extrapolation.

| Baseline | MAE | RMSE | Bias | Group-bootstrap 95% interval for MAE |
|---|---:|---:|---:|---:|
| Training constant prior | 0.07453 | 0.10847 | -0.02038 | [0.03775, 0.12649] |
| Direct observed QBER | **0.00550** | 0.00895 | 0.00236 | [0.00253, 0.00850] |
| Ridge linear regression | 0.00604 | 0.00896 | 0.00221 | [0.00382, 0.00840] |
| Small MLP, mean across 3 seeds | 0.03676 | 0.07124 | -0.00374 | Seed-level values below |

MLP held-out-condition MAEs for seeds 11, 29, and 47 are 0.04914, 0.03658, and 0.02456. This run does not justify adding a learned model to the statistical estimator.

### Uncertainty and costs

The direct observed-QBER Wilson interval covered the known simulator expectation in 52/54 test records (96.3%) and 35/36 held-out-condition records (97.2%). By signal count, test coverage was 13/14 (92.9%) at 512, 18/19 (94.7%) at 2,048, and 21/21 (100%) at 4,096. Held-out coverage was 11/11, 16/16, and 8/9 for those sizes. Mean interval widths decreased with sample size (test: 0.06063, 0.03337, 0.02635; held-out: 0.04806, 0.02479, 0.01516). These small denominators make the empirical coverage imprecise; intervals remain descriptive and are not security bounds.

The test-minus-training MAE generalization gaps are 0.04180 for the constant prior, 0.00003 for observed QBER, 0.00102 for ridge, and 0.02756 for the mean MLP result. Signed-error quantiles are retained in the baseline results JSON.

The direct and constant rules have zero trainable parameters; ridge has 17 and the MLP has 145. The final dataset simulation took about 9.5 CPU minutes in the recorded Windows/Python 3.11.9/NumPy 2.4.6 environment. Baseline fitting took 1.84 CPU seconds in the measured run; MLP training across the three selected seeds took 1.02 seconds. Per-partition inference timings are recorded in the JSON results. These timings are local measurements and should not be generalized to another system.

### Interpretation

Observed finite-sample QBER with its denominator and Wilson interval is adequate for this narrow simulator-defined expected-QBER estimation task. Learned baselines do not improve the direct statistic. No model identifies the physical source of error, establishes that an adversary is present or absent, or provides formal QKD security. The experiment concerns one simulator and a designed grid; external validation remains open.

Figures generated from the evaluated records:

- [Test MAE by baseline](../results/defensive_v1/test_mae.png)
- [Wilson interval coverage by sample size](../results/defensive_v1/interval_coverage.png)


## Read-only dataset quality audit

### Inventory and recorded generation

| File | Rows | Conditions | Partition condition groups | Recorded environment |
|---|---:|---:|---|---|
| results/full_training_dataset.json | 1,152 | 24 | 16 train, 4 validation, 4 test | Python 3.11.9, Qiskit 2.6.0, Aer 0.18.0 |
| results/full_training_dataset_v2.json | 2,304 | 48 | 40 train, 4 validation, 4 test | Python 3.11.9, Qiskit 2.6.0, Aer 0.18.0 |

Both record 16 attack IDs and three seeds for each condition/attack pair, with 2,000 transmitted pulses per record. The condition metadata records calibration sample count 1,000. The dataset declares Aer CPU execution and also records that an RTX 3050 GPU was available; availability should not be confused with which computation used the GPU.

### Fields, missingness, duplicates, and integrity

The records have the same nine top-level fields: sample ID, condition ID, attack ID, attack family, attack parameters, condition, raw observation, derived evaluation, and metadata. The read-only scan found no missing required top-level field, nonfinite numeric value, duplicate sample ID within either file, or exact duplicate record within either file.

Nulls in family-specific attack-parameter fields are structural “not applicable” values, not missing QBER or channel observations. Future machine-learning pipelines must preserve this distinction and must not silently impute these nulls as zero.

All Phase 1 manifest hashes for the 15 frozen checkpoint/result artifacts matched. This audit did not rewrite or normalize either dataset.

### Design coverage and class mix

Across both versions, simulated depolarizing strength spans 0 to 0.07 at eight levels; the modeled environmental QBER spans 0 to 0.035 at eight levels; estimated noise spans 0 to 0.04; and the QBER budget spans 0.05 to 0.11. V1 uses three budget levels; v2 uses seven. The dataset contains 1,152 probabilistic intercept-resend rows, 1,008 unitary-probe rows, and 144 null rows in v2. This is the generated scenario mix, not a prior distribution over real-world channels or threats. It is not a balanced or representative field sample.

The QBER testing counts are about 476–511 per trial in the stored datasets. At this size, uncertainty is material and each error changes the observed proportion by roughly a few tenths of a percentage point. The existing Wilson labels are appropriate to the repository's feasibility convention but are not cryptographic finite-key bounds.

### Partition leakage and version overlap

Within each version, condition IDs are assigned to exactly one split. This prevents records from the same condition group from appearing in train and test simultaneously. The v2 test set contains only four condition groups, and all known attack IDs/families are represented across the splits. The design therefore evaluates held-out conditions under known simulated families; it does not test unseen devices, sites, attack families, or channel mechanisms.

A critical versioning result is that all 1,152 sample IDs from v1 also appear in v2. The 24 common condition IDs retain their v1 split assignments. V2 adds 24 condition groups to training while retaining the original four validation and four test groups. The common rows are identical in their substantive fields except for 360 tiny floating-point differences in empirical Eve-information values and regenerated metadata timestamps. V1 and v2 are not independent datasets. Combining them as independent observations would duplicate most of the evidence and understate uncertainty.

### Validity limits

- The data are generated by a simulator over a designed grid, not sampled from a deployment or independent physical QKD device.
- Only the repository's specified attack families and channel model are covered. Real detector behavior, source imperfections, loss, calibration drift, and implementation side channels are not represented comprehensively.
- Three simulation seeds per condition/attack and one fixed pulse count per record offer limited characterization of sampling and distribution uncertainty.
- The split is by condition, not by attack family, simulator, device, or site. It supports a narrow held-out-condition question only.
- The 2,304 v2 rows must not be described as a fully new dataset because half of its sample IDs are present in v1; the older condition groups also remain present.

### Recommended independent defensive dataset

Keep the current files frozen. For a later defensive-assessment study, define a new versioned dataset from independently specified channel configurations and independent random streams. Where ethically and operationally authorized, include separate simulator implementations or device/session measurements with explicit instrument calibration and provenance. Split by whole device/session and channel configuration before fitting or tuning. Reserve one untouched external site or simulator family for final evaluation. Publish the observation schema, raw counts, uncertainty, missingness rules, generator/version hash, environment, and a data card.

QDataSet is useful precedent for documented quantum-noise, characterization, and control datasets, but it is not a substitute for a BB84 QKD dataset or a finite-key security protocol.


## Phase 11 defensive dataset quality report

### Dataset and provenance

`results/defensive_v1/defensive_dataset_v1.jsonl` is version 1.0.0, generated only from benign channel models in the NumPy quantum engine. It contains 360 records across 120 deterministic channel-configuration groups and six channel categories. Each group has three independent simulation seeds. Transmitted signal counts are 512, 2,048, or 4,096. Partitions contain 216 train, 54 validation, 54 test, and 36 held-out-condition records (72/18/18/12 groups respectively).

### Automated integrity checks

The generator validation checks exact-record duplication, duplicate IDs, duplicate observed-feature vectors, shared simulation seeds, scenario-group partition overlap, invalid/missing fields, nonfinite values, probability and count ranges, basis-total reconciliation, metadata/version consistency, and input/target separation. The manifest stores record/config SHA-256, source commit, Python/NumPy versions, RNG method, seed schedule, sample sizes, and partition rule.

The generated data have 360 unique record IDs and 360 unique simulation seeds, and no exact duplicate records. One pair of records shares an identical 16-value observed feature vector (359 unique vectors); these are independent runs with different seeds and group IDs, not copied observations. No feature-vector tie crosses partitions. All 120 scenario groups stay within one split. There are no missing/nonfinite features, invalid probability/count values, or unreconciled basis counts. Hidden category, channel parameters, IDs, seeds, partitions, and expected-QBER target do not enter the 16 model features.

Normalization is fitted only from training features; validation data select only MLP epochs; test data are read once after selection. Statistical intervals, raw observations, and hidden simulation truth remain separate in the serialized record.

### Duplicate and leakage interpretation

Finite sufficient statistics are discrete, so independent simulator runs can occasionally produce identical feature vectors. The record ID, scenario group, seed, and full record remain distinct; the vector tie count is reported rather than inflated into extra synthetic copies. Cross-partition ties are checked separately and were zero. Legacy dataset v1/v2 overlap identified by Phase 10 is not imported, concatenated, or altered.

### Limits

Passing these software checks verifies internal consistency and separation of train/validation/test scenario configurations. It does not establish simulator independence, representativeness of physical channels, or external validation. The held-out-condition set uses configurations within the same designed parameter support and simulator.


## Phase 11 predeclared experimental evaluation protocol

### Primary endpoint

Predict the simulated benign channel's expected mean QBER \(q_*\) from the observed count/rate/interval features. Primary metric: mean absolute error (MAE) on independent scenario groups. Secondary metrics: RMSE, signed bias (prediction minus truth), scenario-group bootstrap 95% percentile interval for MAE, and empirical coverage/mean width of the observed 95% Wilson interval, overall and by transmitted-signal count. Coverage is assessed against the known simulator target. It is not formal security coverage.

### Partitions and tuning

Partitions are assigned by deterministic scenario group before any simulation result is generated: 12/3/3 groups per channel family for train/validation/test and 2 held-out channel-condition groups per family. All three simulation seeds for a scenario stay in its partition. All models receive the same observed features. Standardization uses training means and standard deviations only (zero-variance scales become 1). The constant prior uses the training target mean. Ridge settings are fixed in advance. MLP epochs are selected by validation MAE from the fixed grid for each of three fixed initialization seeds. Test and held-out-condition metrics are computed once after this selection. Held-out groups are disjoint configurations within the selected design support, not an external or stronger-noise test.

### Replication and uncertainty

Three independent simulation seeds per channel configuration capture finite-sampling variability. Three predetermined MLP seeds capture initialization/optimization variability. MAE uncertainty is summarized by resampling whole scenario groups (1,000 bootstrap draws; seed 73), not individual replicate records. MLP seed-level test results are all retained; no single best test result is selected. This is a simulator-based uncertainty summary, not uncertainty over real devices or sites.

### Compute and failed results

The generator reports elapsed CPU wall time; baseline fitting and inference costs are recorded. Parameter counts are analytical. Results and hashes are saved before documentation. The dataset, manifest, metrics and plots are retained even if a learner fails or underperforms. The historical attack-policy datasets, models, and paper are not read or modified. No quantum benchmarking is part of this phase.

### Decision rule

Direct empirical \(\hat q\) is sufficient for operational characterization if the learned models do not improve held-out group MAE and interval calibration in a stable way. Any apparent reduction in point error is bounded by the chosen simulator, grid, sample-size range, and repeated seeds. No result establishes channel attribution, adversary presence/absence, cryptographic security, or quantum advantage.


## Phase 11 limitations

- All observations are synthetic and come from one BB84/quantum-engine implementation; there is no physical QKD device, independent simulator, external site, or field calibration.
- The designed channel grid is not a probability model for deployment. Held-out groups are disjoint channel configurations within the selected parameter support, not a stronger-noise extrapolation or external validation set.
- The target is a channel-map expected bit error rate, not phase-error estimation, secret-key length, threat attribution, or a security decision.
- Wilson intervals assume binomial sampling for this descriptive use. They do not account for all protocol adaptivity and are not composable finite-key bounds.
- Basis sampling and sifting are simulated ideally. Loss, detector/source flaws, dark counts, drift, error-correction leakage, authentication, and privacy amplification are absent.
- Repeated identical sufficient-statistic feature vectors can occur naturally across independent runs. Their frequency and cross-partition count are reported; distinct seeds and group assignments are preserved.
- Three simulation seeds per scenario and three MLP initializations are modest. The MLP has a small fixed tuning grid and is not evidence of a broad model search.
- The target expectation is known analytically from the simulator. Consequently this benchmark evaluates recovery of a simulator quantity; a physical deployment target would itself require calibration and uncertainty.
- Existing legacy datasets have overlapping sample IDs and remain frozen and excluded. Phase 11 cannot repair or retrospectively make those data independent.
- No adversary policy or attack model is generated, optimized, classified, or evaluated. The results make no claim that observed ordinary-channel statistics prove an adversary's presence or absence.



## Reproducibility audit

### Six distinct levels of evidence

| Level | Meaning | Current status |
|---|---|---|
| 1. Mathematical correctness | Formula and numerical routines are correct on identities, boundary tests, and reference fixtures | Supported for documented Phase 1–9 scope |
| 2. Architecture equivalence | The NumPy model implements the source dimensions, parameter conventions, and forward path | Supported for documented source architectures |
| 3. Checkpoint-backed forward equivalence | Available saved model weights produce matching fixed-batch outputs in the manual implementation | Supported for the available cGAN E10 and physical QGAN E8 within recorded tolerances |
| 4. Controlled gradient/update equivalence | Fixed-input gradients and Adam updates match reference engines on supported fixtures | Supported for documented synthetic paths |
| 5. Historical training reproduction | The original sequence of initialization, optimizer state, batches, random streams, and epochs can be resumed and matched | Not established |
| 6. Independent scientific reproduction | Independent researchers reproduce the reported research performance with an independent run/design | Not established |

Passing one level does not imply the next.

### Inputs, data, and split provenance

The two checked datasets are schema 1.0.0 JSON generated with Python 3.11.9, Qiskit 2.6.0, and Qiskit Aer 0.18.0. The metadata describes 2,000 transmitted pulses per row, three seeds per condition/attack pair, and per-record simulator/Alice/Bob seeds and generator version 1.0.0. It records the Aer device as CPU and also records that a GPU was available. Dataset v1 has 24 condition groups; v2 has 48. Both retain condition-level train/validation/test grouping.

All 1,152 v1 sample IDs also occur in v2. The common rows match except for timestamps and tiny floating-point differences in some empirical information values. V2 adds 24 condition groups to training but retains the original four validation and four test condition IDs. These files are versions of overlapping data, not independent replications.

### Training and checkpoint provenance

The matched cGAN and physical QGAN scripts default to 10 epochs and batch size 8, set Python, NumPy, and Torch seeds to 42, and use Adam at learning rate 2e-4. The scripts do not save a full source snapshot or dependency lock for each training run. The QGAN script starts from a V4 E10 checkpoint that is absent. The physical QGAN E8 checkpoint is available and its hash matches the frozen CPU benchmark. The cGAN E10 checkpoint is available and its hash matches its recorded benchmark entry.

Available checkpoint hashes:

- cGAN matched E10: 79a91ec05ec7430b90c72e796e2f3d2ddd5ec2af2e88743e7e2282eb103a2263
- Physical QGAN V5 E8: f4374ea1e05f4218ce5a48712d7a439ae3a51b6181904afaf027b1199a6155c9

Missing or unresolved lineage:

- The V4 dataset-v2 E10 warm-start path recorded by the physical QGAN training script is absent.
- The selection manifest references a separate QGAN V5 50-epoch E8 checkpoint and hash; that file is absent and is not interchangeable with the available physical-run checkpoint.
- A trained no-entanglement checkpoint is absent.
- Torch optimizer state dictionaries exist in the available files, but name-to-parameter mapping, moment equivalence, step semantics, and resumed trajectory equality with NumPy Adam have not been verified.
- Only one matched training seed is recorded in the scripts. Ten evaluation trials per condition do not replace repeated independent training runs.

### Evaluation design and interpretation

The final saved comparison records eight conditions, ten trials per condition, and 2,000 pulses per trial. The stored paired analysis uses eight condition-level differences, a bootstrap interval, and a sign-flip p-value. It is not 160 independent condition samples. The README records the fixed condition plan and seed schedule, but no external preregistration record is present in this repository.

The follow-up conditions report explicitly says they were chosen after the exploratory ablation and were not a blinded independent test. The empirical plug-in conditional mutual information has a documented finite-sample positive bias; its permutation adjustment is described as exploratory and not unbiased. This uncertainty must remain attached to interpretation of the reported effect.

### Frozen artifact integrity

The Phase 1 manifest has 20 rows, of which 15 are the frozen checkpoint and result artifacts. The remaining five entries are pre-existing working-tree files and are outside that frozen evidence set. Rechecking the 15 frozen checkpoint/result paths in this Phase 10 worktree matched all 15 recorded SHA-256 values. No model, dataset, result, or paper file was written.

### Requirements for an independent reproduction

A future reproduction package should include a versioned source commit, exact data-generation configuration, a locked environment, raw and derived data provenance, all seeds and initialization metadata, full optimizer and scheduler state, checkpoint-selection rule, a scripted end-to-end analysis, hardware/runtime measurements, and a predeclared statistical plan. It should run multiple independent training seeds and evaluate once on condition groups that were never used for tuning. A separate site or independently implemented simulator would strengthen the replication.


## BB84-QGAN research gap analysis

### Research problem in the repository

The README frames the project as learning conditional policies for a simulated BB84 information-disturbance experiment. It motivates BB84 because the protocol turns certain interventions into measurable disturbance, and motivates a conditional GAN because the policy is conditioned on channel observations and a QBER budget. The hybrid QGAN replaces the classical generator with classical encoders, a small parameterized circuit, and a classical readout.

That is a research setup for simulation-based policy generation. It is not a deployed QKD security monitor, a proof of secrecy, or a quantum-computing speedup. The existing generator's information objective is about simulated Eve information; a larger value is not better security for Alice and Bob.

### What the repository demonstrates

| Area | Evidence in the checked repository | What it does not demonstrate |
|---|---|---|
| BB84 and channel mathematics | A source-specific simulator with ideal statevector/density operations, several channel maps, basis sifting, QBER, and selected Eve models | Physical-device behavior, all attack classes, or implementation security |
| Conditional GANs | A cGAN and a hybrid two-qubit QGAN produce the same source-shaped policy interface | That a GAN is necessary versus regression, search, or a rule-based method |
| QGAN forward and training mathematics | Two-qubit analytic probabilities, VJPs, parameter shift, and reference parity on stated fixtures | Hardware execution, asymptotic advantage, or superiority over a strong matched classical model |
| Stored model comparison | Eight channel conditions, ten trials per condition, 2,000 pulses per trial, and empirical outcomes from two frozen checkpoints | Generalization to new sites, devices, noise families, training seeds, or arbitrary protocols |
| Feasibility statistics | Wilson intervals and feasibility labels used under the repository's selected QBER-budget convention | A composable finite-key security statement or a distilled secret key |
| Reproducibility | Versioned datasets, seed fields, checkpoint hashes, reports, and frozen-artifact integrity | Complete optimizer-state migration or reconstruction of the full historical run |

### Research motivations: interpretation

BB84 is relevant because it gives a well-defined quantum communication protocol whose observable disturbance can be studied. A GAN is a proposed conditional policy generator; its presence is a modeling choice, not a result. A hybrid quantum-classical model is another candidate parameterization. It is scientifically meaningful to compare these choices only under a defined task, independent data, comparable optimization budgets, and uncertainty that reflects both training and evaluation variability.

The current problem is adversarial-policy research inside a controlled simulator. The proposed defensive module is a separate research question: can Alice and Bob detect reliability changes from their own observations, with calibrated uncertainty and conservative actions? The monitor must not use the existing attack-generating policy as its decision engine.

### Highest-priority gaps

1. **Evidence gap:** the current small two-qubit simulator is classically tractable. No quantum-hardware execution or quantum advantage is established.
2. **Comparison gap:** one cGAN and one QGAN checkpoint are compared, with a large parameter-count difference and a simulator runtime penalty. The stored CPU benchmark reports QGAN/cGAN latency ratios from about 5.1 to 448.7 depending on batch and mode. This does not control training compute, search budget, or repeated training seeds.
3. **Data gap:** the dataset is designed from a narrow simulated grid. It is not an independent sample of real channels or deployments.
4. **Security gap:** a Wilson upper bound against a configured budget is a statistical feasibility convention, not phase-error estimation under a composable proof.
5. **Lineage gap:** the QGAN warm-start named by its checkpoint metadata and the separate selection-manifest checkpoint are absent; optimizer state equivalence and a resumed trajectory are unverified.
6. **Document gap:** no manuscript file or bibliographic database is available in this checkout. The README describes a manuscript in preparation, so claims cannot be assessed against a submitted paper.

### Questions worth pursuing

- On independent channel observations, do simple statistical alarms already provide the required sensitivity and false-alarm control?
- Does a classical model improve on those predeclared statistical baselines after calibration and distribution-shift testing?
- Can a selected published finite-key theorem be applied to the exact protocol and data fields after accounting for its assumptions, sample size, and reconciliation leakage?
- Only if a meaningful defensive task remains after those steps: does a hybrid model improve a predeclared metric at a matched evaluation and compute budget, with no claim beyond that task?

### Verified facts versus proposals

Verified repository facts are summarized in REPRODUCIBILITY_AUDIT.md and DATASET_QUALITY_AUDIT.md. The defensive module, independent dataset, finite-key integration, benchmark gates, and interface described elsewhere in this directory are proposals. None has been implemented or experimentally evaluated.


## Scientific novelty assessment

### Assessment at the current evidence level

The repository combines established components: BB84 simulation, conditional GAN training, a variational circuit generator, a selected family of channel and intervention models, and statistical comparisons. The exact source-specific wiring may be useful as an application study. The Phase 1–9 NumPy implementation adds transparency and independent implementation evidence for the documented mathematical paths.

Those are useful engineering and reproducibility contributions. They are not, by themselves, new mathematical results or evidence that quantum computation improves the task. The manuscript is not present, so this assessment is based on the README, code, saved artifacts, and phase reports rather than the author's intended novelty statement or a peer review.

### What can be claimed now

- A fully specified, simulated comparison exists for the saved conditions and checkpoints.
- In the saved eight-condition evaluation, QGAN V5 E8 has higher average empirical Eve information than the matched cGAN E10, while also showing higher average QBER and two infeasible trials. The inference is exploratory and conditional on this simulator, these checkpoints, and these eight conditions.
- The QGAN generator uses 437 trainable parameters compared with 20,101 for the cGAN generator. This is a parameter-count observation, not a parameter-efficiency result: the models have different parameterizations, the hybrid circuit is simulated, and the CPU benchmark reports substantially greater QGAN latency.
- A no-entanglement ablation is supported at architecture level, but its trained checkpoint is absent. Its exploratory saved outcomes are close to the full QGAN's, with a confounded warm-start/training protocol. This motivates a better controlled study; it does not prove entanglement is irrelevant.
- Phase 9 documents mathematical parity and dependency independence within stated test fixtures. Mathematical implementation complexity is not a scientific novelty claim.

### What is not established

- Quantum advantage, quantum speedup, a hardware advantage, general superiority over classical learning, or quantum resource advantage.
- Generalization to unseen physical channels, devices, threat families, or communication deployments.
- A security guarantee for Alice and Bob, or a cryptographically secure key rate.
- Exact reproduction of the original training trajectory or an independent reproduction of research performance.

### A defensible future contribution

A stronger next contribution would be a defensive channel-reliability assessment protocol with an independently specified dataset, group-safe splits, calibrated uncertainty, predeclared false-alarm costs, and robust classical baselines. If it creates scientific value, compare an optional hybrid model on the same fixed task and account for data loading, simulation or shot cost, training search, and runtime. Report parity or a classical win as valid outcomes. A quantum-advantage claim would additionally require a task-specific reason classical methods should fail, strong classical approximations, and appropriate hardware/resource accounting.

The objective is not to make the model more complex. It is to close a well-defined validation gap.
