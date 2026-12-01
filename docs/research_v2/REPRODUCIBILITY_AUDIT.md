# Reproducibility audit

## Six distinct levels of evidence

| Level | Meaning | Current status |
|---|---|---|
| 1. Mathematical correctness | Formula and numerical routines are correct on identities, boundary tests, and reference fixtures | Supported for documented Phase 1–9 scope |
| 2. Architecture equivalence | The NumPy model implements the source dimensions, parameter conventions, and forward path | Supported for documented source architectures |
| 3. Checkpoint-backed forward equivalence | Available saved model weights produce matching fixed-batch outputs in the manual implementation | Supported for the available cGAN E10 and physical QGAN E8 within recorded tolerances |
| 4. Controlled gradient/update equivalence | Fixed-input gradients and Adam updates match reference engines on supported fixtures | Supported for documented synthetic paths |
| 5. Historical training reproduction | The original sequence of initialization, optimizer state, batches, random streams, and epochs can be resumed and matched | Not established |
| 6. Independent scientific reproduction | Independent researchers reproduce the reported research performance with an independent run/design | Not established |

Passing one level does not imply the next.

## Inputs, data, and split provenance

The two checked datasets are schema 1.0.0 JSON generated with Python 3.11.9, Qiskit 2.6.0, and Qiskit Aer 0.18.0. The metadata describes 2,000 transmitted pulses per row, three seeds per condition/attack pair, and per-record simulator/Alice/Bob seeds and generator version 1.0.0. It records the Aer device as CPU and also records that a GPU was available. Dataset v1 has 24 condition groups; v2 has 48. Both retain condition-level train/validation/test grouping.

All 1,152 v1 sample IDs also occur in v2. The common rows match except for timestamps and tiny floating-point differences in some empirical information values. V2 adds 24 condition groups to training but retains the original four validation and four test condition IDs. These files are versions of overlapping data, not independent replications.

## Training and checkpoint provenance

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

## Evaluation design and interpretation

The final saved comparison records eight conditions, ten trials per condition, and 2,000 pulses per trial. The stored paired analysis uses eight condition-level differences, a bootstrap interval, and a sign-flip p-value. It is not 160 independent condition samples. The README records the fixed condition plan and seed schedule, but no external preregistration record is present in this repository.

The follow-up conditions report explicitly says they were chosen after the exploratory ablation and were not a blinded independent test. The empirical plug-in conditional mutual information has a documented finite-sample positive bias; its permutation adjustment is described as exploratory and not unbiased. This uncertainty must remain attached to interpretation of the reported effect.

## Frozen artifact integrity

The Phase 1 manifest has 20 rows, of which 15 are the frozen checkpoint and result artifacts. The remaining five entries are pre-existing working-tree files and are outside that frozen evidence set. Rechecking the 15 frozen checkpoint/result paths in this Phase 10 worktree matched all 15 recorded SHA-256 values. No model, dataset, result, or paper file was written.

## Requirements for an independent reproduction

A future reproduction package should include a versioned source commit, exact data-generation configuration, a locked environment, raw and derived data provenance, all seeds and initialization metadata, full optimizer and scheduler state, checkpoint-selection rule, a scripted end-to-end analysis, hardware/runtime measurements, and a predeclared statistical plan. It should run multiple independent training seeds and evaluate once on condition groups that were never used for tuning. A separate site or independently implemented simulator would strengthen the replication.