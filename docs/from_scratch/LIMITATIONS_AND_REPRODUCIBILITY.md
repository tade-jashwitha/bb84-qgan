# Limitations, checkpoint lineage, and reproducibility

## What the evidence supports

1. **Architecture-level mathematical equivalence:** source-specific forward equations, unitary/channel maps, statistical routines, and supported manual derivatives are implemented and compared to framework references on stated fixtures.
2. **Available checkpoint-backed forward equivalence:** the available cGAN and physical QGAN files map into the manual forward models by verified parameter names/shapes/dtypes, and fixed-batch outputs match within phase-specific float tolerances.
3. **Controlled gradient/optimizer equivalence:** fixed-input/mask/parameter gradients and Adam updates match Torch/PennyLane references for supported paths; synthetic updates exercise the original V5 objective/order.
4. **Historical training reproduction:** **not established**. Available optimizer dictionaries have not been fully mapped into NumPy Adam and no full training trajectory was resumed or matched.
5. **Independent research-performance reproduction:** **not established**. No independent attack search, production-scale experiment, reevaluation, or retraining was run in this project phase.

These are separate claims. A pass at one level does not imply a pass at a later level.

## Checkpoint provenance

- The available `checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt` hash is `f4374ea1e05f4218ce5a48712d7a439ae3a51b6181904afaf027b1199a6155c9`; this is the hash/path recorded in `results/cgan_vs_qgan_v5_cpu_benchmark.json` for the available physical-run QGAN E8 checkpoint.
- `results/qgan_v5_checkpoint_selection.json` points to `checkpoints/qgan_v5_full_50epochs_seed42/qgan_v5_epoch_008.pt` and a different hash. That file is absent. The two metadata records are not interchangeable.
- The physical checkpoint metadata names `checkpoints/qgan_v4_dataset_v2_run1/qgan_v4_epoch_010.pt` as its V4 warm start; that warm-start file is absent.
- The trained no-entanglement checkpoint is absent. The CNOT-free architecture was checked with independent/source-compatible parameter initialization; no trained-checkpoint result is claimed for it.
- Both available `.pt` checkpoints contain Torch generator/discriminator optimizer state dictionaries. Phase 7/8 did not establish tensor-name mapping, moment-state equivalence, per-parameter step semantics, or resumed trajectory equality in NumPy Adam.
- The JSON+NPZ checkpoint is a new safe format for NumPy models. It does not read, convert, or substitute research `.pt` checkpoints.

## Reproducibility

`create_rng_streams` derives named streams from a root `SeedSequence`; the integrated Phase 8 demo records seed, effective model seeds, engine child seeds, NumPy/Python versions, configuration, git commit and input provenance. Same seed/config repeats bit-for-bit in the same Python/NumPy environment. Framework RNGs have different algorithms, so stochastic parity uses independent seeds and statistical acceptance, not identical sample strings.

Direct model/protocol constructors that are called without an injected seed or generator intentionally use NumPy's default RNG and are not deterministic. For reproducible runs, provide the seed/RNG explicitly. The test suite uses fixed input arrays, fixed masks/uniforms or named streams as appropriate.

## Supported scope and limits

- Statevector simulation has exponential `2^n` storage and is intended for the small circuits in this project; the QGAN uses exactly two qubits.
- The custom PSD test is limited to dimension four. It rejects larger matrices rather than depending on an eigensolver.
- Noise, attacks, benchmark statistics, and dataset schema are source-specific; this is not a general quantum or statistics library.
- Dataset reader validates schema `1.0.0` and preserves existing partitions; it is not a schema migrator or dataset writer.
- The supported parameter-shift proof relies on the source circuit's single-occurrence Pauli rotations. It is not generalized to repeated parameter occurrences or arbitrary generators.
- The Gumbel hard argmax is discontinuous. The straight-through estimator is a defined surrogate gradient and is checked against the reference autograd convention, not centered finite differences through argmax.
- JSON/NPZ SHA-256 catches corruption but does not authenticate a checkpoint against malicious replacement of both files.
- Float32 forward parity can show small accumulation/casting differences. Comparisons always report dtype and use the pre-existing per-phase tolerance; tolerances were not enlarged to force passing results.

## Research preservation

The original main checkout's user changes remain at their recorded baseline; the implementation and documentation are on the isolated branch. Fifteen frozen checkpoint/dataset/result/evaluation artifacts are hashed against the Phase 1 manifest before and after final changes. No existing model was retrained, no dataset or result was regenerated, the paper was not edited, and no branch was pushed or merged.
