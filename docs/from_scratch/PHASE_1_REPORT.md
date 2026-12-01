# Phase 1 Report: Baseline Preservation and Quantum Mathematical Engine

## Scope and baseline

Phase 1 is implemented on the isolated branch `from-scratch-implementation`, based on commit `e5a3066fec7ade020ae2c9ab7dc833d1adefeba1`. The implementation reference is the **committed baseline**, not the modified `main` working tree. No existing project source, dataset, checkpoint, or result file was edited by the Phase 1 implementation.

At the start, `main` was at the stated commit and had five modified tracked files (`src/cgan/dataset.py`, `models.py`, `normalization.py`, `policy_engine.py`, `trainer.py`) and one untracked file (`complete_hardcoded_pipeline.py`). The six files were copied to `C:\Users\lenovo\AppData\Local\Temp\bb84_qgan_phase1_backup_20261127`; source and backup SHA-256 hashes matched. The tracked diff was saved there as `working-tree.diff` (SHA-256 `423C2B47BBBB54B31764B9FF8BE714110B8A7DA49B3A9E5E95EDCA1BDF91C9AB`). It contains documentation/comment expansions and a UTF-8 BOM change in two files; the complete user-edited files, including the original untracked script, are preserved in that verified backup.

Backup file hashes:

| File | SHA-256 |
|---|---|
| `src/cgan/dataset.py` | `D1DB5762D333EB31432AEFC238F6BE87E64C38DFF418459125ED7652A2AC2F9D` |
| `src/cgan/models.py` | `32EDBEBF17380547961FCA815A67B362DA9A3B3C9805C2BD53E4202CA67F01AE` |
| `src/cgan/normalization.py` | `148F8B0DD11FD61B1F4140B7E2A8E81F49EE88462B418459125ED7652A2AC2F9D` |
| `src/cgan/policy_engine.py` | `887793859302BBBF76CDEF17BA3F9024616479B7782C245B1B171CD6647CF280` |
| `src/cgan/trainer.py` | `8DC81F9B07FE42A00421CAD8354DB109BD2619F99EAB760E7B7C3356233F553E` |
| `complete_hardcoded_pipeline.py` | `95A0CE9CEC18FA10558249BD978798086FBCF7CEF1AA5E66F96BC926CD2F07CB` |

### Baseline test execution

The project virtual environment is Python 3.11.9 on Windows. It has NumPy 2.4.6, PyTorch 2.15.0, Qiskit 2.6.2, Qiskit Aer 0.18.2, PennyLane 0.45.1, and SciPy 1.17.1. `pytest` is not installed, so the baseline suite was executed with the available standard-library `unittest` discovery: `python -m unittest discover -s tests -q`.

| Measure | Result |
|---|---:|
| Tests run | 217 |
| Passed | 217 |
| Failed | 0 |
| Skipped | 0 reported |
| Suite result | OK, 64.604 seconds |

This is an actual run of the existing suite from the original `main` checkout **with its pre-existing five modified source files in place**. Pytest itself could not be run because it is missing; standard unittest discovery did execute all discoverable test cases successfully. The separate implementation worktree itself is based on the committed baseline.

## Preservation record

The initial branch/commit, user edits, and untracked script remain in the original `main` worktree. The original cGAN changes and pipeline script were backed up and hash verified. A separate worktree was created at `C:\Users\lenovo\AppData\Local\Temp\BB84_QGAN_from-scratch-implementation` on branch `from-scratch-implementation`; it starts from the committed baseline. The original checkout was not reset, stashed, restored, or reverted.

The two available checkpoints and every file in `results/` were SHA-256 hashed in the new worktree during Phase 1. They were only read; the separate worktree is based on the exact commit and no experiment or training command was run. Checkpoint hashes:

| File | SHA-256 |
|---|---|
| `checkpoints/cgan_v5_matched_run1/cgan_v5_matched_epoch_010.pt` | `79A91EC05EC7430B90C72E796E2F3D2DDD5EC2AF2E88743E7E2282EB103A2263` |
| `checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt` | `F4374EA1E05F4218CE5A48712D7A439AE3A51B6181904AFAF027B1199A6155C9` |

Result and dataset hashes:

| File | SHA-256 |
|---|---|
| `results/cgan_vs_qgan_v5_cpu_benchmark.json` | `8E68D693FD96BA9C2F40E3982FEFCA37C1567116193BDD900D8EF2523222216B` |
| `results/final_bb84_cgan_vs_qgan.csv` | `37CE57A0C8E1383372DB4DB120FED4EC097F187663CEFE0902EF302A9FECF6B8` |
| `results/final_bb84_cgan_vs_qgan.json` | `A6BAA971F0E7A0476D6EDD69DD02EF692B29F59D28B8352044B97DA857F3692D` |
| `results/final_bb84_cmi_permutation_audit.csv` | `576702C64AD93B5F743DF3098C8C5A2483CFA199677E8DE61A5519AA9B75C2B6` |
| `results/final_bb84_cmi_permutation_summary.json` | `BF8A5DDD8DB08EA6CB8FB1C8B2AA2F9E575D3E12B546433F82FB38EFE1F04754` |
| `results/final_bb84_evaluation_plan.json` | `40550627F1334898D8DCD8DA40608DAF0ED3984E0F810CC2D065A9231CCC9C5C` |
| `results/full_training_dataset.json` | `07C03E810470B3376EB48C51C13138DCF347D915F78E911F74A81E96F27CFB80` |
| `results/full_training_dataset_v2.json` | `1AF48DCB4A2E8926BE580C31BE83700CF6E1E3D83742E29F51CF80BA6E88C423` |
| `results/qgan_5model_ablation_4c_10t_2000s.csv` | `8586285992E66FED2F46CAFAE55782A5117F69AB66824EBD51995091673C9D2C` |
| `results/qgan_5model_ablation_4c_10t_2000s.json` | `E2158B585CEC5C44D6FEBF3A4BF0636156345D6ED2FB5592E0A4499FA7FF842F` |
| `results/qgan_5model_new_conditions_4c_10t_2000s.csv` | `9E2559906356EA238057CC3E757C63D9500A4880E06470098564E89ECE8B9B09` |
| `results/qgan_5model_new_conditions_4c_10t_2000s.json` | `D7A8D2360FDC5A3DF0A375721C300CEF9AA9DA7438E7B33B9E070E1D158B20F6` |
| `results/qgan_v5_checkpoint_selection.json` | `35C7F51028F8B0E482E1EB8437E078CC366D0FBBA907E8CE2A299DE69D29957D` |

The selection metadata points to `checkpoints/qgan_v5_full_50epochs_seed42/qgan_v5_epoch_008.pt` with recorded hash `0e55ac00b4605651e46cf00f907b999c66c6992979b5b586a40d6566d3b14bba`, while that path is absent from the available checkpoint inventory. The available QGAN file is under `qgan_v5_physical_run1` and has a different hash. The discrepancy remains documented and unaltered.

## Files added

The worktree contains the requested Phase 1 structure, plus `from_scratch/demo.py` because a runnable standalone demonstration was requested:

- `from_scratch/math/linalg.py`: explicit trace, Hermiticity, and closed-form 2x2 positivity checks.
- `from_scratch/math/probability.py`: weight normalization, distribution validation, cumulative sampling with injected RNG, binary entropy, and stable softmax.
- `from_scratch/quantum/gates.py`: complex128 I, X, Y, Z, H, RX, RY, RZ, and CNOT definitions.
- `from_scratch/quantum/statevector.py`: zero and basis states, tensor products, single/two-qubit gates, validation, Born probabilities, measurement, and collapse.
- `from_scratch/quantum/density.py`: pure/mixed construction, unitary evolution, trace, validation, partial trace, reductions, and computational-basis measurement probabilities.
- `tests/from_scratch/`: gate, statevector, density, probability, and isolated reference-parity tests.
- `docs/from_scratch/MATHEMATICAL_FOUNDATIONS.md`: equations, conventions, and comparison rules.
- `docs/from_scratch/PHASE_1_REPORT.md`: preservation and verification record.
- `from_scratch/demo.py`: runnable output demonstration via `python -m from_scratch.demo`.

## Test and parity results

Phase 1 tests were run with the same Python environment using `python -m unittest discover -s tests/from_scratch -q`:

| Measure | Result |
|---|---:|
| Tests run | 28 |
| Passed | 28 |
| Failed | 0 |
| Skipped | 0 |

Reference comparisons cover every listed gate, random normalized states, random gate sequences, probabilities, a PennyLane rotation/entangling sequence, and reduced density matrices. Maximum measured raw absolute differences:

| Comparison | Maximum absolute difference |
|---|---:|
| Individual Qiskit gate state vectors | `2.797157557069881e-17` |
| 12 randomized Qiskit sequences (10 layers each) | `2.2887833992611187e-16` |
| Their measurement probability vectors | `2.7755575615628914e-16` |
| Reduced density matrices | `1.3877787807814457e-17` |
| PennyLane sequence state vector | `0.0` |

All are below the target (10^{-10}) tolerance. Tests compare global-phase equivalence where appropriate and compare sampled measurement frequencies statistically.

## Dependency check and limitations

AST/import scanning of the new `from_scratch/` core found no imports or calls to Qiskit, Qiskit Aer, PennyLane, PyTorch, or SciPy. NumPy is used for arrays and elementary matrix operations. Framework imports occur only in the isolated reference test module.

Phase 1 intentionally does not add noise channels, full BB84 execution, GAN/QGAN models, training, discriminator, gradients, or optimizers. Density positivity is implemented in closed form for 2x2 Hermitian matrices; general n-dimensional eigenvalue decomposition is not included. The gate engine supports the gates found in existing BB84/QGAN circuit definitions; higher-arity gates are outside Phase 1.

## Completion and next step

**Phase 1 complete.** The original branch changes and research artifacts remain preserved; no model was retrained and no existing result was regenerated. A possible Phase 2 can implement the existing Kraus noise models and integrate the manual state engine with BB84 preparation, measurement, attack, and QBER logic, while continuing to use Qiskit/Aer only as reference tests. No Phase 2 work has been started.

Standalone demo output is produced by `python -m from_scratch.demo`; the code prints computational and diagonal BB84 states, H and RX/RY/RZ actions, a Bell state, its measurement probabilities, and its reduced density matrix.
