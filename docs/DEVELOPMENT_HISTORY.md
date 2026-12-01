# Development History

This consolidated reference replaces multiple development-era documents. Original local copies are preserved in the organization worktree but are not included as separate public files.


## Phase 1 Report: Baseline Preservation and Quantum Mathematical Engine

### Scope and baseline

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

#### Baseline test execution

The project virtual environment is Python 3.11.9 on Windows. It has NumPy 2.4.6, PyTorch 2.15.0, Qiskit 2.6.2, Qiskit Aer 0.18.2, PennyLane 0.45.1, and SciPy 1.17.1. `pytest` is not installed, so the baseline suite was executed with the available standard-library `unittest` discovery: `python -m unittest discover -s tests -q`.

| Measure | Result |
|---|---:|
| Tests run | 217 |
| Passed | 217 |
| Failed | 0 |
| Skipped | 0 reported |
| Suite result | OK, 64.604 seconds |

This is an actual run of the existing suite from the original `main` checkout **with its pre-existing five modified source files in place**. Pytest itself could not be run because it is missing; standard unittest discovery did execute all discoverable test cases successfully. The separate implementation worktree itself is based on the committed baseline.

### Preservation record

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

### Files added

The worktree contains the requested Phase 1 structure, plus `from_scratch/demo.py` because a runnable standalone demonstration was requested:

- `from_scratch/math/linear_algebra.py`: explicit trace, Hermiticity, and closed-form 2x2 positivity checks.
- `from_scratch/math/probability.py`: weight normalization, distribution validation, cumulative sampling with injected RNG, binary entropy, and stable softmax.
- `from_scratch/quantum/gates.py`: complex128 I, X, Y, Z, H, RX, RY, RZ, and CNOT definitions.
- `from_scratch/quantum/statevector.py`: zero and basis states, tensor products, single/two-qubit gates, validation, Born probabilities, measurement, and collapse.
- `from_scratch/quantum/density.py`: pure/mixed construction, unitary evolution, trace, validation, partial trace, reductions, and computational-basis measurement probabilities.
- `tests/from_scratch/`: gate, statevector, density, probability, and isolated reference-parity tests.
- `docs/MATHEMATICAL_REFERENCE.md`: equations, conventions, and comparison rules.
- `docs/DEVELOPMENT_HISTORY.md`: preservation and verification record.
- `from_scratch/demo.py`: runnable output demonstration via `python -m from_scratch.demo`.

### Test and parity results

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

### Dependency check and limitations

AST/import scanning of the new `from_scratch/` core found no imports or calls to Qiskit, Qiskit Aer, PennyLane, PyTorch, or SciPy. NumPy is used for arrays and elementary matrix operations. Framework imports occur only in the isolated reference test module.

Phase 1 intentionally does not add noise channels, full BB84 execution, GAN/QGAN models, training, discriminator, gradients, or optimizers. Density positivity is implemented in closed form for 2x2 Hermitian matrices; general n-dimensional eigenvalue decomposition is not included. The gate engine supports the gates found in existing BB84/QGAN circuit definitions; higher-arity gates are outside Phase 1.

### Completion and next step

**Phase 1 complete.** The original branch changes and research artifacts remain preserved; no model was retrained and no existing result was regenerated. A possible Phase 2 can implement the existing Kraus noise models and integrate the manual state engine with BB84 preparation, measurement, attack, and QBER logic, while continuing to use Qiskit/Aer only as reference tests. No Phase 2 work has been started.

Standalone demo output is produced by `python -m from_scratch.demo`; the code prints computational and diagonal BB84 states, H and RX/RY/RZ actions, a Bell state, its measurement probabilities, and its reduced density matrix.


## Phase 2 Report: From-Scratch Quantum Noise Channels

### Phase 1 preservation and worktree

- **Phase 1 commit:** `0f6951aaa8a01075da387f8f4b05f6455cd6cc1a` (`Implement and verify NumPy quantum mathematical engine`).
- **Branch:** `from-scratch-implementation`.
- **Permanent worktree:** `C:\Users\lenovo\BB84_QGAN_from-scratch-implementation`.
- **Phase 1 baseline:** committed reference `e5a3066fec7ade020ae2c9ab7dc833d1adefeba1`.
- **Git status:** Phase 1 commit remains at HEAD; Phase 2 files and Phase 1 extension edits are uncommitted in this worktree. The original `main` checkout still has only its pre-existing five modified cGAN files and `complete_hardcoded_pipeline.py` untracked. No original checkout files were changed by Phase 2.
- **Existing backup:** `C:\Users\lenovo\AppData\Local\Temp\bb84_qgan_phase1_backup_20261127` remains present; it was not modified.

The Phase 1 implementation uses the committed baseline as reference. The user-modified `main` checkout remains a separate worktree.

### Original channel model inspected

The Phase 2 implementation follows `src/channel/noise_models.py` in the committed reference:

1. Depolarizing parameter (p\in[0,1]) means (ρ\mapsto(1-p)\rho+pI/2), with Pauli Kraus weights (sqrt{1-3p/4}) and (sqrt{p/4}). This is retained exactly; consequently (q_Z=q_X=q=p/2). Dataset conditions define (q_\mathrm{env}=p_\mathrm{depol}/2).
2. Amplitude damping (γ\in[0,1]) is zero-temperature relaxation (|1\rangle\to|0\rangle), with (q_Z=f_1\gamma), (q_X=(1-\sqrt{1-\gamma})/2), and (q=(q_Z+q_X)/2).
3. Phase damping (λ\in[0,1]) scales off-diagonal density elements by (sqrt{1-\lambda}), leaves Z populations unchanged, and retains the source QBER formulas.
4. Thermal relaxation uses T1, T2, duration in seconds, and equilibrium excited-state population (p_\mathrm{excited}\). Validation preserves the source bound (T_2\le2T_1+10^{-12}\) seconds. Aer’s implementation switches internal representation around (T_2=T_1); the NumPy implementation instead uses an equivalent GAD-then-phase-damping Kraus composition across the full valid range.
5. The combined reference order is depolarizing, then amplitude damping, then phase damping, represented as (℘_\lambda\circ\mathcal A_\gamma\circ\mathcal D_p). The source’s approximate binary-error compound QBER fields remain unchanged.

The original Aer noise is registered on an `id` transit marker attached to carrier qubit 0. Direct transmission applies noise at transit; the default attack path applies it after Eve. The intercept-resend `before_eve` special case puts noise before that attack. Probe noise follows the probe on the carrier. `distributed` appears in documentation but no split-channel implementation exists in the source. Phase 2 provides math and local-qubit application utilities; it does not change the original simulator’s placement or behavior.

Detailed derivations, boundary conventions, and validation limits are in [QUANTUM_NOISE_MATHEMATICS.md](MATHEMATICAL_REFERENCE.md).

### Files created or modified

**Created:**

- `from_scratch/quantum/channels.py`: completeness, Kraus application, local wire embedding, chronological sequence application, channel composition, and output physical checks.
- `from_scratch/quantum/noise_models.py`: identity, depolarizing, amplitude damping, phase damping, thermal/GAD-plus-phase, combined profiles, and original theoretical QBER formulas.
- `tests/from_scratch/test_channels.py`: channel, local entangled action, composition, trace/PSD/probability, and input-validation tests.
- `tests/from_scratch/test_noise_models.py`: noise formulas, boundaries, equilibrium, coherence decay, and QBER checks.
- `tests/from_scratch/test_noise_reference_parity.py`: isolated Qiskit and Aer map, state, probability, composition, and QBER comparisons.
- `docs/MATHEMATICAL_REFERENCE.md` and this report.

**Modified within the from-scratch branch:**

- `from_scratch/math/linear_algebra.py` and `math/__init__.py`: explicit PSD validation for Hermitian matrices through dimension 4 using all principal minors and a small determinant formula.
- `from_scratch/quantum/density.py`: density validation now uses the supported 2x2/4x4 positivity check and explicitly rejects unsupported larger PSD checks.
- `from_scratch/quantum/__init__.py`: exports channel primitives.
- `from_scratch/demo.py`: adds a dynamically evaluated combined-noise example.

No files in the original project’s `src/`, tests, datasets, checkpoints, or results directories were modified.

### Mathematical implementation

For all channels, the production implementation evaluates

\[
\rho_\mathrm{out}=\sum_iK_i\rho_\mathrm{in}K_i^\dagger.
\]

Kraus completeness is checked as (\sum_iK_i^\dagger K_i=I). Local operators are embedded with explicit bit-index mapping, using the Phase 1 convention that qubit 0 is the least-significant global basis bit. For chronological channels (K_i) then (L_j), composed operators are (L_jK_i). The code does not silently normalize invalid inputs or outputs.

Thermal relaxation is represented as generalized amplitude damping toward (mathrm{diag}(1-p_\mathrm{excited},p_\mathrm{excited})), followed by residual pure dephasing. The exponential probabilities use `expm1`-based calculations and explicit zero/infinite-rate limits. This matches the Aer thermal map, including both allowed T2 regimes and nonzero equilibrium population.

### Verification results

Tests ran with Python 3.11.9 on Windows using NumPy 2.4.6, Qiskit 2.6.2, Qiskit Aer 0.18.2, PennyLane 0.45.1, SciPy 1.17.1, and PyTorch 2.15.0. Pytest is not installed; test execution used `unittest`.

| Suite | Tests | Passed | Failed | Result |
|---|---:|---:|---:|---|
| Original project suite in permanent committed worktree | 217 | 217 | 0 | OK, 86.403 seconds |
| Phase 1-only regression subset | 28 | 28 | 0 | OK |
| New Phase 2 channel/noise/parity tests | 23 | 23 | 0 | OK |
| Combined `tests/from_scratch` suite | 51 | 51 | 0 | OK |

The original suite had also passed 217/217 in the earlier modified `main` checkout and 217/217 in the initial isolated committed worktree. Counts and pass/fail outcomes were the same; runtime varied by execution.

#### Reference maximum absolute errors

For each map, the comparison included computational and diagonal BB84 states, random normalized pure states, random mixtures, parameter boundaries, and selected thermal regimes. Density matrices were compared directly; diagonal measurement probabilities and trace were checked as well.

| Channel/reference comparison | Maximum absolute density-matrix error |
|---|---:|
| Depolarizing, (p\in\{0,0.02,0.23,1\}) | `1.3322676295501878e-15` |
| Amplitude damping, (γ\in\{0,0.17,0.62,1\}) | `8.881784197001252e-16` |
| Phase damping, (λ\in\{0,0.13,0.71,1\}) | `1.4432899320127035e-15` |
| Thermal relaxation: (T_2/T_1=0.45,1,1.4,2), four equilibrium populations, and (t=0) | `8.881784197001252e-16` |
| Combined depolarizing → amplitude → phase channel | `2.220446049250313e-15` |
| Aer noisy density-matrix simulation, depolarizing | `2.775576460758215e-17` |
| Aer Kraus instruction, local thermal noise on a Bell state | `6.106226635438361e-16` |
| Original versus manual analytical QBER equations | `2.0816681711721685e-17` |

Every matrix difference is below the target (10^{-10}). The thermal decomposition was also independently checked against Aer’s SuperOp maps across T2 regimes and equilibrium populations; the largest observed SuperOp difference in that derivation check was (1.33\times10^{-15}).

#### Physical checks

- All tested Kraus sets satisfy completeness and preserve trace.
- Output matrices preserve Hermiticity and pass the supported PSD checks.
- Computational-basis probabilities remain nonnegative and sum to one within numerical tolerance.
- Zero-duration thermal relaxation returns identity; (p=1) depolarizing produces (I/2); (gamma=1) maps (|1\rangle\langle1|) to the ground state; (lambda=1) removes coherences.
- Long-time thermal relaxation approaches the configured equilibrium populations; coherence follows (e^{-t/T_2}).
- On an entangled Bell state, a local channel preserves the other subsystem’s physical reduced state and matches Aer.
- Sequential application and the explicitly composed Kraus set agree to (1.11\times10^{-16}) in the standalone demonstration.

### Dependencies and artifact preservation

AST scanning of every Python file under `from_scratch/` found no imports of Qiskit, Qiskit Aer, PennyLane, PyTorch, or SciPy. The core uses Python and NumPy only. Qiskit/Aer imports are confined to `tests/from_scratch/test_reference_parity.py` and `test_noise_reference_parity.py`; PennyLane remains confined to the earlier Phase 1 reference test.

All **15** dataset, checkpoint, result, and evaluation artifact hashes recorded in the Phase 1 report were recomputed: **0 mismatches**. The original main checkout and its edits remain unchanged. The QGAN selection metadata still references the absent `qgan_v5_full_50epochs_seed42` path, while the available checkpoint is `qgan_v5_physical_run1`; neither path was altered. No dataset was regenerated and no model was trained.

### Limitations and next phase

- PSD checks are explicit only through dimension 4 (two qubits). Larger density matrices raise `NotImplementedError`; no general positivity claim is made.
- Local channel application is mathematically indexed for multiple wires, but this phase validates physical positivity only for one- and two-qubit density matrices.
- This is a noise mathematics layer, not a replacement for Aer execution or the existing BB84 channel scheduling. It does not implement Eve policy logic, noise placement integration, or distributed noise splitting.
- Combined-channel QBER fields intentionally preserve the original source’s approximate error-compounding equations.

**Phase 2 complete.** Phase 3 can connect these pure NumPy channel maps to the manual BB84 state-preparation, measurement, attack, and QBER engine while preserving the original noise placement rules and keeping the Qiskit/Aer path as an isolated reference. No Phase 3 work has begun.


## Phase 3 Report: From-Scratch BB84 Protocol Simulation

### Scope and preservation

Phase 3 adds the protocol integration over the committed Phase 1 and Phase 2 engine. Work is confined to the permanent `from-scratch-implementation` worktree. The original `main` checkout, experimental data, paper, datasets, checkpoints, and benchmark outputs were not edited. This phase does not enter dataset generation or GAN/QGAN code.

Phase 2 was secured at `583109a03d95f8a6a66f246991c1e069a5011440` before starting Phase 3. The Phase 3 implementation was committed to the same isolated branch after the full verification and hash checks completed.

### Architecture and mathematical scope

The original implementation uses Qiskit circuits, Qiskit Aer measurement/noise simulation, Python/NumPy classical reconciliation and metrics, and framework-backed existing attack models. The new production path has the same protocol stages and attack mathematics but uses explicit state preparation, matrix/density evolution, Born probabilities, categorical sampling, Kraus channels, basis sifting, error counts, and plug-in mutual information in `from_scratch/bb84/`. Framework-specific implementations are only imported in parity tests.

The implemented equations include \(|\psi_{b,Z}\rangle=|b\rangle\), \(|\psi_{b,X}\rangle=H|b\rangle\), \(p_k=\langle k|\rho|k\rangle\), \(\mathcal E(\rho)=\sum_jK_j\rho K_j^\dagger\), sifted set (S=\{i:x_{A,i}=x_{B,i}\}\), QBER (=\#errors/|S|\), and the original plug-in estimate for (I(A;E\mid B_{public})\). Existing PIR, FPB and controlled-rotation matrices, analytical quantities, and noise placement are retained.

See [BB84_PROTOCOL_MATHEMATICS.md](MATHEMATICAL_REFERENCE.md) for the exact model and execution details.

### Files added or modified

Added `from_scratch/bb84/{__init__,alice,bob,attacks,engine,metrics}.py`; added `tests/from_scratch/test_bb84_protocol.py` and `test_bb84_reference_parity.py`; updated `from_scratch/demo.py`; added this report and the mathematics note. No reference production modules were changed.

### Verification results

- Original repository suite: **217 passed, 0 failed, 0 skipped** in the project's existing virtual environment.
- Phase 1–3 suite under `tests/from_scratch`: **64 passed, 0 failed, 0 skipped** after the final protocol-order and noise-placement tests.
- The system Python environment first reported one import error because that environment does not contain PennyLane, a dependency of an existing original smoke test. No dependency was installed; rerunning with the repository's existing `.venv` passed the original suite.
- Deterministic four-state and probe joint-density comparison against Qiskit: maximum absolute error **0.0** for the tested inputs; fixed matched-basis keys, sifting, errors, and QBER agree exactly.
- Phase 2 channel tests remain in the from-scratch suite. Their separately reported maximum density parity errors are between (8.88\times10^{-16}) and (2.22\times10^{-15}).
- Stochastic reference parity used eight independent seeds and 1,800 pulses per seed for each engine (14,400 pulses each), with PIR ((\alpha,\beta)=(0.8,0.5)). Manual QBER was **0.20561394** over 7,232 sifted bits; reference QBER was **0.19585349** over 7,235 sifted bits. Absolute QBER difference was **0.00976045**, within the predefined four-standard-error pooled-binomial tolerance. Sifting efficiencies were **0.50222222** and **0.50243056** (difference **0.00020833**), within the corresponding binomial tolerance. The test compares aggregate rates, not RNG strings.
- Direct depolarizing and intercept-resend placement checks passed: with (p=0.2), `before_eve` exposes Eve to channel errors while transit noise follows her resend; both produce sampled Bob disturbance within the predeclared 0.02 QBER tolerance.
- Frozen research artifact hashes: **15/15 matched**. The older manifest also records four user-modified cGAN source files and the untracked `complete_hardcoded_pipeline.py` from the original checkout; they are deliberately excluded from the frozen research artifact set and remain untouched in that checkout. The original checkout still has five user-modified cGAN files, one of which is not in that manifest.
- Production dependency scan found no Qiskit, Qiskit Aer, PennyLane, PyTorch, SciPy, or Scikit-learn imports under `from_scratch/`. Reference dependencies are confined to tests.
- `git diff --check` passed. The standalone `python -m from_scratch.demo` completed and dynamically reported its seeded 1,000-pulse protocol run (509 sifted bits, QBER 0.26129666 for that demonstration seed).

The reproducible test commands use the repository's existing Python environment:

```powershell
& 'C:\Users\lenovo\BB84_QGAN_Publication\.venv\Scripts\python.exe' -m unittest discover -s tests -q
& 'C:\Users\lenovo\BB84_QGAN_Publication\.venv\Scripts\python.exe' -m unittest discover -s tests/from_scratch -q
& 'C:\Users\lenovo\BB84_QGAN_Publication\.venv\Scripts\python.exe' -m from_scratch.demo
```

### Retraining and Phase 4

No retraining or reevaluation of frozen research artifacts is required for this protocol library addition. Phase 4 may proceed only after review of this report and should cover dataset/classical GAN implementation, then discriminator/loss/gradient/optimizer and quantum generator training in dependency order. Those components have not been implemented in Phase 3.


## Phase 4 Report: Mathematical Statistics and Dataset Pipeline

### State and preservation

- Starting branch/commit: `from-scratch-implementation` at `bc8995935cc92a15ea758bdb964c148fa205d02a` (Phase 3).
- Prior phase checkpoints: Phase 1 `0f6951aaa8a01075da387f8f4b05f6455cd6cc1a`; Phase 2 `583109a03d95f8a6a66f246991c1e069a5011440`; Phase 3 `bc8995935cc92a15ea758bdb964c148fa205d02a`.
- Before implementation verification: original suite 217/217 passed; Phase 1–3 suite 64/64 passed.
- Work is isolated in `C:\Users\lenovo\BB84_QGAN_from-scratch-implementation`. The original `main` checkout's five modified cGAN files and untracked `complete_hardcoded_pipeline.py` remain untouched.
- Frozen training datasets, checkpoint files, evaluation outputs, and paper were read-only throughout; no dataset generation or training ran.

### Original architecture inspected

`src/dataset/statistics.py` manually implements Wilson score bounds, feasibility partitioning, and pass/abort Wilson frequencies, but obtains general normal quantiles from `scipy.special.erfinv` (with fixed 90/95/99% values and an approximation fallback). The generator uses the two-sided 95% Wilson interval, feasibility inequalities (U\le Q_{budget}), (L>Q_{budget}), and an independent sample abort rule `qber_test > q_budget`.

`src/dataset/schema.py` provides the versioned dataclass/JSON schema and serialization. `src/cgan/dataset.py` maps record conditions to two observable features and policies to five masked features, filters by partition/feasibility/Null policy, and uses `exp(info_gain/tau)` with a `1e-4` temperature floor. PyTorch supplies Dataset, DataLoader, and replacement WeightedRandomSampler. `src/cgan/normalization.py` uses float32 Torch operations for raw, z-score, and min-max transforms; population statistics; a `1e-6` standard-deviation/range floor; and no clipping. Defaults are fixed C01–C16 training values. The user-owned local edits to these files were inspected read-only; their mathematical behavior is preserved.

`experiments/benchmark_baselines.py` uses SciPy paired t-tests, Student-t quantiles, and Wilcoxon signed-rank (`zero_method="wilcox"`, two-sided). The manual benchmark routines reproduce the zero-variance shortcut, rank ties/zeros, and SciPy auto-mode exact/asymptotic split. SciPy remains only in reference tests.

### Frozen data inventory

Counts were read from actual JSON records and cross-checked with declared metadata:

| Dataset | Records | Train | Validation | Test | Conditions / attacks / seeds |
|---|---:|---:|---:|---:|---|
| `results/full_training_dataset.json` | 1,152 | 768 | 192 | 192 | 24 / 16 / 3 |
| `results/full_training_dataset_v2.json` | 2,304 | 1,920 | 192 | 192 | 48 / 16 / 3 |

The original file has 16 train conditions (C01–C16), four validation (C17–C20), and four test (C21–C24). V2 adds 24 train-only conditions C25–C48, so it has 40 train conditions plus the same 4+4 validation/test conditions. Each condition has 16 attack configurations and three simulation seeds (48 records per condition). Both files have unique sample IDs, consistent container totals, and no partition-overlap or condition-group leakage. V2 family counts are Null 144, Probe 1,008, PIR 1,152.

Each record has `sample_id`, `condition_id`, `attack_id`, `attack_family`, `attack_parameters`, `condition`, `raw_observation`, `derived_evaluation`, and `metadata`. The condition fields are condition ID, `p_depol`, `q_env`, `q_budget`, `gamma_noise_hat`, `sigma_calib`, calibration count/seed fields, and optional `partition`. Raw fields preserve transmitted/sifted/test/key counts, overall and per-basis error/QBER values, Eve information gain, and `protocol_abort`. Derived fields preserve Wilson center/bounds/margin, confidence, feasibility category, budget margin, and strict stealth flag. Metadata preserves simulator/Alice/Bob seeds, generator version, UTC timestamp, and execution duration.

The input order is `[q_budget, gamma_noise_hat]` (2); policy target order is `[w_PIR, w_Probe, w_PIR*alpha, w_PIR*beta, w_Probe*theta_norm]` (5); info gain is one scalar. The physical `p_depol` and `q_env` fields do not enter the model condition vector. Existing partitions are retained; no new splits were made.

Normalization defaults remain the source C01–C16 values: means `[0.08, 0.013625]`; population standard deviations `[0.021213203435596427, 0.010833613779344410]`; ranges `[0.05,0.11]` and `[0.0,0.036]`. Fitting only on v2 training records yields means approximately `[0.08,0.013625]`, population standard deviations `[0.018165902124585066,0.011905224693385612]`, and the same min/max. The implementation preserves the source defaults and only uses newly fitted values when explicitly requested with train-partition records.

### Feasibility sensitivity

On every frozen record, the manual Wilson lower/upper bounds and center/margin equal the original reference at float64 precision; all 2,304 v2 serialized feasibility labels recompute exactly. The Phase 3 pooled QBER gap was 0.00976045. Applying that fixed offset to the frozen v2 sample QBERs with each original (n_{test}) and (Q_{budget}) changes 347 labels for the positive shift and 296 for the negative shift. This shows that sampling changes of that scale can affect records near boundaries. It does not indicate a mathematical implementation mismatch: identical ((k,n,Q_{budget})) tuples classify identically. The perturbation is a sensitivity scenario, not a prediction of actual research label changes.

### Implemented modules

`from_scratch/statistics/` contains standard normal CDF/quantile, Wilson intervals, feasibility/abort decisions, empirical pass/abort intervals, regularized incomplete beta, Student-t CDF/quantile/tails, paired t/CI/effect summaries, and exact/asymptotic Wilcoxon signed-rank calculations. `from_scratch/dataset/` contains the schema validator, read-only loader/metadata inspection, canonical NumPy feature mapping, fixed/train-only normalizer, partition integrity checks, weighted sampling, policy datasets, and batch iterator. `from_scratch/demo_phase4.py` supplies a fixed synthetic integration path.

All production functions use Python and NumPy. PyTorch, SciPy, and original project routines appear only in isolated parity tests.

### Verification results

#### Test suites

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

#### Numerical parity

- Normal CDF max absolute error vs. SciPy: `1.39e-17`; inverse quantile: `1.78e-15`.
- Student-t CDF max absolute error: `2.22e-15`; quantile: `4.02e-13`.
- Wilson center, bounds, and margin: exactly equal on all 2,304 records from both frozen datasets; feasibility labels equal on every record.
- Raw, z-score, and min-max normalized inputs and their inverse transforms match Torch reference values exactly on compared float32 outputs. Float32 round-trip maximum errors: `1.86e-9` (z-score), `9.31e-10` (min-max).
- Policy arrays, sample weights, and fixed-index batches match; normalized sample probabilities differ by at most `2.78e-17`.
- Weighted sampler fixture probabilities `[0.1, 0.2, 0.7]`; in 100,000 seeded draws observed frequencies were `[0.09948, 0.20092, 0.69960]` (maximum absolute deviation `0.00092`, within the test's five-standard-deviation bound).
- Paired t-test p-value maximum difference from SciPy on the benchmark fixture was approximately `7.2e-16`; Wilcoxon statistic and p-value matched. The manual wrapper reproduces the source rounding and zero-variance behavior.

#### Data and artifact integrity

Both frozen datasets were loaded read-only, schema-validated, and checked for IDs, partition separation, and condition grouping. SHA-256 remains `07c03e810470b3376eb48c51c13138dcf347d915f78e911f74a81e96f27cfb80` for `full_training_dataset.json` and `1af48dcb4a2e8926be580c31be83700cf6e1e3d83742e29f51cf80ba6e88c423` for v2. All 15 previously recorded frozen dataset, checkpoint, result, and evaluation artifact hashes matched with zero mismatches. The documented missing checkpoint-path discrepancy remains unchanged.

The original `main` checkout remains at its existing branch and commit with the same five modified tracked cGAN files and one untracked user script; Phase 4 was confined to the isolated worktree. `git diff --check` passed. The Phase 4 demo ran while an import guard rejected Qiskit, Qiskit Aer, PennyLane, PyTorch, SciPy, and scikit-learn; all values were calculated dynamically.

#### Files added

- `from_scratch/statistics/{__init__.py,normal_distribution.py,confidence_intervals.py,hypothesis_tests.py}`
- `from_scratch/dataset/{__init__.py,schema.py,loader.py,normalization.py,partitioning.py,sampling.py,batch_iterator.py}`
- `from_scratch/demo_phase4.py`
- `tests/from_scratch/{test_statistics.py,test_dataset_schema.py,test_dataset_loader.py,test_normalization.py,test_sampling.py,test_dataset_reference_parity.py}`
- the consolidated mathematical reference

The production `from_scratch` package imports only the standard library, NumPy, and other `from_scratch` modules. Reference frameworks are used only in test modules.

Standalone command:

```powershell
python -m from_scratch.demo_phase4
```

The demo calculates its interval, classification, features, transformations, and batch from synthetic inputs at runtime; it does not read/write or regenerate frozen datasets.

### Retraining, limitations, and next phase

No retraining, frozen-data regeneration, or reevaluation of saved experimental outputs is required for this infrastructure-only phase. Neural models were not integrated or modified. Before a later manual GAN implementation is used to reproduce research claims, its learned pipeline and benchmark outputs will need regression evaluation against stored checkpoints and evidence.

Known limits are documented in the mathematics note: source-specific statistical procedures are supported, while no general-purpose statistics package is being built; paired comparison and Wilcoxon match the current benchmark's scalar paired workflow; the data path intentionally reads schema 1.0.0 only and does not migrate or write datasets. Recommended Phase 5 scope is mathematical classical/quantum GAN layers and forward-pass equivalence; do not begin it before Phase 4 review.


## Phase 5 report: classical GAN forward propagation

### State and scope

- Baseline: clean `from-scratch-implementation` at Phase 4 commit `2a9ca3f05d5afe315b13ebe0f9577bc400776e5c`.
- The implementation is confined to `from_scratch/models`, the NumPy demo, Phase 5 tests, and these Phase 5 documents. Original `src/`, experiment scripts, tests, checkpoint, results, and dataset files are unchanged.
- The five pre-existing modified cGAN source files in the user's `main` checkout were inspected read-only. After stripping docstrings, their executable ASTs match the isolated source versions; the edits are educational documentation/comments, so no competing executable model architecture was found.
- Phase 5 is forward-only. Backpropagation, the Gumbel straight-through estimator, optimizer logic, GAN training, and quantum models remain out of scope.

### Architecture audit

`src/cgan/models.py` defines the architecture. `experiments/train_cgan_v5_matched.py` constructs the saved model with generator `(latent_dim=16, condition_dim=2, hidden_dims=[128,128], dropout=0.1)` and the discriminator defaults `(policy_dim=5, condition_dim=2, hidden_dims=[128,64], dropout=0.1, use_spectral_norm=True)`. The V5 evaluation script strictly loads the generator state dict and sets it to evaluation mode.

The epoch-10 matched cGAN checkpoint contains generator/discriminator state dicts, optimizer states, epoch, seed, batch and training-method metadata, but **does not store model constructor configuration**. Architecture was derived from tensor shapes and verified against the training script and evaluation loader; no dimension mismatch was found. The generator state has 14 tensors: trunk Linear 18→128, LayerNorm(128), Linear 128→128, LayerNorm(128), then heads 128→2, 128→2, and 128→1. The discriminator has 12 tensors: spectral Linear 7→128, 128→64, and 64→1, with LeakyReLU and dropout between the first two affine layers. The generator concatenates `[z,c]`, returns family weights, alpha, beta, normalized angle, angle in radians, family logits, and canonical masked policy. The discriminator returns one raw real/fake logit, with no sigmoid. The matched-checkpoint training script uses the model's default Gumbel temperature `tau=1.0` and `hard=False`; the separate general `CGANTrainer` has an annealed schedule, but that trainer did not produce this matched checkpoint.

| Model | Dimensions and parameters | Trainable count |
|---|---|---:|
| Generator | 18→128→128; heads 128→2, 128→2, 128→1; LayerNorm after both trunk linears | 20,101 |
| Discriminator | 7→128→64→1; spectral normalization on all linears | 9,345 |

The discriminator state includes 392 saved spectral-normalization vector elements beyond trainable values. Its 9,737 total state array entries include those vectors. Linear weights use `[out,in]` orientation; biases and LayerNorm scale/offset are one-dimensional. Saved model tensors are float32. Both models default to float32. No source cGAN library or test files were changed.

### Operations implemented

`from_scratch.models` includes named shape-checked parameters, affine layers, stable ReLU/LeakyReLU/sigmoid/tanh/softmax, feature-axis population LayerNorm with epsilon `1e-5`, inverted dropout, PyTorch-compatible spectral-normalized Linear power iteration, Gumbel-Softmax forward sampling, masked policy composition, and the exact conditional generator/discriminator forward architectures. Reference parity tests alone import PyTorch. The generator's original initialization bounds are implemented, although framework RNG streams are not promised to match. Manual Gumbel hard mode returns the hard one-hot forward value and deliberately provides no gradient.

### Checkpoint mapping and parity

The checkpoint was loaded read-only using `torch.load(..., weights_only=True)`. Strict PyTorch loads into source generator and discriminator models succeeded. The Phase 5 NumPy instances accepted exactly matching tensor names, shapes, and dtypes, including `net.{0,3,6}.parametrizations.weight.original`, `_u`, and `_v` spectral state. No missing or unexpected model keys were found. The checkpoint SHA-256 is checked with the 15 frozen artifacts below.

| Checkpoint state keys | Shapes (all float32) |
|---|---|
| `trunk.0.weight`, `trunk.0.bias` | `(128,18)`, `(128,)` |
| `trunk.1.weight`, `trunk.1.bias` | `(128,)`, `(128,)` |
| `trunk.4.weight`, `trunk.4.bias` | `(128,128)`, `(128,)` |
| `trunk.5.weight`, `trunk.5.bias` | `(128,)`, `(128,)` |
| `family_head.weight`, `family_head.bias` | `(2,128)`, `(2,)` |
| `pir_head.weight`, `pir_head.bias` | `(2,128)`, `(2,)` |
| `probe_head.weight`, `probe_head.bias` | `(1,128)`, `(1,)` |
| `net.0.parametrizations.weight.original`, `.bias`, `weight.0._u`, `weight.0._v` | `(128,7)`, `(128,)`, `(128,)`, `(7,)` |
| `net.3.parametrizations.weight.original`, `.bias`, `weight.0._u`, `weight.0._v` | `(64,128)`, `(64,)`, `(64,)`, `(128,)` |
| `net.6.parametrizations.weight.original`, `.bias`, `weight.0._u`, `weight.0._v` | `(1,64)`, `(1,)`, `(1,)`, `(64,)` |

Using the actual saved float32 parameters in evaluation mode, fixed inputs, and intermediate outputs at every Sequential position:

| Comparison | Max absolute error | Max relative error | RMSE |
|---|---:|---:|---:|
| Generator trunk, heads, and final output | 1.1921e-6 | 3.1564e-4* | 1.3285e-7 |
| Discriminator every layer and final logit | 1.1921e-7 | 9.8275e-6* | 2.2733e-8 |

*Maximum relative error is calculated only for reference elements with absolute value above `1e-6`, avoiding a meaningless ratio near zero. Maximum absolute errors and RMSE are within expected float32 accumulation differences. Spectral-normalization training update parity (effective weight and updated `u,v`) is also tested with identical initial state. Phase 5 tests: 16 passed, zero failed/errors/skipped.

### Verification status

| Suite | Passed | Failed | Errors | Skipped |
|---|---:|---:|---:|---:|
| Original repository suite | 217 | 0 | 0 | 0 |
| Phase 1–4 regression suite | 88 | 0 | 0 | 0 |
| Phase 5 unit and checkpoint parity suite | 16 | 0 | 0 | 0 |
| Combined from-scratch suite | 104 | 0 | 0 | 0 |

The production `from_scratch` import graph was audited: no PyTorch, TensorFlow/Keras, JAX, Qiskit/Aer, PennyLane, SciPy, scikit-learn, or autodiff frameworks are imported. The Phase 5 demo ran with the project Python environment and uses only standard library, NumPy, and Phase 1–5 production modules.

All 15 frozen research-artifact hashes were rechecked: zero mismatches. This includes the actual classical checkpoint (SHA-256 `79a91ec05ec7430b90c72e796e2f3d2ddd5ec2af2e88743e7e2282eb103a2263`). Both dataset hashes and saved evaluation outputs/checkpoints remain unchanged. The original `main` checkout's pre-existing five modified cGAN source files and untracked user script were not touched; no push occurred. The known QGAN checkpoint metadata/path discrepancy remains as previously documented.

The expected standalone demo is:

```powershell
python -m from_scratch.demo_phase5
```

The script uses synthetic fixed inputs and displays the linear equation, weights, bias, activation and normalization outputs, intermediate generator/discriminator dimensions, policy, and logit. It does not import PyTorch or load or alter the checkpoint.

### Limitations and next phase

This stage does not provide automatic differentiation. The hard Gumbel mode is forward-equivalent only; its straight-through gradient is explicitly deferred. Checkpoint metadata lacks a serialized architecture config, so construction relies on verified tensor shapes plus the training/evaluation source. Random initialization values and random dropout/Gumbel sequences are not expected to match across frameworks, but their distributions and explicit-mask/uniform pathways are covered. Phase 6 may implement the quantum generator forward path using the verified Phase 1–3 statevector and gate APIs; do not begin it until Phase 5 review.


## Phase 6 report: NumPy quantum generator forward propagation

### State and scope

- Baseline: clean `from-scratch-implementation` at Phase 5 commit `e2a050bc0c3311a8a4a41da7daf0b72f8857b6a0`.
- Phase 6 adds the manual QGAN encoder/circuit/readout, tests, demo, and mathematical documentation only. Original source files, tests, checkpoints, datasets, experimental outputs, and paper were not modified.
- No training, optimization, sampling, gradient, parameter-shift, or automatic-differentiation code was added. The checkpoint and frozen results were read-only.

### Architecture identification and provenance

The model that produced the available frozen QGAN E8 state is the V4 hybrid architecture used by `experiments/train_qgan_v5_physical.py`: `ConditionalQuantumGeneratorV4(latent_dim=16,n_qubits=2,n_layers=2)`, warm-started and physically fine-tuned. The available checkpoint is `checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt`, epoch 8. It has generator and discriminator states, optimizer states, method metadata, dataset path, and warm-start path. The warm-start checkpoint `qgan_v4_dataset_v2_run1/qgan_v4_epoch_010.pt` is not among the available checkpoint files, so the complete training lineage cannot be independently reconstructed.

The frozen V5 CPU benchmark JSON records the available physical-run E8 path and SHA-256 `f4374ea1e05f4218ce5a48712d7a439ae3a51b6181904afaf027b1199a6155c9`; the hash matches the available file. That establishes which file the frozen CPU benchmark used. The separate `qgan_v5_checkpoint_selection.json` points to an absent `qgan_v5_full_50epochs_seed42` E8 file and records a different hash. This discrepancy remains documented; the selection metadata and benchmark's physical run are not conflated. The available E8 state strictly loads into the source V4 model and matches every expected key, shape, and dtype.

The no-entanglement source variant retains the same parameters and removes only two CNOTs. Its trained checkpoint is not available in the checkpoint inventory. Phase 6 supports its circuit and verifies architecture-level forward parity against the source no-entanglement model with independently initialized parameters; there is no trained-checkpoint parity claim for that ablation.

### Exact architecture

| Stage | Exact operation and dimensions |
|---|---|
| Inputs | `z: (B,16)` and observable condition `c: (B,2)`, separate encoders |
| Condition preprocessing | `(c - [0.08,0.02]) / [0.03,0.02]`, clamp to `[-4,4]` |
| Encoders | Linear `16→2` and `2→2`; multiply each `tanh` output by π |
| State preparation | Initialize `|00>`; analytic pure-state simulation |
| Data encoding | wire 0 then 1: `RY(z_angle[i])`, `RX(condition_angle[i])` |
| Each of 2 quantum layers | wire 0 then 1: `RY(weights[l,i,0])`, `RZ(weights[l,i,1])`; `CNOT(0→1)` |
| Measurement | Four analytic Born probabilities in `[00,01,10,11]` order |
| Readout | Concatenate probabilities then clipped condition; `Linear(6→32)`, `tanh`, `Linear(32→5)` |
| Policy | 2-way softmax, three sigmoid heads, canonical `[w0,w1,w0α,w0β,w1θnorm]` mask |

There are 14 operations per sample in the full circuit (4 data rotations, 8 trainable rotations, and 2 CNOTs); the no-entanglement variant has 12. There are two repeated variational layers and one directed entangler per layer. The quantum weights have shape `(2,2,2)` with no parameter reuse. Total trainable parameters are **437**: 8 quantum and 429 classical. Condition center/scale are two float32 buffers each and are not trainable. The saved generator state keys/shapes are: `weights (2,2,2)`; `latent_encoder.weight (2,16)`, bias `(2,)`; `condition_encoder.weight (2,2)`, bias `(2,)`; `readout.0.weight (32,6)`, bias `(32,)`; `readout.2.weight (5,32)`, bias `(5,)`; and `condition_center`, `condition_scale` each `(2,)`. Every state tensor is float32. The shared V5 discriminator is the Phase 5 spectral-normalized conditional discriminator and returns logits.

### Mathematics and framework replacements

The manual encoder implements (c_s=\operatorname{clip}((c-c_0)/s,-4,4)), (phi_z=\pi\tanh(W_z z+b_z)), and (phi_c=\pi\tanh(W_c c_s+b_c)). The circuit applies the source's ordered (U) matrices through the Phase 1 tensor-based statevector operations, (|\psi'\rangle=U|\psi\rangle). Probabilities are (p_j=|\psi_j|^2); no sampling or output renormalization is introduced. The readout computes `[p,c_s]`, two affine layers with `tanh`, and the original softmax/sigmoid/masking operations.

The replacement removes PennyLane `device`, `qnode`, rotation/CNOT gate calls, and `probs`; it also removes PyTorch `Linear`, `cat`, condition `clamp`, `tanh`, `softmax`, `sigmoid`, and batch stack operations from this production forward path. Phase 1 gates and statevector operations and Phase 5 NumPy layers, activations, discriminator, and policy mask are reused. Training-time differentiation configured in the source QNode is deliberately not reproduced in this phase.

### Checkpoint and reference parity

Checkpoint reading is isolated to tests, uses `weights_only=True`, and leaves the binary unchanged. The manual generator maps every state key and value exactly; no keys are missing or unexpected. The source discriminator state also maps strictly to the Phase 5 implementation.

The checkpoint comparisons use the available float32 model parameters and fixed batch inputs. Numerical parity metrics below include maximum relative error only for reference components with absolute value above `1e-6` (so near-zero ratios are meaningful); RMSE is over the listed arrays.

| Stage | Max absolute | Max relative (`|ref|>1e-6`) | RMSE |
|---|---:|---:|---:|
| Scaled conditions | 0 | 0 | 0 |
| Latent encoded angles | 1.1921e-7 | 3.5815e-7 | 4.6230e-8 |
| Condition encoded angles | 1.1921e-7 | 1.1692e-7 | 4.7122e-8 |
| Quantum state, phase aligned (complex128 circuit) | 1.2413e-16 | 1.9953e-16 | 5.5957e-17 |
| Four analytic probabilities (manual float32 output vs PennyLane float64 reference) | 2.6584e-8 | 5.2498e-8 | 8.5097e-9 |
| Classical readout features | 1.1921e-7 | 4.1937e-7 | 2.8463e-8 |
| Readout hidden tanh | 8.9407e-8 | 1.1224e-6 | 2.7328e-8 |
| Readout logits | 1.1921e-7 | 7.1101e-7 | 6.7919e-8 |
| Family weights | 5.9605e-8 | 2.9894e-7 | 2.4286e-8 |
| Alpha / beta heads | 2.9802e-8 | 1.1812e-7 / 1.0446e-7 | 8.3300e-9 / 2.1073e-8 |
| Final canonical policy | 5.9605e-8 | 2.9894e-7 | 1.5856e-8 |
| Compatible discriminator logit | 2.9802e-8 | 3.4107e-7 | 2.9802e-8 |

Circuit parity uses identical encoded angles and checkpoint circuit parameters, with a PennyLane NumPy `complex128` state reference and global-phase alignment. Encoder parity is tested independently against the float32 PyTorch source path. The tested float32 bounds are `1e-6` for encoder/readout/policy and `1e-7` for circuit state/probability (probability output differs at float32 casting precision). The shared discriminator uses its Phase 5 verified bound `3e-6`. No tolerance was changed to make the comparisons pass.

### Regression, dependencies, and frozen evidence

| Suite | Passed | Failed | Errors | Skipped |
|---|---:|---:|---:|---:|
| Original repository reference suite | 217 | 0 | 0 | 0 |
| Phase 1–5 regression suite | 104 | 0 | 0 | 0 |
| Phase 6 unit suite | 10 | 0 | 0 | 0 |
| Combined from-scratch suite | 114 | 0 | 0 | 0 |

The Phase 6 tests include checkpoint-backed PennyLane/PyTorch parity, an independently initialized V4 comparison, the no-entanglement source variant, encoder and readout intermediates, the Phase 5 discriminator, zero-angle/basis-order/norm checks, batch execution, and parameter validation. Production `from_scratch` imports were audited and contain no PennyLane/Lightning, Qiskit/Aer, PyTorch, TensorFlow/Keras, JAX, SciPy, scikit-learn, or automatic-differentiation imports. A guarded standalone QGAN demo runs with Python, NumPy, and the previously verified `from_scratch` modules only.

All 15 recorded frozen dataset, checkpoint, result, and evaluation artifact hashes match with zero mismatches. No source, checkpoint, dataset, benchmark result, or original-main working-tree edit was changed. Nothing was pushed. The known missing selection-checkpoint and missing V4 warm-start paths remain unmodified and are explicitly distinguished above.

Standalone command:

```powershell
python -m from_scratch.demo_phase6
```

### Limitations and next phase

The manual model is forward-only and analytic. It does not reproduce PennyLane autodiff, parameter shift, training, or optimizer updates. Its no-entanglement circuit is architecture-parity tested, but no trained ablation checkpoint is available for a saved-weight parity claim. The selection JSON's absent 50-epoch checkpoint is not the same artifact as the physical E8 checkpoint used by the benchmark; the missing V4 warm-start prevents complete lineage reconstruction.

Recommended Phase 7 scope is manual classical backpropagation and the relevant quantum parameter-gradient calculation (including parameter shift), verified against finite differences and framework references, without training or changing saved research evidence. Do not proceed to Phase 7 before review.


## Phase 7: Manual gradient and optimizer implementation

> Historical Phase 7A status: partial at commit `2b63a98`. Phase 7B completed and verified the remaining approved scope; see [PHASE_7B_REPORT.md](DEVELOPMENT_HISTORY.md).

### Scope and status

This commit adds explicit NumPy derivatives for stable BCE-with-logits and MSE, the V3 feasibility and V5 physical objectives, core linear/layer-normalization/softmax vector-Jacobian products, the Phase 5 conditional generator, and the Phase 6 hybrid QGAN generator. The QGAN circuit uses the parameter-shift rule for every independent rotation and encoded angle. Global gradient clipping and named-array Adam updates are provided.

**Phase 7 is partial.** The discriminator backward pass, complete V5 objective-to-parameter training step, complete straight-through Gumbel training integration, and optimizer parity tests against PyTorch remain outstanding. No trained model was updated, no checkpoint was saved, and no training or research reevaluation was performed. This implementation therefore makes no claim that the original training trajectory or checkpoints can be reproduced through the manual trainer.

### Mathematical implementation

For BCE-with-logits, the stable elementwise loss is `max(x,0) - xy + log(1+exp(-|x|))`, with derivative `sigmoid(x)-y`. MSE uses `(x-y)^2` and derivative `2(x-y)`, adjusted for the requested reduction.

Linear layers use `dX = G W`, `dW = G^T X`, and `db = sum_rows(G)`. Layer normalization uses the population variance over the feature axis and its closed-form centered derivative. Softmax uses `p * (g - sum(p*g))`. V4 circuit angles use `dL/dphi = [L(phi+pi/2)-L(phi-pi/2)]/2`, since each rotation generator has eigenvalues `+/-1/2` and every supported angle occurs once.

V5 physical objective gradients preserve the source hard-selected family in the forward calculation and use identity straight-through derivative for the family selection. V3 feasibility gradients retain their source soft-family weighting. Adam is non-AMSGrad with coupled weight decay and bias correction; default epsilon and betas are exposed.

### Verification performed

`tests/from_scratch/test_training_manual.py` was directly invoked with Python 3.11 and NumPy 2.4.6. The finite-difference checks for linear, layer normalization, BCE, V5 feasibility penalty, and hybrid QGAN parameter shift passed; Adam/clipping and generator gradient-shape checks passed. The test runner `pytest` is not installed in the available Python environments, so this was not a full repository test run. Torch/PennyLane numerical parity, checkpoint compatibility for training states, stochastic trajectory comparisons, integration testing, and the frozen artifact hash audit have not been completed for Phase 7.

### Remaining work

1. Implement manual discriminator backward, including spectral-normalization derivative and state-update behavior.
2. Wire the original V5 adversarial, policy, physical, and information objectives into complete G and D steps, with exact clipping and optimizer settings for each historical trainer.
3. Add deterministic Gumbel straight-through gradients and fixed-mask/dropout parity tests.
4. Compare gradients and Adam updates with Torch/PennyLane references, verify checkpoint inference compatibility, run all existing suites, recheck frozen artifact hashes, and exercise the guarded NumPy-only demonstration.
5. Only after these checks decide whether training is required. Existing checkpoints are inference-compatible inputs to the NumPy forwards; they do not contain optimizer moments. Demonstrating matched training updates from those checkpoints requires a fresh optimizer state, but does not itself require retraining the research models.


## Phase 8 report: integrated NumPy implementation

### Scope and preservation

Phase 8 integrates the approved Phase 1–7 mathematics as a cohesive, framework-independent Python/NumPy package. It adds validated configuration, named reproducibility streams, a fixed-input synthetic end-to-end demonstration, a command-line interface, and a safe versioned JSON + NPZ format for disposable NumPy model state. Existing frozen research results, datasets, checkpoints, and dependency declarations remain outside the implementation path. The legacy `.pt` checkpoint inspector is an optional read-only tool under `tools/`, not a package dependency.

No production research model was trained, no adaptive policy search was run, and no frozen result was regenerated. The demonstration uses synthetic fixed inputs and one controlled update on newly initialized disposable models. It makes no claim of reproducing a historical training trajectory.

### Package map

See [SYSTEM_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md) for package areas and flow, [USER_GUIDE.md](GETTING_STARTED.md) for commands, and [CHECKPOINT_FORMAT.md](PROJECT_ARCHITECTURE.md) for checkpoint semantics. The `from_scratch` import path stays NumPy-only. PyTorch/PennyLane reference validation remains in tests; the optional Torch inspector is isolated under `tools/`.

### Legacy checkpoint metadata correction

Read-only inspection of the available V5 classical cGAN epoch 10 and physical QGAN epoch 8 `.pt` files found `optimizer_g_state_dict` and `optimizer_d_state_dict` entries with optimizer state maps and parameter groups. Therefore the Phase 7B report's statement that saved research checkpoints do not supply optimizer moments was too broad. The precise limitation is that Phase 7B did not map or verify these Torch optimizer states through the NumPy Adam implementation; historical optimizer trajectory equivalence has not been established. The QGAN E8 metadata references an unavailable V4 warm-start checkpoint, and the checkpoint-selection metadata conflict recorded in Phase 6 remains unresolved. The Phase 8 safe checkpoint format is for new disposable NumPy checkpoints and does not convert or overwrite legacy files.

Read-only descriptor command (requires optional PyTorch):

```powershell
python tools/from_scratch/inspect_reference_checkpoints.py checkpoints/cgan_v5_matched_run1/cgan_v5_matched_epoch_010.pt checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt
```

### Verification record

The phase verification table is completed after the implementation, isolated NumPy-only environment, full original suite, combined from-scratch suite, CLI checks, and 15 frozen-artifact hashes have run. Results and exact test counts are recorded below; no expected experiment values are hardcoded into tests.

| Check | Result |
|---|---|
| Python syntax compilation | Passed for all package Python files |
| Original reference suite (`python -m unittest discover -s tests -p "test_*.py" -q`) | 217 passed, 0 failed (130.241 s) |
| Combined from-scratch discovery (`python -m unittest discover -s tests/from_scratch -p "test_*.py" -q`) | 136 passed, 0 failed; includes 114 Phase 1–6, 6 discovered Phase 7A, 9 Phase 7B, 7 Phase 8 |
| Framework import guard / clean NumPy-only environment | Passed in isolated Python 3.11.9 + NumPy 2.4.6; Torch, PennyLane, Qiskit, SciPy, scikit-learn, JAX, TensorFlow absent |
| CLI commands and package import side effects | `--help`, `demo` float64, `verify`, `quantum-demo`, `classical-demo`, `training-demo`, and `checkpoint-inspect` passed in NumPy-only environment; static production import scan clean |
| Same-seed run and synthetic checkpoint/optimizer round trip | Passed; exact repeated output, model state, optimizer counters/moments, and no-overwrite/tamper checks |
| Frozen evidence hashes before and after | 15/15 match the Phase 1 SHA-256 manifest |
| Phase 8 commit | Committed on `from-scratch-implementation` after all checks |

### Limitations

- Synthetic integration is a smoke demonstration, not a production-scale run or research reevaluation.
- Legacy Torch optimizer state is present, but parameter-name mapping and full Torch-to-NumPy optimizer resume parity are not implemented here.
- Missing V4 warm-start data and conflicting checkpoint-selection metadata prevent full historical QGAN lineage reconstruction.
- JSON/NPZ hashes detect accidental modifications but are not signatures or authenticity proofs.
- Statistical equivalence for stochastic processes is assessed with seeded repeatability and distribution-level tests, not bitwise equality across framework RNGs.

Retraining is not required to deliver the independent mathematical implementation. Reevaluation is not part of this phase and remains unnecessary unless the faculty specifically requests new scientific results or a historically equivalent optimizer resume path.


## Phase 9 report: final validation and faculty preparation

### Objective and boundaries

Phase 9 performs a final source/dependency audit, verifies mathematical parity evidence and repository claims, prepares formula/architecture/viva documents, and runs the mandatory regression and NumPy-only checks. It does not alter the research method, conduct adaptive searches, retrain models, regenerate datasets/results, rewrite the paper, push, or merge.

### Repository claims checked first

| Claim | Finding |
|---|---|
| Branch/worktree | `from-scratch-implementation`, `C:\Users\lenovo\BB84_QGAN_from-scratch-implementation` |
| Phase 8 commit | HEAD was `d3668aa4865901a81b4dbac2ff6a4863f2a4d3b6` before Phase 9 changes |
| Prior phase commits | All eight full hashes in the approval attachment occur in order in this branch's ancestry |
| Worktree status at Phase 9 start | Clean |
| Original checkout | `main` at `e5a3066fec7ade020ae2c9ab7dc833d1adefeba1`, retaining the same five modified tracked cGAN files and one untracked `complete_hardcoded_pipeline.py` documented in Phase 1. These were pre-existing user edits, not Phase 8 changes. |
| Prior test/hash/CLI claims | Re-run during Phase 9; see [VALIDATION_RESULTS.md](VALIDATION_AND_COMPLIANCE.md) |
| Research artifacts and paper | Frozen evidence remained read-only; no paper changes |
| GitHub | No push or merge performed |

### Audit results

- AST inventory covers all 58 Python modules under `from_scratch/`; see [PRODUCTION_API_INVENTORY.md](PROJECT_ARCHITECTURE.md).
- Production imports are Python standard library plus NumPy. No direct/dynamic import or call path to Torch, TensorFlow/Keras, JAX, Qiskit/Aer, PennyLane/Lightning, SciPy, scikit-learn, or another autodiff package is present in the production package. The isolated reference tests and read-only Torch checkpoint inspector are explicitly outside it.
- NumPy is used for array creation, elementwise arithmetic, matrix products, reductions, stable elementary functions, and RNG sampling. The algorithmic routines called out in faculty feedback—quantum gate evolution, channels, BB84 state/measurement calculations, Wilson/statistical calculations, network operations/backward passes, parameter shift, clipping, and Adam—are project-owned code. The audit found `math.erfc` and `math.lgamma` in the statistical routines: although they were standard-library calls, both are special-function algorithms. Phase 9 replaced them with a project-owned Lanczos log-gamma and regularized-gamma series/continued-fraction implementation. `np.linalg.norm` is used only for a basic norm summary; NumPy serialization and random generators are infrastructure primitives.
- No hardcoded trained weights, result metrics, or expected research conclusions were found in production execution. Seeded, fixed synthetic examples are explicitly labelled demonstrations. No `TODO`/`FIXME` implementation placeholders were found. Density-matrix positivity is intentionally supported through dimension 4; larger matrices raise `NotImplementedError`. The checkpoint atomic-save cleanup catches and re-raises failures; git-provenance reads treat unavailable `.git` metadata as missing provenance instead of suppressing computation errors.
- No obvious dead alternate algorithm path was found in source/test/demo references. The QGAN V4 compatibility alias and thin Kraus wrapper intentionally preserve source-shaped names; neither invokes a framework implementation. This is a source/reference audit, not a general-purpose whole-program reachability proof.
- Circuit, model, noise, statistical, dataset, and training limitations are catalogued in [LIMITATIONS_AND_REPRODUCIBILITY.md](RESEARCH_AND_REPRODUCIBILITY.md).

### Mathematical completeness decision

The full component-by-component status is in [COMPLETE_MATHEMATICAL_REFERENCE.md](MATHEMATICAL_REFERENCE.md). The implemented domain consists of the original BB84/QGAN architecture and supported source procedures, not arbitrary quantum circuits or general-purpose scientific computing. All required Phase 1–8 components have implementation and test evidence, with stated scope limitations. No required algorithm is silently replaced by a framework fallback.

### Regression and integrity

The final test counts, exact commands, test environment, independent NumPy-only environment, CLI results, and frozen artifact hash results are recorded in [VALIDATION_RESULTS.md](VALIDATION_AND_COMPLIANCE.md). Test discovery counts are reported separately to avoid double counting: 217 repository tests and 139 from-scratch tests. Phase 7A's six checks are included once in the latter.

### Checkpoint lineage and scientific claim boundary

The available physical QGAN epoch-8 checkpoint's hash matches the frozen CPU benchmark metadata. The separate selection manifest names another absent checkpoint; the V4 warm start and trained no-entanglement checkpoint are unavailable. The available Torch checkpoint files include optimizer state dictionaries, but Torch optimizer parameter mapping/state equivalence to NumPy Adam has not been validated. Therefore complete historical training-lineage reconstruction and original research-performance reproduction are **not established**. Architecture-level and available checkpoint-backed forward parity, as well as controlled synthetic gradient/update parity, are distinct and supported claims; see [LIMITATIONS_AND_REPRODUCIBILITY.md](RESEARCH_AND_REPRODUCIBILITY.md).

### Faculty material

The ordered command sequence is in [FACULTY_DEMONSTRATION_GUIDE.md](FACULTY_GUIDE.md); expected calculated displays and the source areas each command illustrates are identified there. [FACULTY_VIVA_QUESTIONS.md](FACULTY_GUIDE.md) gives concise source-consistent answers. The code-level equations are linked from the formula map and mathematical reference.

### Completion status

**Phase 9 completion is contingent on every mandatory final check passing.** If a required regression, mathematical check, or artifact-integrity check fails, the report and project completion status must say incomplete. The final commit contains only Phase 9 audit corrections/tests/documentation on the isolated branch. Nothing is pushed or merged.


## Phase 7B: Mathematical training completion and verification

**Status: COMPLETE for the approved mathematical training scope.** This completes the Phase 7A partial implementation. It does not run research training, modify the original research method, or claim historical training-trajectory reproduction. Full deployment and research checkpoint training-state migration remain outside this phase.

### Repository state and preservation

- Repository/worktree: `C:\Users\lenovo\BB84_QGAN_from-scratch-implementation`
- Branch: `from-scratch-implementation`
- Phase 7A parent: `2b63a9835a97465d50f707b37e4f35bcc2b3b069`
- The original checkout was not changed; all Phase 7B edits are confined to this worktree.
- Existing research artifacts were not overwritten, regenerated, or used for optimization. All **15/15** frozen dataset, checkpoint, result, and evaluation SHA-256 values matched the Phase 1 manifest.
- The separate metadata discrepancy remains: a QGAN selection record references an absent `qgan_v5_full_50epochs_seed42` checkpoint, while the available model is `qgan_v5_physical_run1`. No trained-checkpoint parity is claimed for the missing path.

### Phase 7A audit and corrections

The Phase 7A losses and core formulas were checked against source code and reference gradients. The audit found that the classical generator backward pass reran a different forward path: it dropped the Gumbel sample and did not guarantee reuse of the forward dropout masks. The Phase 7B changes add explicit caches for those values and accept the forward result used to form the loss. The hard forward remains one-hot; its backward uses the soft temperature-scaled Gumbel derivative.

The discriminator forward cache now retains the exact effective weights, detached spectral vectors and dropout masks used by that forward. The backward pass returns named gradients for all trainable discriminator parameters and cotangents for policy and condition inputs. Frozen-discriminator mode computes input cotangents without returning parameter gradients. Spectral vectors are buffers, not trainable parameters, and retain the reference training/evaluation update behavior.

Phase 7A's `ParameterCollection` owns copies, so the synthetic trainer uses direct references to the actual layer arrays instead of optimizing those snapshots. The provided controlled step does not serialize model checkpoints.

### Discriminator and spectral-normalization mathematics

The source architecture is unchanged: seven concatenated policy/condition features, hidden widths 128 and 64, scalar raw logit, spectral-normalized linear layers, LeakyReLU slope 0.2, and dropout after each hidden activation. The implementation remains dimension-generic so the same backward code can be tested with small disposable networks.

For each linear layer, with row-batched inputs `X` and logit cotangent `G`, the gradients are `dX = G W_eff`, `dW_eff = G.T X`, and `db = sum_rows(G)`. The hidden backward applies the cached inverted-dropout mask, followed by the source LeakyReLU derivative and the next linear VJP.

For `W_eff = W/sigma` and detached `u,v`, where `sigma = u.T W v`, the implementation uses:

`dW = G/sigma - sum(G*W) * outer(u,v)/sigma^2`.

The installed Torch spectral-normalization parametrization was inspected and compared directly. Its `eps=1e-12` normalizes power-iteration vectors; it does not add epsilon to the scalar sigma denominator. One training power iteration updates `u` then `v`; evaluation uses the stored vectors. No SVD approximation is used.

### Generator, Gumbel, losses, quantum gradients, and optimizer

- **Classical generator:** Explicit VJPs cover every trunk/head Linear, feature-axis LayerNorm, LeakyReLU, inverted dropout, sigmoid, softmax/Gumbel family selection, policy masks, and latent/condition inputs. The fixed-mask Torch comparison covers all parameter and input gradients.
- **Straight-through Gumbel-Softmax:** With fixed uniform samples, the hard output is exactly one-hot. Its surrogate gradient is `p * (g - sum(p*g, axis)) / tau`; both the direct operation and generator policy-mask path match PyTorch autograd. Hard argmax was not finite-differenced.
- **V3/V5 losses:** BCE-with-logits and MSE retain mean reduction conventions and stable BCE evaluation. V3 family-weighted feasibility and V5 hard-selected forward/straight-through family-gate objective retain source coefficients, entropy base-2/clamp behavior, and active-violation rules. Synthetic Torch comparisons passed for V3/V5 values and gradients.
- **Hybrid QGAN:** Every supported `RY`, `RX`, and `RZ` gate occurrence has its own parameter-shift calculation. In the current V4 architecture, every stored rotation and encoded angle occurs exactly once, so `dL/dphi = (L(phi+pi/2)-L(phi-pi/2))/2` applies to probability cotangents. Classical readout, latent encoder, condition encoder, condition clipping, and input gradients use the chain rule. No nonlinear end-to-end loss is shifted as if it were a gate observable.
- **Adam and clipping:** Adam matches Torch's non-AMSGrad equation and epsilon placement, supports named parameter groups, per-parameter steps and missing gradients, and implements coupled weight decay. Global L2 clipping uses the Torch coefficient including `1e-6` denominator safeguard. V5 controlled updates use the original generator clipping threshold of 1.0 when requested.
- **Controlled update:** `controlled_v5_step` uses synthetic data only, updates D first, then G; D gradients are accumulated from real and detached fake batches. Its G step includes adversarial BCE, `0.1*MSE`, `+2*feasibility`, and `-2*information`, freezes D parameters while retaining its policy-input gradient, clips G gradients, and updates Adam state. Spectral buffers can still update during D's frozen G forward as in the reference training mode.

### Numerical reference errors

Errors below are from deterministic float64 comparisons. Relative error is computed only where the reference magnitude exceeds `1e-12`. Torch and PennyLane tests use fixed inputs, masks, random samples, and parameters.

| Comparison | Max absolute | Max relative | RMSE |
|---|---:|---:|---:|
| Discriminator parameter gradients (all layers) | 4.44e-16 | 1.46e-14 | 1.32e-16 |
| Discriminator input gradients | 1.11e-16 | 2.17e-15 | 4.86e-17 |
| Spectral norm actual parametrization gradient | 2.22e-16 | 1.94e-16 | 9.06e-17 |
| Classical generator parameter gradients (all) | 1.71e-15 | 2.21e-13 | 3.67e-16 |
| Classical generator input gradients | 8.33e-17 | 7.65e-14 | 3.22e-17 |
| Straight-through Gumbel gradients | 0 | 0 | 0 |
| PennyLane rotation gradients, entangled circuit | 2.78e-16 | 4.81e-14 | 1.16e-16 |
| PennyLane rotation gradients, CNOT-free circuit | 1.11e-16 | 1.13e-13 | 5.59e-17 |
| Hybrid QGAN parameter gradients, entangled circuit | 2.22e-16 | 1.02e-13 | 3.46e-17 |
| Hybrid QGAN input gradients, entangled circuit | 8.88e-15 | 5.39e-15 | 3.99e-15 |
| Hybrid QGAN parameter gradients, CNOT-free circuit | 5.55e-17 | 4.70e-13 | 1.13e-17 |
| Hybrid QGAN input gradients, CNOT-free circuit | 8.88e-16 | 2.28e-15 | 5.62e-16 |
| BCE gradients | 1.39e-17 | 1.67e-16 | 6.94e-18 |
| MSE gradients | 0 | 0 | 0 |
| Adam parameter updates across six updates | 0 | 0 | 0 |

Torch checks used explicit tolerances of `1e-10` for the full discriminator, `2e-9` for the classical generator and hard-Gumbel generator, and `2e-14` for Adam updates. PennyLane rotation checks used `2e-8`; full hybrid QGAN checks used `rtol=8e-7, atol=8e-8` because the source readout weights and quantum interface are initialized in Torch float32 before conversion to float64. The observed errors are substantially below those thresholds. Existing finite-difference checks use centered steps `1e-4`, `1e-5`, and `1e-6` for smooth linear, LayerNorm, BCE, and V5 feasibility paths; QGAN rotations are additionally checked against PennyLane parameter shift. Non-smooth ReLU/argmax/ST paths are checked against their framework-defined backward rules instead.

### Test and execution results

Environment: Python 3.11, NumPy 2.4.6, PyTorch 2.5.1+cu121, PennyLane 0.45.1. `pytest` is absent, so unittest-compatible suites were run directly. PennyLane was installed in the user Python 3.11 environment after explicit approval; no project dependency file was changed.

| Suite | Discovered/executed | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| Original reference suite: `python -m unittest discover -s tests -p "test_*.py" -v` | 217 | 217 | 0 | 0 |
| Phase 1–6 modules, excluding Phase 7 modules | 114 | 114 | 0 | 0 |
| Existing Phase 7A plain-function checks (invoked directly) | 6 | 6 | 0 | 0 |
| Phase 7B PyTorch/PennyLane and synthetic integration tests | 9 | 9 | 0 | 0 |
| Combined from-scratch unittest discovery | 123 | 123 | 0 | 0 |

The combined from-scratch discovery total is `114 + 9 = 123`; the six Phase 7A functions are not discovered by `unittest`, so they were invoked directly and reported separately rather than double-counted. All required suite errors were resolved by using unittest and installing the approved PennyLane reference dependency.

The guarded demo was executed with Python imports blocked for Torch, PennyLane, PennyLane-Lightning, Qiskit/Aer, TensorFlow/Keras, JAX, SciPy, scikit-learn, and Autograd. It completed using only Python and NumPy. A static scan found no prohibited direct imports anywhere under `from_scratch/`.

Run the faculty demo from the repository root:

`python -m from_scratch.training.manual_training_demo`

It dynamically displays input vectors, forward outputs/logits, hard/soft Gumbel values, D/G losses and representative gradients, an analytic quantum probability and parameter-shift derivative, clipping norm, Adam moments, and synthetic parameter values before/after updates.

### Preservation, limitations, and completion

No original model was retrained; no production-scale optimization or adaptive policy experiment ran. No checkpoints, result files, datasets, or paper were changed. Existing Phase 1–6 regression tests continue to verify checkpoint inference mapping and parity for the available checkpoint files. This phase demonstrates mathematical gradients and synthetic optimizer updates, **not** an identical historical training trajectory. Phase 8 read-only inspection found that the available saved research checkpoints contain Torch optimizer state dictionaries; Phase 7B did not map or verify those states through NumPy Adam. One QGAN lineage path is absent as documented above. See [PHASE_8_REPORT.md](DEVELOPMENT_HISTORY.md) for the corrected checkpoint metadata statement.

The NumPy optimizer is a controlled mathematical training component, not a drop-in production checkpoint manager. Full save/resume workflows, original training scripts, stochastic training-trajectory reproduction, and reevaluation of research conclusions remain outside Phase 7B. These are not blockers for the explicitly scoped mathematical implementation and reference-validation phase.

**Phase 7 is complete** for the approved scope: discriminator and generator backpropagation, spectral normalization, hard/soft Gumbel straight-through gradients, controlled V5 classical and hybrid training updates, loss/optimizer parity, finite-difference checks, Torch/PennyLane comparisons, regression suites, and frozen-artifact integrity all passed.

#### Recommended Phase 8 scope

Only after separate approval, Phase 8 can design the isolated manual training package's configuration/checkpoint interoperability and a larger scale controlled reproducibility study. Do not retrain research models or change reported results without a specific approved plan.


## Phase 10 report: research gaps and reproducibility

Audit date: 2026-11-30

### Outcome

Phase 9 is present at commit 4a70b6010f62f9726bc8b86714b782f8e3d4a345. Its worktree was clean at the start of this phase. This work is isolated on branch research-enhancement-v2 in a separate worktree at C:\Users\lenovo\AppData\Local\Temp\BB84_QGAN_research-enhancement-v2. The completed from-scratch branch was not changed.

The Phase 10 work is an evidence review and proposal. It changes no source, paper, trained checkpoint, dataset, or saved experimental result. It adds the twelve documents listed below. No training, new simulation result generation, attack-policy optimization, or test suite run was performed.

### Verified repository facts

- The original README describes the project as a simulated study of conditional GAN policy optimization in BB84 and identifies the manuscript as in preparation. No manuscript PDF, DOCX, TeX source, or bibliography file is present in the checked repository, so its claims cannot be reviewed line by line.
- The source implements a 16-latent plus 2-condition classical generator with two 128-wide blocks and three output heads; its generator has 20,101 trainable parameters. The hybrid generator has separate classical encoders, a two-qubit statevector circuit, two variational layers, 14 logical gate operations, four analytic probabilities, and a 437-parameter readout-backed model. The discriminator maps seven inputs through 128 and 64 hidden units to one logit with spectral normalization.
- The saved comparison uses eight conditions, ten trials per condition, and 2,000 transmitted pulses per trial. The JSON records 80 trials per model. The cGAN E10 has mean empirical Eve information 0.0444647 and mean QBER 0.031588, with 80/80 trials marked feasible. The QGAN V5 E8 has mean empirical Eve information 0.0668932 and mean QBER 0.040189, with 78/80 trials marked feasible. These are results for the stated simulated setting; they are not defensive-security or quantum-advantage evidence.
- The paired JSON reports a mean QGAN-minus-cGAN information difference of 0.0224285, a condition-level bootstrap 95% interval of [0.0126174, 0.0348264], and sign-flip p=0.0078125 over eight condition-level differences. The separate permutation analysis calls its bias adjustment exploratory and explicitly says it is not an unbiased information estimator.
- The five-model ablation is small and not fully controlled: four conditions, ten trials each, and mixed checkpoints/training protocols. Its no-entanglement model is nearly tied with the entangled V5 result on that exploratory set, and it starts from an entangled V4 warm start. This does not establish that entanglement is unnecessary in general; it does mean the current evidence does not show it is necessary here.
- Read-only SHA-256 verification matched all 15 checkpoint/result artifacts listed in the Phase 1 manifest. The paper is not among those artifacts.

### Principal research gaps

1. No independent physical QKD or external-site dataset is present.
2. Dataset versions are not independent: all 1,152 v1 sample IDs recur in v2. They must not be pooled or presented as two replications.
3. Existing evaluation is narrow and condition-level: eight paired conditions, one primary checkpoint per architecture, and one training seed in the matched training scripts.
4. The QGAN is an exact, two-qubit, classically simulated circuit. It was not run on quantum hardware and its inference is slower in the stored CPU benchmark.
5. Existing Wilson feasibility is not a finite-key security proof. The repository does not implement error correction, its leakage accounting, privacy amplification, or a composable key-length bound.
6. The completed Phase 9 review establishes mathematical and implementation parity on stated fixtures; complete historical training-lineage reconstruction and independent research-performance reproduction remain unestablished.

### Evidence boundary

| Statement | Status |
|---|---|
| The source-specific formulas and manual implementation match reference calculations on documented fixtures | Verified in Phase 9 reports and tests |
| Available cGAN E10 and physical QGAN E8 forward paths have checkpoint-backed parity with their framework references | Verified for documented batches and tolerances |
| Manual gradients and optimizer updates match references on controlled fixtures | Verified for supported paths |
| The original historical training run can be resumed exactly from available checkpoints | Not established |
| The QGAN has an advantage over classical learning or hardware | Not established |
| The current simulated QBER feasibility label means a key is cryptographically secure | False; no finite-key proof or key distillation is implemented |
| An independent defensive monitor or dashboard exists | Proposed only in these documents |

### Documents created

- RESEARCH_GAP_ANALYSIS.md
- SCIENTIFIC_NOVELTY_ASSESSMENT.md
- REPRODUCIBILITY_AUDIT.md
- DATASET_QUALITY_AUDIT.md
- EXISTING_ARCHITECTURE_ASSESSMENT.md
- LITERATURE_REVIEW.md
- DEFENSIVE_SECURITY_PROPOSAL.md
- FINITE_KEY_ANALYSIS_PROPOSAL.md
- PROPOSED_SYSTEM_ARCHITECTURE.md
- FRONTEND_ARCHITECTURE_PROPOSAL.md
- RESEARCH_ENHANCEMENT_ROADMAP.md

### Completion decision

Phase 10 is complete as a read-only research audit and planning phase. The documents separate observed facts, interpretations, and proposals. No new empirical claim has been made. The manuscript gap and reproducibility limits are explicit. Stop here; Phase 11 requires separate authorization.


## Phase 11 report: independent defensive dataset and classical baselines

Date: 2026-11-30
Branch: `research-enhancement-v2`
Base commit: `a7b2011bd0c8a20e1c6fd64367791c7f3e5c0cfd`
Worktree: `C:\Users\lenovo\BB84_QGAN_Publication\.research-worktrees\research-enhancement-v2`

### Objective and Phase 10 findings addressed

This phase establishes a separate synthetic defensive benchmark for estimating expected ordinary-channel BB84 QBER from Alice/Bob's observed finite counts. It does not produce attack configurations, policies, adaptive strategies, or attack labels. It does not interpret channel class as adversary presence/absence.

The implementation responds to Phase 10 findings as follows:

- The overlapping legacy v1/v2 datasets remain untouched and are excluded from Phase 11.
- A new generator uses deterministic whole channel-configuration groups and an independent three-seed schedule, avoiding the four-group legacy test limitation.
- Statistical estimates and confidence intervals are tested before machine learning; the direct observed statistic is the best evaluated estimator.
- Dataset version, schemas, software provenance, deterministic seeds, partitions, hashes, and explicit limitations are recorded.
- No performance, QKD security, physical generalization, or quantum-advantage claim is made.

All 12 Phase 10 documents were read before implementation. The Phase 10 roadmap's prerequisites about a simulator-defined defensive observation task and independent grouped partitions were addressed synthetically. Physical data governance, an external device/site, and a finite-key protocol profile remain outside this phase.

### Dataset and quality

Dataset version **1.0.0** contains **360** records from **120** deterministic scenario groups and six benign channel categories: ideal, depolarizing, amplitude damping, phase damping, thermal relaxation, and a supported depolarizing+amplitude+phase damping combination. It spans **512, 2,048, and 4,096** transmitted signals per run. There are 216 training, 54 validation, 54 test, and 36 held-out-condition records (72/18/18/12 groups). Each scenario uses three distinct simulation seeds. The held-out channel conditions are disjoint configurations within the same designed parameter support; this is not an external or stronger-noise distribution shift.

The 16 learner inputs are observed counts, QBERs, and overall/basis Wilson bounds. The target is the channel-map expected mean QBER computed from the Kraus operators. Hidden category and channel parameters remain evaluation-only. No target or channel parameters are model features.

The quality audit found 360 unique record IDs, 360 unique simulation seeds, no exact duplicate records, and 359 unique observed feature vectors (one pair of independent runs shares a naturally repeated sufficient-statistic vector). No feature-vector tie crosses partitions. There are no missing/nonfinite values, invalid probability or count ranges, inconsistent overall/basis QBER or Wilson metadata, unbalanced basis count totals, scenario-group split overlap, or target leakage. Scaling is fitted only on the training set. The final dataset SHA-256 is recorded in `results/defensive_v1/manifest.json` and must agree with the reproducibility check below.

### Baselines and mathematical implementation

The evaluated models are a training-mean constant prior, direct observed QBER \(k/n\), ridge linear regression, and a small 16→8 ReLU→1 MLP. The constant and direct statistic have zero trainable parameters; ridge has 17; the MLP has 145.

Core algorithms use Python and NumPy. Ridge minimizes regularized MSE using an explicit full-batch gradient and 1,200 fixed updates. The MLP uses explicit MSE gradients, ReLU backpropagation, and Adam moment/bias-correction updates. Its learning rate is 0.006; validation chooses among 150, 400, or 900 epochs for each predetermined initialization seed (11, 29, 47). Standardization uses training-only means and scales. No high-level framework is used by production baselines.

### Results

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

### Reproducibility and integrity

The configuration uses named SeedSequence streams and distinct seeds for each scenario replicate; the manifest records the RNG mapping, root seeds, software versions, source/generator/engine hashes, configuration hash, and data hash. Pilot generation (120 records at 128 signals) completed first and exercised the schema. The full configuration was regenerated in memory and its canonical JSONL SHA-256 matched the saved manifest: `bc87d99433362ae83d2ad8494725b02562ae8be81596f63e465cf67e1aef23b7` (360/360 records).

The 15 frozen Phase 1 dataset/checkpoint/result hashes matched before and after Phase 11: **15/15, zero mismatches**. No original checkpoint, dataset, evaluation result, or manuscript was modified. Phase 9 source implementations remain unchanged. The original `main` worktree's five pre-existing modified CGAN files and untracked pipeline script remain present; the only Git metadata addition is a local exclude entry for the permanent research-worktree folder.

### Test results

- Original repository suite: **217 passed, 0 failed** (`python -m unittest discover -s tests -p 'test_*.py' -q`).
- Existing Phase 1–9 from-scratch suite: **139 passed, 0 failed** in the preserved `from-scratch-implementation` worktree at `4a70b6010f62f9726bc8b86714b782f8e3d4a345`.
- New Phase 11 focused tests: **10 passed, 0 failed** (`python -m unittest tests.from_scratch.test_phase11_defensive -q`). These cover schema/ranges, seed and generation reproducibility, partition/feature/target separation, train-only normalization, duplicate and leakage detection, regression/metric math, and NumPy-only execution.

Each suite is reported separately; the Phase 11 focused tests are not counted again in either existing-suite result.

### Limitations and next phase

This is one idealized simulator over a designed grid, with no physical device/site, loss/detector/source effects, calibration drift, composable finite-key proof, reconciliation leakage, or privacy amplification. Wilson coverage is descriptive, not a QKD guarantee. QBER does not identify a unique channel cause and cannot prove that an adversary is present or absent. The learned baselines did not beat the direct statistic.

Phase 12 should separately select and expert-review a published finite-key theorem for a fully specified protocol before any key-security calculation. A later defensive monitor may start with transparent counts and intervals, abstain outside its support, and evaluate drift using external device/session data if such data are authorized. This report does not start Phase 12.

### Completion record

**Phase 11 complete.** All required data-quality, reproducibility, baseline, and test checks passed. The final branch commit is reported in the completion message.


## Phase 12 — Finite-key security theorem selection and mathematical review

**Branch:** research-enhancement-v2
**Starting commit:** 207ce54f87f95ecf2097ff841489af4de038d8b3
**Scope:** literature review, conditional theorem selection, applicability analysis, and documentation only. No security module, dataset change, retraining, benchmark, push, or merge.

### Repository and preservation checks

At Phase 12 start, the permanent research worktree was on branch research-enhancement-v2 at the Phase 11 commit above, with a clean working tree. The preserved Phase 9 commit is 4a70b6010f62f9726bc8b86714b782f8e3d4a345 in its separate worktree. The original main checkout was left untouched; its previously reported modified CGAN files and untracked complete_hardcoded_pipeline.py remain outside this work.

Phase 10 and Phase 11 reports and associated Phase 11 dataset, baseline, evaluation-protocol, quality, specification, and limitation documentation were reviewed. The dataset and 15 frozen research artifacts were not edited. Phase 11 findings are retained: 360 records across 120 groups, six benign categories, 216/54/54 train/validation/test, 36 held-out-condition records, and 16 features. Test MAE: constant prior 0.08156; direct observed QBER 0.00605; ridge 0.00704; NumPy MLP 0.04297. The direct statistical estimator remains best. The dataset and evaluation protocol were not manipulated to favor a neural result.

### Literature and theorem decision

The primary candidate is Tomamichel, Lim, Gisin, and Renner (2012), “Tight finite-key analysis for quantum cryptography,” Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4). It is selected conditionally for a future ideal, single-photon, mutually unbiased qubit BB84 protocol with authenticated public communication and the paper’s asymmetric basis/sampling, error-correction, verification, and universal2 privacy-amplification steps.

Hayashi and Tsurumaru (2012), “Concise and tight security analysis of the Bennett–Brassard 1984 protocol with finite key lengths,” was reviewed as a serious alternative, including protocol assumptions, phase-error sampling, and exact Proposition 2/Theorem 3. It is not combined with the selected theorem. Tomamichel and Renner (2011) supports the smooth-entropic uncertainty relation; Tomamichel and Leverrier (2017) is an explanatory proof reference only.

The selection is a planning target because its entropy formulation distinguishes sample observations from the complementary-basis phase-error bound and makes finite sampling, leakage, and security budgets explicit. It is not presently implementable against the current protocol. Existing outputs do not satisfy all theorem assumptions or represent general adversarial side information. No security claim or key length is calculated.

### Applicability gaps

The current implementation lacks session-level asymmetric basis selection; explicit accepted X-key and Z-sample records and random sampling rules; detection and abort semantics tied to those records; a public information-reconciliation transcript with a justified leakage bound; universal2 correctness verification; universal2 privacy amplification; authentication protocol and failure budget; and a defined composable session transcript. The idealized channel simulator does not demonstrate that a real source meets ideal single-photon assumptions. Phase 11 is synthetic benign-channel data and cannot serve as an adversarial parameter-estimation sample.

QBER estimates, Wilson intervals, and empirical information measurements remain diagnostics for their stated purposes. They are not a complete QKD proof, smooth min-entropy estimate, or security certificate.

### Quantum benchmark decision

Further quantum benchmarking is deferred. Phase 11 shows the directly observed statistical estimator outperforming learned baselines on the stated split. The existing two-qubit classically simulated QGAN results do not establish quantum advantage. No meaningful unanswered quantum research question was identified to justify additional benchmarking in this phase. No data or evaluation protocol was changed.

### Future implementation plan (not implemented)

1. Specify source assumptions, states, basis probabilities, detection/sifting, sample selection, and abort rules.
2. Produce session-level key/sample counts and errors matching the theorem’s definitions and sampling assumptions.
3. Specify reconciliation, conservatively count public leakage, and define universal2 verification and privacy amplification.
4. Specify classical authentication and separately compose its failure probability and resource cost.
5. Implement only the cited theorem, with domain checks and no mixing of Hayashi–Tsurumaru equations.
6. Obtain independent mathematical review and validate against published examples before any security statement.

### Phase 12 artifacts

- [Finite-key theorem review](FINITE_KEY_EDUCATION.md): candidate comparison, selection, assumptions, applicability, bibliography.
- [Finite-key mathematical guide](FINITE_KEY_EDUCATION.md): equation-by-equation explanation for undergraduate readers.
- This report: phase outcome and scope.


## Phase 13 — Defensive quantum communication assessment engine

**Branch:** research-enhancement-v2
**Starting commit:** a7b2a9ac0866cc1b090938d7e3aaea76545f6a48
**Worktree:** C:\Users\lenovo\BB84_QGAN_Publication\.research-worktrees\research-enhancement-v2
**Scope:** isolated descriptive assessment API, local JSON CLI, compatibility validation, tests, documentation. No finite-key theorem implementation, frontend, attack tooling, model training, or live communications integration.

### Preparation and preservation

The requested branch and starting commit were verified with a clean worktree. Phase 10, 11, and 12 reports and relevant dataset, baseline, limitation, theorem, and mathematical-guide documents were reviewed. The original main checkout was not modified by implementation.

Before implementation:

- All 15 frozen Phase 1 dataset/checkpoint/result artifacts matched the hashes in docs/DEVELOPMENT_HISTORY.md.
- Phase 11’s 360-row JSONL digest matched its manifest: bc87d99433362ae83d2ad8494725b02562ae8be81596f63e465cf67e1aef23b7.
- Phase 11 baseline results were read from their frozen file and remain unchanged.

The Phase 11 finding is preserved: test MAE was 0.08156 for the constant prior, 0.00605 for direct observed QBER, 0.00704 for ridge, and 0.04297 for the NumPy MLP. This module uses direct observed QBER and no learned predictor.

### Implemented architecture

The independent package from_scratch/defensive_assessment contains:

- schema.py: frozen typed records, strict version 1.0 validation, JSON parsing.
- engine.py: direct QBER, sifting efficiency, Wilson uncertainty, optional basis statistics, classification, and machine-readable security limitations.
- cli.py and __main__.py: fixed synthetic demo and local JSON assessment.
- experiments/evaluate_phase13_assessment.py: read-only evaluation against Phase 11; writes only results/defensive_assessment_v1/compatibility.json.

The new package does not import GANs or attack modules and has no device/network integration. It reuses the project’s verified Wilson routine.

### Schema and classification

Mandatory inputs: schema version, transmitted/sifted/compared/error counts, supported confidence level, non-empty provenance, and simulation/observation mode. Optional inputs are exact X/Z basis counts and a finite application reliability limit. Unknown or invalid fields fail validation. Compared counts and errors must not exceed their parent totals; basis totals must exactly reconcile.

Zero compared bits gives null QBER and interval, never a manufactured zero estimate. Positive observations with zero errors give QBER zero and a nonzero upper interval endpoint. Supported confidence values are 0.90, 0.95, 0.99, and 0.999. No reliability threshold is supplied by default. A 30-bit minimum is a documented, configurable descriptive classification floor only.

Statuses use the Wilson interval: insufficient observations below the configured count floor; within limit when the interval upper endpoint is at or below the supplied limit; elevated observed disturbance when the lower endpoint is above it; inconclusive when the interval overlaps it or no limit is supplied. Invalid inputs produce a validation error and no assessment. These statuses are application comparisons, not threat or security decisions.

Basis rates are descriptive. When both bases have data, the Z-minus-X contrast interval uses Bonferroni-adjusted Wilson intervals. It is not automatically a phase-error bound and cannot identify an adversary.

### Mathematics and security boundary

The code computes QBER k/n and sifting efficiency sifted/transmitted. Confidence intervals use the project-owned Wilson score implementation and its normal quantile function. Interval width is upper minus lower; descriptive plug-in standard error is sqrt(q(1-q)/n). Formula-to-code mappings and domains are recorded in DEFENSIVE_ASSESSMENT_MATHEMATICS.md.

Each report explicitly states that this is not finite-key security certification, that current simulator assumptions are not established for the selected theorem, that Wilson intervals are not composable security bounds, that no secure final key length is established, and that expert review remains necessary. Phase 12’s TLGR theorem remains a conditional planning target and is not implemented.

### CLI

    python -m from_scratch.defensive_assessment demo
    python -m from_scratch.defensive_assessment assess path\to\observations.json

The demo emits fixed synthetic within-limit, inconclusive, and insufficient examples. assess accepts one JSON object or an array. JSON output is sorted and stable. Validation errors go to stderr and return exit code 2. Full schema and example are in DEFENSIVE_ASSESSMENT_API.md.

### Phase 11 compatibility evaluation

The evaluator did not read hidden channel parameters or target values for fitting/tuning and did not modify the original benchmark:

- 360 valid assessments; 0 invalid.
- Direct QBER ratio equality: exact on all 360, maximum difference 0.
- Wilson endpoints: exact agreement with Phase 11 stored values, maximum difference 0 (tolerance 1e-12).
- Mean interval widths at transmitted counts 512/2,048/4,096: 0.05487/0.02571/0.01774 over 118/109/133 records.
- Fixed illustrative reliability limit 0.05: 157 within, 60 inconclusive, 143 elevated, 0 insufficient.
- Fixed illustrative reliability limit 0.10: 230 within, 65 inconclusive, 65 elevated, 0 insufficient.
- Runtime: 0.0695 seconds for the assessment pass, about 0.000193 seconds per record, on this environment.

The two limits are only sensitivity examples and were fixed without tuning against dataset outcomes. These synthetic compatibility results do not demonstrate deployment coverage or external generalization. Detailed machine-readable output is results/defensive_assessment_v1/compatibility.json.

### Tests and dependency checks

- Original repository tests: 217 passed, 0 failed.
- Preserved Phase 1–9 from-scratch worktree: 139 passed, 0 failed.
- Phase 11 focused tests: 10 passed, 0 failed, run separately.
- New Phase 13 tests: 19 passed, 0 failed.
- The Phase 13 test AST-scans its production namespace and found no PyTorch, PennyLane, Qiskit, SciPy, or scikit-learn imports. The package uses Python standard-library validation/serialization and project-owned mathematical statistics; no ML model is used.

These suite counts are reported separately; the 10 Phase 11 tests were not counted inside the preserved Phase 9 result.

### Artifact integrity and documentation

After implementation, all 15 frozen original artifact hashes were rechecked and matched. The Phase 11 dataset digest still matches its manifest, and original Phase 11 dataset/results remain unchanged. The original main checkout retains its pre-existing user edits; no Phase 13 source or documentation was written there.

Documentation added:

- PHASE_13_REPORT.md
- DEFENSIVE_ASSESSMENT_ARCHITECTURE.md
- DEFENSIVE_ASSESSMENT_MATHEMATICS.md
- DEFENSIVE_ASSESSMENT_API.md
- DEFENSIVE_ASSESSMENT_VALIDATION.md
- DEFENSIVE_ASSESSMENT_LIMITATIONS.md
- FRONTEND_INTEGRATION_CONTRACT.md

### Limitations and Phase 14 prerequisites

The engine assesses counts from a supplied record under a descriptive binomial model. It does not validate provenance, calibration, stationarity, detector/source behavior, or adversarial protocol adaptivity. It has no reconciliation, authentication, privacy amplification, phase-error proof, finite-key output, or operational key-release role. The Phase 11 data are synthetic and from one simulator.

Before Phase 14, first determine whether a meaningful research question remains after this direct statistical assessment. Any quantum-vs-classical benchmark requires a predeclared task, independent untouched data, matched classical baselines, and evidence that simpler statistics are inadequate. No benchmark should be conducted merely to add model complexity.

### Completion

Phase 13 implementation and required validations are complete. The verified local commit is recorded in the completion message. No push or merge was performed; work stops here.


## Phase 14 — Conditional Finite-Key Mathematical Analysis

### Outcome and boundary

Phase 14 adds an offline, educational evaluator for one explicitly selected allocation in Tomamichel, Lim, Gisin, and Renner (TLGR), *Tight finite-key analysis for quantum cryptography*, Nature Communications 3, 634 (2012), DOI [10.1038/ncomms1631](https://doi.org/10.1038/ncomms1631). The primary source and its supplementary theorem were checked in the publisher article and full text containing the Supplementary Notes: [Nature article](https://www.nature.com/articles/ncomms1631), [arXiv full text](https://arxiv.org/pdf/1103.4130), [PMC mirror](https://pmc.ncbi.nlm.nih.gov/articles/PMC3274703/).

The selected result is Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4), for protocol `Φ[n,k,ℓ,Q_tol,ε_cor,leak_EC]`. This is a theorem-derived conditional arithmetic exercise. It is not production security certification, a real key acceptance rule, an implementation security proof, or an expert-reviewed validation. No independent QKD security expert review was performed. No real-session mode is supported.

The Phase 11 result is preserved as reported: direct observed QBER test MAE 0.00605 outperformed ridge regression 0.00704 and the NumPy MLP 0.04297; the constant prior was 0.08156. The dataset and evaluation protocol were not changed. Further quantum benchmarking is deferred because the reviewed work did not establish a distinct research question that would justify it.

### Selected theorem (the equations are not blended with another proof)

With base-2 logarithms except the natural logarithm `ln` in Eq. (S4), TLGR Theorem 2 states that the protocol is `ε_sec`-secret if

```text
ℓ ≤ max_{ε>0, ε̄>0, 2ε+ε̄≤ε_sec} floor[
      n(q − h(Q_tol + μ(ε)))
      − 2 log₂(1/(2 ε̄))
      − leak_EC
      − log₂(2/ε_cor)
    ]                                      (S3)

μ(ε) = sqrt( ((n+k)/(n k)) ((k+1)/k) ln(1/ε) )   (S4)
```

The engine evaluates one caller-supplied feasible `(ε, ε̄)` pair; it does not calculate the theorem’s maximum. Thus its floored value is one sufficient theorem bound at that allocation, not necessarily the largest allowable key length. A non-positive bound means this allocation provides no positive length. The implementation does not optimize allocations against observations.

| Symbol | Meaning and project connection |
|---|---|
| `n` | Number of sifted X-basis raw-key bits. Existing simulator records may contain QBER aggregates, but are not established as this protocol’s raw-key transcript. |
| `k` | Number of Z-basis parameter-estimation bits, all compared in this protocol. |
| `ℓ` | Maximum final key length allowed by the bound, in bits; the engine reports a conditional upper bound, not a generated key. |
| `Q_tol` | Protocol’s tolerated sample error rate. The protocol aborts if observed `λ` exceeds it. |
| `λ` | Observed Z-sample errors divided by `k`; it is the sample check, not an estimate substituted for the theorem’s `Q_tol+μ`. |
| `q` | Source preparation quality parameter in the paper. For ideal mutually unbiased qubit preparations `q=1`; this cannot be inferred from a QBER estimate. |
| `h(x)` | TLGR’s truncated binary entropy: `−x log₂x−(1−x)log₂(1−x)` when `0≤x≤1/2`; `1` for `x>1/2`. Endpoint convention `h(0)=0`. The paper’s branch matters when `Q_tol+μ>1/2`; it is not clamped to `1/2`. |
| `μ(ε)` | Finite-sample statistical correction from Eq. (S4), increasing as sample sizes shrink or `ε` decreases. |
| `ε` | Positive smoothing/statistical proof parameter, constrained with `ε̄` by `2ε+ε̄≤ε_sec`. |
| `ε̄` | Positive privacy-amplification failure contribution appearing in the leftover-hash term. |
| `ε_sec` | Overall secrecy budget used in the theorem’s allocation constraint. It is not itself a device property. |
| `ε_cor` | Correctness failure parameter for the protocol’s verification hash. |
| `leak_EC` | Upper bound on information revealed by information reconciliation, in bits, supplied by the protocol. |
| `floor` | Rounds a real-valued key-length expression down to an integer bit count. |

**Why the logarithms/domain are valid.** Require integer `n,k≥1`, `0≤sample_error_count≤k`, `q,Q_tol∈[0,1]`, `leak_EC≥0`, `ε,ε̄,ε_sec,ε_cor∈(0,1)`, and `2ε+ε̄≤ε_sec`. Eq. (S4) then has nonnegative radicand and `ln(1/ε)>0`. Entropy is defined by the theorem’s upper branch for every `Q_tol+μ>1/2`, including values above 1. IEEE-754 numeric evaluation is limited to `n+k≤2^53`; larger values are rejected rather than silently losing integer precision. The formula’s real value is evaluated in double precision, so a result very near an integer boundary may be numerically sensitive; this educational tool does not provide interval-certified rounding.

The final key-length inequality is the theorem’s conclusion, not a formula authorizing output of a key. Each term has a separate role: `n(q−h(...))` is the entropy contribution after finite-size phase-error allowance; `−2log₂(1/(2ε̄))` is the privacy-amplification sacrifice; `−leak_EC` accounts for reconciliation leakage; `−log₂(2/ε_cor)` accommodates correctness verification. Privacy amplification uses a random universal-2 hash; information reconciliation leakage must actually be bounded; and correctness verification uses a random universal-2 hash with tag length `ceil(log₂(1/ε_cor))` in the protocol description. These are protocol requirements, not enforced cryptographic operations in this repository.

### Assumptions and applicability

The theorem concerns the paper’s prepare-and-measure protocol, or the stated supported entanglement-based realization, with qubit source/preparation characterization `q`; Alice and Bob use its asymmetric X/Z basis selection; sifting waits for at least `n` valid X matches and `k` valid Z matches; the X raw-key bits are randomly selected; and the `k` Z bits are compared for parameter estimation. The proof uses basis-independent Bob detection probability and allows Bob’s X measurements to be postponed until after parameter estimation with the same statistics (the paper discusses a memoryless measurement-device model). It considers general attacks within those source and measurement premises.

The protocol aborts for insufficient counts, sample error `λ>Q_tol`, or failed correctness verification. It performs information reconciliation with bounded public leakage and universal-2 correctness verification, then privacy amplification by universal-2 hashing. An authenticated classical channel is required. Authentication failure is not included in Eqs. (S3)–(S4); a real composable system must separately budget and compose it.

**Current project gap:** Phase 11 records are a defensive synthetic prediction dataset, not a transcript from the specified BB84 protocol. Existing QBER estimates, Wilson intervals, empirical information measurements, and learned predictions do not supply raw `n,k` protocol observations, source quality `q`, valid basis probabilities, basis-independent detection evidence, delayed-measurement equivalence, bounded reconciliation leakage, or actual universal-2 processing. In particular, weak coherent pulse implementations require source tagging/decoy analysis not supplied by this theorem instantiation. A list of boolean assertions cannot verify physical assumptions. The evaluator therefore sets `certified=false`, reports all-true declarations as `provisional_unreviewed`, and does not consume Phase 13 outputs automatically.

### Software and validation

Implementation is isolated in `from_scratch/finite_key_education/`: immutable input schema, formula evaluator, offline JSON CLI, and an explicit fixed synthetic demo. It has no frontend and does not import neural, quantum, or classical-ML packages. See [mathematics](FINITE_KEY_EDUCATION.md), [formula mapping and schema](FINITE_KEY_EDUCATION.md), and [limitations](FINITE_KEY_EDUCATION.md).

No erratum was located in the publisher/PMC records searched during review; this reports the search result and does not prove that no correction exists elsewhere. The supplementary PDF endpoint was not directly accessible from the publisher during review; the matching supplementary equations were read in the paper’s full text at arXiv. No fabricated publication fixture or expert validation is claimed.


## Phase 15 — Interactive Research Laboratory Frontend

### Outcome

Added `frontend/`, a local Streamlit application named **BB84-QGAN — Quantum Communication Research Laboratory**. Its interface is a teaching tool and evidence browser; it does not connect to hardware, transmit user input, accept paths/commands, read checkpoints, run original research training, or make security decisions. The original NumPy package remains independent of Streamlit and plotting libraries.

The Phase 15 prompt attachment ended mid-sentence at the instruction “Do not claim visual verification if browser checks”. Its remaining text, if any, was not available. The implementation completes all visible requirements and reports validation according to the checks actually performed.

### Architecture and design

- `frontend/app.py` defines grouped multipage Streamlit navigation.
- `frontend/pages/` holds the 11 educational and research-evidence pages.
- `frontend/adapters/core.py` provides fixed repository-owned read-only artifact access and thin calls to the existing BB84, model, Phase 13, and Phase 14 implementations.
- `frontend/components/` holds shared styles/presentation helpers and source-derived responsive architecture diagrams.
- `frontend/tests/` exercises adapters, artifact boundaries, app startup, navigation, page rendering and interactive controls.
- `frontend/requirements.txt` contains Streamlit and Matplotlib only; the verified local environment used Streamlit 1.65.0 and Matplotlib 3.11.2. It does not change mathematical-core dependencies. Built-in Streamlit charts are used; Plotly is not required.
- `frontend/.streamlit/config.toml` sets the dark teal/indigo palette. Streamlit’s responsive columns, containers and tables provide narrow-screen reflow. This was not tested in an actual browser or at physical desktop/mobile viewport sizes.

Run locally from the repository root:

```powershell
python -m pip install -r frontend/requirements.txt
Set-Location frontend
python -m streamlit run app.py --server.address 127.0.0.1
```

The real Streamlit server was started using this loopback bind; `/_stcore/health` and `/` returned HTTP 200. No client browser was used.

The app derives the current source commit using the project-owned `read_git_commit` helper. Recorded regression counts are labeled as recorded; loading the UI does not execute the whole suite.

### Page inventory

1. **Research overview:** objective, architecture flow, Phase 11 counts, prior regression report, live read-only hashes, source commit, and limitations.
2. **Gates, states & entanglement:** actual I/X/Y/Z/H/RX/RY/RZ/CNOT matrices and statevector functions, adjustable phase/rotation examples, amplitudes, Born probabilities, density matrices, a Bell state, mixed state, partial trace, reduced-state Bloch sphere, and probability normalization.
3. **Noise & BB84:** seeded benign Alice/Bob communication through `BB84Engine`; ordinary identity/depolarizing/amplitude/phase noise; Kraus explorer for those plus thermal and combined maps; populations, coherences, output matrix, trace, and completeness checks.
4. **Statistical mathematics:** source Wilson calculation, direct QBER and descriptive standard error, binary entropy, editable joint-table mutual information, project plug-in conditional mutual information on fixed toy labels, and fixed synthetic Student-t/Wilcoxon examples.
5. **GAN, QGAN & discriminator:** fresh deterministic synthetic forward calls through actual NumPy model classes; instantiated widths and parameter counts; source-returned QGAN operation list, angles, four analytic probabilities and trace statevectors; discriminator logit and sigmoid interpretation.
6. **Manual training mathematics:** fixed two-row synthetic values passed to existing Phase 7 `controlled_v5_step`, BCE/MSE functions and parameter-shift implementation; gradient clipping and Adam moment examples; no research checkpoint/model is loaded or trained.
7. **Defensive dataset & baselines:** actual JSONL records, manifest, baseline result file, partitions, channel/sample-size/QBER/interval-width summaries, quality audit, test and held-out metrics, per-seed MLP results and available bootstrap intervals.
8. **Communication assessment:** validated count-only form is parsed with Phase 13 `parse_observation` and assessed by `assess_observation`; interval, QBER, sifting efficiency, optional basis details, user-supplied limit, missing data and security boundaries are displayed.
9. **Finite-key theorem demo:** executes the Phase 14 fixed demo through its documented CLI and reads the report; shows TLGR S3/S4 components, selected allocation and current evidence gaps. It does not feed Phase 13 values to the evaluator.
10. **Validation & reproducibility:** parity source excerpt, Phase 13 compatibility record, regression counts, and live verification of frozen and Phase 11 artifacts.
11. **Study guide & viva:** undergraduate-oriented formula overview, linked verified references, faculty walkthrough and questions.

### Data and security boundaries

Baseline metric rows and supporting intervals come directly from `results/defensive_v1/baseline_results.json`. The displayed 0.00605 direct-QBER test MAE and 0.04297 three-seed MLP mean are rendered from that source file; the UI preserves that the direct estimator performed best for this task. Dataset rows come from the frozen Phase 11 JSONL. The adapter exposes no user-selected filesystem path, and reads only fixed project-owned paths. Phase 13 status, null behavior and limitations are preserved. Phase 14 always retains `certified=false` and `expert_review_status=not_performed`.

Architecture diagrams use HTML-escaped layer labels derived from instantiated model shapes. No data-driven metrics are fabricated. The 3D Bloch sphere uses Matplotlib only for visualization; state evolution comes from the project quantum functions. Streamlit charts provide native interactive plots where possible.

### Tests and verification

- `python -m unittest frontend.tests.test_frontend_adapters -v`: **6 passed**. Covers read-only dataset/results, 15/15 frozen hashes, Phase 11 manifest and baseline blob integrity, Phase 13/14 integration boundaries, seeded benign BB84, model parameter counts, 14 source-derived QGAN operations, disposable synthetic optimizer update, dependency separation and fixed-path rejection.
- `python -m unittest frontend.tests.test_app_smoke -v`: **2 passed**. Streamlit AppTest exercised app startup, all 11 page navigations/renderings, BB84 simulation button, finite-key demo button, and assessment form submission.
- Final regression rerun: original checkout **217 passed**; preserved Phase 9 worktree **139 passed**; Phase 11 focused **10 passed**; Phase 13 focused **19 passed**; Phase 14 focused **7 passed**. Together with the two Phase 15 frontend test modules, that is **400 separately reported passing tests**; focused Phase suites were not double-counted inside the broad runs.
- No real browser automation or screenshot review was available. Streamlit AppTest is a functional render/navigation smoke test, not visual QA. Desktop/mobile viewport appearance remains unverified.

The local artifact verifier matches 15/15 frozen Phase 1 checkpoint/result SHA-256 values, matches the Phase 11 dataset SHA-256 to its manifest, and matches the Phase 11 baseline result Git blob ID to the Phase 14 starting commit. The original main checkout retains its same five tracked edits and one untracked user script; the preserved Phase 9 worktree remains clean. All artifact verification is read-only.

### Remaining limits

The UI does not upgrade simulator or learned-model output to QKD security. It contains no real device interface, privacy amplification, reconciliation, or authentication implementation. The finite-key theorem remains conditional and inapplicable to the current evidence. Fixed synthetic model forward values are not checkpoint-backed research results. Responsive rendering follows Streamlit primitives but needs human browser review at target desktop and mobile sizes before presentation use.
