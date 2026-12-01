# Phase 2 Report: From-Scratch Quantum Noise Channels

## Phase 1 preservation and worktree

- **Phase 1 commit:** `0f6951aaa8a01075da387f8f4b05f6455cd6cc1a` (`Implement and verify NumPy quantum mathematical engine`).
- **Branch:** `from-scratch-implementation`.
- **Permanent worktree:** `C:\Users\lenovo\BB84_QGAN_from-scratch-implementation`.
- **Phase 1 baseline:** committed reference `e5a3066fec7ade020ae2c9ab7dc833d1adefeba1`.
- **Git status:** Phase 1 commit remains at HEAD; Phase 2 files and Phase 1 extension edits are uncommitted in this worktree. The original `main` checkout still has only its pre-existing five modified cGAN files and `complete_hardcoded_pipeline.py` untracked. No original checkout files were changed by Phase 2.
- **Existing backup:** `C:\Users\lenovo\AppData\Local\Temp\bb84_qgan_phase1_backup_20261127` remains present; it was not modified.

The Phase 1 implementation uses the committed baseline as reference. The user-modified `main` checkout remains a separate worktree.

## Original channel model inspected

The Phase 2 implementation follows `src/channel/noise_models.py` in the committed reference:

1. Depolarizing parameter (p\in[0,1]) means (ρ\mapsto(1-p)\rho+pI/2), with Pauli Kraus weights (sqrt{1-3p/4}) and (sqrt{p/4}). This is retained exactly; consequently (q_Z=q_X=q=p/2). Dataset conditions define (q_\mathrm{env}=p_\mathrm{depol}/2).
2. Amplitude damping (γ\in[0,1]) is zero-temperature relaxation (|1\rangle\to|0\rangle), with (q_Z=f_1\gamma), (q_X=(1-\sqrt{1-\gamma})/2), and (q=(q_Z+q_X)/2).
3. Phase damping (λ\in[0,1]) scales off-diagonal density elements by (sqrt{1-\lambda}), leaves Z populations unchanged, and retains the source QBER formulas.
4. Thermal relaxation uses T1, T2, duration in seconds, and equilibrium excited-state population (p_\mathrm{excited}\). Validation preserves the source bound (T_2\le2T_1+10^{-12}\) seconds. Aer’s implementation switches internal representation around (T_2=T_1); the NumPy implementation instead uses an equivalent GAD-then-phase-damping Kraus composition across the full valid range.
5. The combined reference order is depolarizing, then amplitude damping, then phase damping, represented as (℘_\lambda\circ\mathcal A_\gamma\circ\mathcal D_p). The source’s approximate binary-error compound QBER fields remain unchanged.

The original Aer noise is registered on an `id` transit marker attached to carrier qubit 0. Direct transmission applies noise at transit; the default attack path applies it after Eve. The intercept-resend `before_eve` special case puts noise before that attack. Probe noise follows the probe on the carrier. `distributed` appears in documentation but no split-channel implementation exists in the source. Phase 2 provides math and local-qubit application utilities; it does not change the original simulator’s placement or behavior.

Detailed derivations, boundary conventions, and validation limits are in [QUANTUM_NOISE_MATHEMATICS.md](QUANTUM_NOISE_MATHEMATICS.md).

## Files created or modified

**Created:**

- `from_scratch/quantum/channels.py`: completeness, Kraus application, local wire embedding, chronological sequence application, channel composition, and output physical checks.
- `from_scratch/quantum/noise_models.py`: identity, depolarizing, amplitude damping, phase damping, thermal/GAD-plus-phase, combined profiles, and original theoretical QBER formulas.
- `tests/from_scratch/test_channels.py`: channel, local entangled action, composition, trace/PSD/probability, and input-validation tests.
- `tests/from_scratch/test_noise_models.py`: noise formulas, boundaries, equilibrium, coherence decay, and QBER checks.
- `tests/from_scratch/test_noise_reference_parity.py`: isolated Qiskit and Aer map, state, probability, composition, and QBER comparisons.
- `docs/from_scratch/QUANTUM_NOISE_MATHEMATICS.md` and this report.

**Modified within the from-scratch branch:**

- `from_scratch/math/linalg.py` and `math/__init__.py`: explicit PSD validation for Hermitian matrices through dimension 4 using all principal minors and a small determinant formula.
- `from_scratch/quantum/density.py`: density validation now uses the supported 2x2/4x4 positivity check and explicitly rejects unsupported larger PSD checks.
- `from_scratch/quantum/__init__.py`: exports channel primitives.
- `from_scratch/demo.py`: adds a dynamically evaluated combined-noise example.

No files in the original project’s `src/`, tests, datasets, checkpoints, or results directories were modified.

## Mathematical implementation

For all channels, the production implementation evaluates

\[
\rho_\mathrm{out}=\sum_iK_i\rho_\mathrm{in}K_i^\dagger.
\]

Kraus completeness is checked as (\sum_iK_i^\dagger K_i=I). Local operators are embedded with explicit bit-index mapping, using the Phase 1 convention that qubit 0 is the least-significant global basis bit. For chronological channels (K_i) then (L_j), composed operators are (L_jK_i). The code does not silently normalize invalid inputs or outputs.

Thermal relaxation is represented as generalized amplitude damping toward (mathrm{diag}(1-p_\mathrm{excited},p_\mathrm{excited})), followed by residual pure dephasing. The exponential probabilities use `expm1`-based calculations and explicit zero/infinite-rate limits. This matches the Aer thermal map, including both allowed T2 regimes and nonzero equilibrium population.

## Verification results

Tests ran with Python 3.11.9 on Windows using NumPy 2.4.6, Qiskit 2.6.2, Qiskit Aer 0.18.2, PennyLane 0.45.1, SciPy 1.17.1, and PyTorch 2.15.0. Pytest is not installed; test execution used `unittest`.

| Suite | Tests | Passed | Failed | Result |
|---|---:|---:|---:|---|
| Original project suite in permanent committed worktree | 217 | 217 | 0 | OK, 86.403 seconds |
| Phase 1-only regression subset | 28 | 28 | 0 | OK |
| New Phase 2 channel/noise/parity tests | 23 | 23 | 0 | OK |
| Combined `tests/from_scratch` suite | 51 | 51 | 0 | OK |

The original suite had also passed 217/217 in the earlier modified `main` checkout and 217/217 in the initial isolated committed worktree. Counts and pass/fail outcomes were the same; runtime varied by execution.

### Reference maximum absolute errors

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

### Physical checks

- All tested Kraus sets satisfy completeness and preserve trace.
- Output matrices preserve Hermiticity and pass the supported PSD checks.
- Computational-basis probabilities remain nonnegative and sum to one within numerical tolerance.
- Zero-duration thermal relaxation returns identity; (p=1) depolarizing produces (I/2); (gamma=1) maps (|1\rangle\langle1|) to the ground state; (lambda=1) removes coherences.
- Long-time thermal relaxation approaches the configured equilibrium populations; coherence follows (e^{-t/T_2}).
- On an entangled Bell state, a local channel preserves the other subsystem’s physical reduced state and matches Aer.
- Sequential application and the explicitly composed Kraus set agree to (1.11\times10^{-16}) in the standalone demonstration.

## Dependencies and artifact preservation

AST scanning of every Python file under `from_scratch/` found no imports of Qiskit, Qiskit Aer, PennyLane, PyTorch, or SciPy. The core uses Python and NumPy only. Qiskit/Aer imports are confined to `tests/from_scratch/test_reference_parity.py` and `test_noise_reference_parity.py`; PennyLane remains confined to the earlier Phase 1 reference test.

All **15** dataset, checkpoint, result, and evaluation artifact hashes recorded in the Phase 1 report were recomputed: **0 mismatches**. The original main checkout and its edits remain unchanged. The QGAN selection metadata still references the absent `qgan_v5_full_50epochs_seed42` path, while the available checkpoint is `qgan_v5_physical_run1`; neither path was altered. No dataset was regenerated and no model was trained.

## Limitations and next phase

- PSD checks are explicit only through dimension 4 (two qubits). Larger density matrices raise `NotImplementedError`; no general positivity claim is made.
- Local channel application is mathematically indexed for multiple wires, but this phase validates physical positivity only for one- and two-qubit density matrices.
- This is a noise mathematics layer, not a replacement for Aer execution or the existing BB84 channel scheduling. It does not implement Eve policy logic, noise placement integration, or distributed noise splitting.
- Combined-channel QBER fields intentionally preserve the original source’s approximate error-compounding equations.

**Phase 2 complete.** Phase 3 can connect these pure NumPy channel maps to the manual BB84 state-preparation, measurement, attack, and QBER engine while preserving the original noise placement rules and keeping the Qiskit/Aer path as an isolated reference. No Phase 3 work has begun.
