# Phase 3 Report: From-Scratch BB84 Protocol Simulation

## Scope and preservation

Phase 3 adds the protocol integration over the committed Phase 1 and Phase 2 engine. Work is confined to the permanent `from-scratch-implementation` worktree. The original `main` checkout, experimental data, paper, datasets, checkpoints, and benchmark outputs were not edited. This phase does not enter dataset generation or GAN/QGAN code.

Phase 2 was secured at `583109a03d95f8a6a66f246991c1e069a5011440` before starting Phase 3. The Phase 3 implementation was committed to the same isolated branch after the full verification and hash checks completed.

## Architecture and mathematical scope

The original implementation uses Qiskit circuits, Qiskit Aer measurement/noise simulation, Python/NumPy classical reconciliation and metrics, and framework-backed existing attack models. The new production path has the same protocol stages and attack mathematics but uses explicit state preparation, matrix/density evolution, Born probabilities, categorical sampling, Kraus channels, basis sifting, error counts, and plug-in mutual information in `from_scratch/bb84/`. Framework-specific implementations are only imported in parity tests.

The implemented equations include \(|\psi_{b,Z}\rangle=|b\rangle\), \(|\psi_{b,X}\rangle=H|b\rangle\), \(p_k=\langle k|\rho|k\rangle\), \(\mathcal E(\rho)=\sum_jK_j\rho K_j^\dagger\), sifted set (S=\{i:x_{A,i}=x_{B,i}\}\), QBER (=\#errors/|S|\), and the original plug-in estimate for (I(A;E\mid B_{public})\). Existing PIR, FPB and controlled-rotation matrices, analytical quantities, and noise placement are retained.

See [BB84_PROTOCOL_MATHEMATICS.md](BB84_PROTOCOL_MATHEMATICS.md) for the exact model and execution details.

## Files added or modified

Added `from_scratch/bb84/{__init__,alice,bob,attacks,engine,metrics}.py`; added `tests/from_scratch/test_bb84_protocol.py` and `test_bb84_reference_parity.py`; updated `from_scratch/demo.py`; added this report and the mathematics note. No reference production modules were changed.

## Verification results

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

## Retraining and Phase 4

No retraining or reevaluation of frozen research artifacts is required for this protocol library addition. Phase 4 may proceed only after review of this report and should cover dataset/classical GAN implementation, then discriminator/loss/gradient/optimizer and quantum generator training in dependency order. Those components have not been implemented in Phase 3.
