# Faculty demonstration guide

## Setup

Run from the isolated repository root with Python 3.11+ and NumPy installed. For the independent check, use a clean environment with only Python and NumPy. No trained model or frozen dataset is needed for the demos. Every printed value is calculated from a seeded synthetic input; do not quote demo numbers as research results.

## Ordered review sequence

### 1. Show available commands

```powershell
python -m from_scratch --help
```

This is the package CLI entry point and has no training side effect. It lists integrated, quantum, classical, training, verification and safe checkpoint-inspection commands. Source: `from_scratch/cli.py`, `from_scratch/__main__.py`.

### 2. Show gate matrices, state evolution, measurement, density matrices and noise

```powershell
python -m from_scratch.demo
```

The demo constructs and prints I/X/Y/Z/H, RX/RY/RZ at a sample angle, and CNOT matrices; then it calculates BB84 Z/X states, a Bell state, Born probabilities, a reduced density matrix, composed Kraus operators, trace/completeness checks, sequential-vs-composed channel error, and a seeded synthetic BB84 run. The outputs are calculated from the source gate/channel routines. It replaces Qiskit circuit/state/density/noise operations in this production path. Inspect printed matrices and state vectors, probability normalization, trace, channel completeness, comparison residual and protocol counts/QBER. Source: `quantum/gates.py`, `statevector.py`, `density.py`, `channels.py`, `noise_models.py`, `bb84/engine.py`, `bb84/attacks.py`.

### 3. Show Wilson uncertainty, feasibility and dataset features

```powershell
python -m from_scratch.demo_phase4
```

This builds one synthetic schema record and computes a 95% Wilson interval for its synthetic `6/50` errors, feasibility/abort status, canonical features, normalization/inverse transform, sample weight and batch shapes. It replaces the corresponding SciPy/statistics and Torch dataset operations for this source contract. Inspect the calculated interval endpoints, the `[budget, noise]` condition and five-element policy. Source: `statistics/confidence.py`, `statistics/distributions.py`, `dataset/schema.py`, `dataset/normalization.py`, `dataset/sampling.py`, `dataset/batch_iterator.py`.

### 4. Show classical layers, generator and discriminator

```powershell
python -m from_scratch classical-demo
```

Prints a calculated affine layer, LeakyReLU, LayerNorm, generator intermediates, canonical policy and discriminator logit on a small fixed synthetic vector. It replaces Torch Linear/LayerNorm/activation/dropout/module execution and spectral-normalized discriminator forward code in the manual package. Inspect layer widths, policy mask and raw logit. Source: `models/layers.py`, `models/activations.py`, `models/cgan.py`, `models/discriminator.py`.

### 5. Show the exact hybrid two-qubit generator

```powershell
python -m from_scratch quantum-demo
```

Prints encoder values/angles, all 14 ordered gate operations and evolving states, final state, four analytic probabilities, readout intermediates, policy and compatible discriminator logit. It replaces the PennyLane device/QNode/rotation/CNOT/`probs` path and Torch encoder/readout operations. Inspect the q0-then-q1 encoding, two variational layers, probability sum and six-input readout. Source: `models/quantum_encoder.py`, `quantum_circuit.py`, `qgan.py`, `quantum_output.py`.

### 6. Show explicit losses, backpropagation, parameter shift and Adam

```powershell
python -m from_scratch training-demo
```

Uses seeded synthetic batches and disposable small models. Shows a hard/soft Gumbel example, cGAN and QGAN forward values, BCE/physical losses, representative manual gradients, a parameter-shift comparison, clipping and Adam moments/parameter values before and after a synthetic update. It replaces Torch autograd/optimizers and PennyLane differentiation only for the supported source architecture and defined straight-through convention. Inspect the displayed derivative comparison, gradient norms, optimizer moments and updated synthetic parameters. Nothing is saved to a research checkpoint. Source: `training/losses.py`, `backward.py`, `gradient_utils.py`, `quantum_gradients.py`, `optimizers.py`, `step.py`.

### 7. Show integrated execution and provenance

```powershell
python -m from_scratch demo --seed 2026 --precision float64
```

Runs the fixed-input synthetic end-to-end composition: state/noise, BB84, Wilson metrics, schema/features, cGAN/QGAN/discriminator and one disposable V5 update. Prints JSON containing configuration, named stream seeds, effective model seeds, shapes, probabilities, losses and update checks. It does not load project training data or checkpoints. Source: `pipeline.py`, `reproducibility.py`, `config.py` and the modules above.

### 8. Verify repeatability and checkpoint integrity

```powershell
python -m from_scratch verify
```

Repeats the same synthetic pipeline and checks exact equality, then writes and reloads a temporary NumPy model/Adam checkpoint, checks parameters and moments, and removes the temporary directory. It replaces no research checkpoint. Inspect the boolean verification fields. Source: `pipeline.py`, `checkpoint.py`.

### 9. Run without frameworks

Create a fresh environment, install only NumPy, then run commands 1–8. For a compact check, `python -m from_scratch demo --seed 2026` and `python -m from_scratch verify` are sufficient; the full Phase 9 validation also runs each existing demo command. Confirm imports of Torch, PennyLane, Qiskit/Aer, SciPy, scikit-learn, JAX and TensorFlow are unavailable in that environment.

If a safe NumPy checkpoint file exists, inspect it with `python -m from_scratch checkpoint-inspect <checkpoint-directory>`. The legacy `.pt` metadata inspector is a separate optional Torch utility under `tools/from_scratch/`, not part of production execution.

## Discussion boundary

The demo is a code/math illustration using synthetic data. The QBER from a demo seed, generated policy, losses and parameter values are not experimental evidence. Numerical parity and limitations belong in [VALIDATION_RESULTS.md](VALIDATION_RESULTS.md) and [LIMITATIONS_AND_REPRODUCIBILITY.md](LIMITATIONS_AND_REPRODUCIBILITY.md).
