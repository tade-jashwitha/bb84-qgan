# Phase 6 report: NumPy quantum generator forward propagation

## State and scope

- Baseline: clean `from-scratch-implementation` at Phase 5 commit `e2a050bc0c3311a8a4a41da7daf0b72f8857b6a0`.
- Phase 6 adds the manual QGAN encoder/circuit/readout, tests, demo, and mathematical documentation only. Original source files, tests, checkpoints, datasets, experimental outputs, and paper were not modified.
- No training, optimization, sampling, gradient, parameter-shift, or automatic-differentiation code was added. The checkpoint and frozen results were read-only.

## Architecture identification and provenance

The model that produced the available frozen QGAN E8 state is the V4 hybrid architecture used by `experiments/train_qgan_v5_physical.py`: `ConditionalQuantumGeneratorV4(latent_dim=16,n_qubits=2,n_layers=2)`, warm-started and physically fine-tuned. The available checkpoint is `checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt`, epoch 8. It has generator and discriminator states, optimizer states, method metadata, dataset path, and warm-start path. The warm-start checkpoint `qgan_v4_dataset_v2_run1/qgan_v4_epoch_010.pt` is not among the available checkpoint files, so the complete training lineage cannot be independently reconstructed.

The frozen V5 CPU benchmark JSON records the available physical-run E8 path and SHA-256 `f4374ea1e05f4218ce5a48712d7a439ae3a51b6181904afaf027b1199a6155c9`; the hash matches the available file. That establishes which file the frozen CPU benchmark used. The separate `qgan_v5_checkpoint_selection.json` points to an absent `qgan_v5_full_50epochs_seed42` E8 file and records a different hash. This discrepancy remains documented; the selection metadata and benchmark's physical run are not conflated. The available E8 state strictly loads into the source V4 model and matches every expected key, shape, and dtype.

The no-entanglement source variant retains the same parameters and removes only two CNOTs. Its trained checkpoint is not available in the checkpoint inventory. Phase 6 supports its circuit and verifies architecture-level forward parity against the source no-entanglement model with independently initialized parameters; there is no trained-checkpoint parity claim for that ablation.

## Exact architecture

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

## Mathematics and framework replacements

The manual encoder implements (c_s=\operatorname{clip}((c-c_0)/s,-4,4)), (phi_z=\pi\tanh(W_z z+b_z)), and (phi_c=\pi\tanh(W_c c_s+b_c)). The circuit applies the source's ordered (U) matrices through the Phase 1 tensor-based statevector operations, (|\psi'\rangle=U|\psi\rangle). Probabilities are (p_j=|\psi_j|^2); no sampling or output renormalization is introduced. The readout computes `[p,c_s]`, two affine layers with `tanh`, and the original softmax/sigmoid/masking operations.

The replacement removes PennyLane `device`, `qnode`, rotation/CNOT gate calls, and `probs`; it also removes PyTorch `Linear`, `cat`, condition `clamp`, `tanh`, `softmax`, `sigmoid`, and batch stack operations from this production forward path. Phase 1 gates and statevector operations and Phase 5 NumPy layers, activations, discriminator, and policy mask are reused. Training-time differentiation configured in the source QNode is deliberately not reproduced in this phase.

## Checkpoint and reference parity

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

## Regression, dependencies, and frozen evidence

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

## Limitations and next phase

The manual model is forward-only and analytic. It does not reproduce PennyLane autodiff, parameter shift, training, or optimizer updates. Its no-entanglement circuit is architecture-parity tested, but no trained ablation checkpoint is available for a saved-weight parity claim. The selection JSON's absent 50-epoch checkpoint is not the same artifact as the physical E8 checkpoint used by the benchmark; the missing V4 warm-start prevents complete lineage reconstruction.

Recommended Phase 7 scope is manual classical backpropagation and the relevant quantum parameter-gradient calculation (including parameter shift), verified against finite differences and framework references, without training or changing saved research evidence. Do not proceed to Phase 7 before review.
