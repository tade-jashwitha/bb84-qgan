# QGAN V4/V5 quantum generator mathematics

The frozen physical QGAN E8 model is the V4 hybrid architecture fine-tuned by `train_qgan_v5_physical.py`. Phase 6 implements its analytic forward path and the source no-entanglement circuit variant. It does not implement gradients, parameter shift, optimization, or training.

## Architecture and parameters

| Stage | Operation | Dimensions |
|---|---|---:|
| Input | Latent `z` concatenation is not used: source V4 encodes `z` and `c` separately | `z: (B,16)`, `c: (B,2)` |
| Condition normalization | `(c - center) / scale`, clipped to `[-4,4]`; center `[.08,.02]`, scale `[.03,.02]` | `(B,2)` |
| Latent encoder | `Linear(16,2)` then `pi*tanh` | `(B,2)` angles |
| Condition encoder | `Linear(2,2)` on clipped condition then `pi*tanh` | `(B,2)` angles |
| Initial state | Analytic circuit starts in `|00>` | `2` qubits, dimension `4` |
| Data encoding | For wire 0 then wire 1: `RY(z_angle[i])`, `RX(condition_angle[i])` | 4 rotations |
| Variational layer 0 | For wire 0 then 1: `RY(weights[0,i,0])`, `RZ(weights[0,i,1])`; then `CNOT(0→1)` | 4 rotations + CNOT |
| Variational layer 1 | Same independent rotations and CNOT topology | 4 rotations + CNOT |
| Measurement | Exact Born probabilities in basis `[00,01,10,11]` | `(B,4)` |
| Readout | Concatenate probabilities with the two clipped conditions; `Linear(6,32)`, `tanh`, `Linear(32,5)` | `(B,5)` logits |
| Policy mapping | Softmax family, sigmoid continuous heads, canonical PIR/probe masking | `(B,5)` |

Total circuit operation count is 14 per sample: four data-encoding rotations, eight trainable variational rotations, and two CNOTs. Circuit depth is two repeated variational layers, each ending in one directed CNOT from wire 0 to wire 1. The no-entanglement ablation keeps all dimensions, parameters, encoders, and readout identical and removes exactly those two CNOT operations; it executes 12 operations. Rotation parameters are not shared: each `(layer,wire,axis)` location has its own scalar. The trainable quantum tensor is `weights.shape == (2,2,2)` (8 parameters).

The classical trainable parameter count is 429: encoder linears `16→2` and `2→2` (40 total), readout linears `6→32` and `32→5` (389 total). The four condition center/scale values are nontrainable buffers. Total trainable parameters are **437**, matching the benchmark metadata (8 quantum, 429 classical). The QGAN checkpoint keys are `weights`, `condition_center`, `condition_scale`, `latent_encoder.{weight,bias}`, `condition_encoder.{weight,bias}`, `readout.0.{weight,bias}`, and `readout.2.{weight,bias}`. All checkpoint tensors are float32. Quantum circuit calculations use the Phase 1 complex128 statevector engine; the four analytic probabilities are cast to the source input dtype before classical readout.

## Equations

With (c_0=(0.08,0.02)), (s=(0.03,0.02)):

\[
c_s=\operatorname{clip}((c-c_0)/s,-4,4),\quad
\phi_z=\pi\tanh(W_z z+b_z),\quad
\phi_c=\pi\tanh(W_c c_s+b_c).
\]

For each operation in the source sequence, the state changes as \(|\psi'\rangle=U|\psi\rangle\). Single-qubit rotations use the verified Phase 1 half-angle matrices, e.g. (R_Y(\theta)=\begin{bmatrix}\cos(\theta/2)&-\sin(\theta/2)\\\sin(\theta/2)&\cos(\theta/2)\end{bmatrix}). CNOT uses control wire 0 and target wire 1 in the source/PennyLane wire convention. The Phase 1 engine uses wire 0 as the local least-significant bit; source wire `i` therefore maps to local wire `1-i`, and a source CNOT(0→1) maps to local wires `(1,0)`. This ordered mapping makes the final state array and returned probabilities already align with PennyLane's `[wire0,wire1]` basis order; there is no post-hoc probability relabeling.

For a normalized pure state, (p_j=|\psi_j|^2), (p_j\ge0), and (sum_j p_j=1). No measurements are sampled. Invalid state norms are rejected by the Phase 1 gate engine rather than repaired. Readout uses (r=[p_0,p_1,p_2,p_3,c_{s,0},c_{s,1}]), (h=\tanh(W_1r+b_1)), (o=W_2h+b_2). Then (w=\operatorname{softmax}(o_{0:2})), ((\alpha,\beta,\theta_n)=\operatorname{sigmoid}(o_{2:5})), and (a=[w_0,w_1,w_0\alpha,w_0\beta,w_1\theta_n]). The output angle is (	heta_E=(\pi/4)\theta_n).

## Checkpoint provenance and scope

The available `checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt` was loaded read-only with weights-only loading. Its tensor names/shapes strictly match this architecture. The frozen CPU benchmark JSON records this exact path and its SHA-256; the V5 physical training script identifies its method and V4 warm-start path. The warm-start V4 checkpoint itself is absent, so the full training lineage cannot be reconstructed from current files. Separately, `qgan_v5_checkpoint_selection.json` points to a different absent 50-epoch checkpoint and a different hash. That discrepancy is preserved: the frozen CPU benchmark's actual physical-run checkpoint is independently identified, but the selection metadata's referenced run is not present. The source no-entanglement model is implemented and parity-tested against its source architecture using independently initialized parameters; no trained no-entanglement checkpoint is in the available checkpoint inventory, so no checkpoint-level claim is made for that ablation.

The earlier simple `QuantumGenerator` prototype in `src/qgan/quantum_generator.py` is not the model associated with the V5 E8 checkpoint. The checkpoint-matched model is specifically `ConditionalQuantumGeneratorV4` from `src/qgan/quantum_generator_v4.py`, used by the V5 physical trainer.
