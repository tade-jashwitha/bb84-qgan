# Existing architecture assessment

## Source-verified model structure

| Component | Source implementation | Trainable parameters and evidence |
|---|---|---|
| Classical generator | Concatenate latent width 16 and condition width 2. Two blocks of Linear, LayerNorm, LeakyReLU(0.2), and Dropout(0.1), each width 128. Heads emit two family logits, two parameters for the existing policy, and one probe scalar; a mask creates a five-value policy. | 20,101 generator parameters in the stored CPU benchmark |
| Hybrid quantum generator | Separate 16→2 latent and 2→2 condition encoders; centered/scaled conditions; two-qubit statevector circuit; two variational layers with four trainable rotations each and one directed CNOT per layer; four analytic probabilities plus two scaled conditions; 6→32 tanh→5 readout. | 437 generator parameters: 8 quantum and 429 classical. Four data rotations + eight trainable rotations + two CNOTs = 14 logical operations/sample. |
| Discriminator | Concatenate five policy values and two condition values; spectral-normalized Linear 7→128→64→1 with LeakyReLU and Dropout after the hidden layers; return raw logit. | Its affine layers have 9,345 trainable parameters under the documented default. |
| Simulator | Source QGAN uses PennyLane default.qubit with analytic probabilities. Phase 9 implements its supported circuit with a four-amplitude NumPy statevector. | Exact classical simulation for two qubits; no physical quantum processor or shot-noise experiment was used. |

The architecture details agree with src/cgan/models.py, src/qgan/quantum_generator_v4.py, the training/evaluation scripts, and the Phase 9 mathematical documentation.

## Efficiency and expressiveness

The QGAN has about 46 times fewer trainable generator parameters than the cGAN. That is a parameter-count comparison only. The hybrid model still has 429 classical trainable parameters, and its two-qubit circuit represents a four-amplitude state. The full statevector method requires storage proportional to 2^n amplitudes and gate work proportional to gate count times 2^n; the current n=2 case is very small and does not establish scalable quantum expressiveness.

The stored CPU benchmark reports that the QGAN path is slower than the cGAN path at every tested batch size. Raw QGAN/cGAN latency ratios range from about 35.9 at batch 1 to 448.7 at batch 32; with the Wilson decoder the recorded ratios range from about 5.1 to 237.3. These are historical simulator measurements on the environment in that JSON, not a current device benchmark. They demonstrate that fewer parameters did not mean lower inference latency in this implementation.

The classical and quantum models are not capacity-matched. A useful future study would also compare against simple, transparent models that directly fit the defensive task, with equal data access, tuning budget, validation protocol, and compute accounting.

## Ablation evidence

The stored five-model ablation covers four conditions and ten trials per condition. It compares the QGAN V5 E8 with E10 ablation checkpoints; the no-entanglement model is reported as having an entangled V4 warm start. The no-entanglement result is numerically close to the full QGAN in that exploratory set. This cannot isolate entanglement's causal effect because the trained ablation checkpoint and training histories do not provide a clean matched initialization/training comparison.

## Better comparison candidates for a defensive task

Use the following order before proposing a quantum learner:

1. Predeclared threshold rules using calibration limits and a binomial confidence bound.
2. Logistic regression or a generalized linear model for interpretable channel classification.
3. A calibrated tree ensemble or random forest for nonlinear classical performance.
4. A temporal detector such as a simple change-point or EWMA/CUSUM rule if the task is a stream.
5. An optional hybrid circuit only if a precise task-specific question survives the statistical and classical baselines.

Score detection sensitivity at a fixed false-alarm rate, calibration, Brier score, precision/recall under declared prevalence, false-alarm burden, detection delay for streams, and abstention coverage. Report wall-clock and compute budgets, not only parameter counts. Do not use QBER-only classification as a security proof.

## Phase 10 decision

Preserve both research generators unchanged and keep them outside the defensive decision path. The architecture proposal in PROPOSED_SYSTEM_ARCHITECTURE.md separates the original research models from the future monitor and key-security analysis.