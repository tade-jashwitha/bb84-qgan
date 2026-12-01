# Phase 7: Manual gradient and optimizer implementation

> Historical Phase 7A status: partial at commit `2b63a98`. Phase 7B completed and verified the remaining approved scope; see [PHASE_7B_REPORT.md](PHASE_7B_REPORT.md).

## Scope and status

This commit adds explicit NumPy derivatives for stable BCE-with-logits and MSE, the V3 feasibility and V5 physical objectives, core linear/layer-normalization/softmax vector-Jacobian products, the Phase 5 conditional generator, and the Phase 6 hybrid QGAN generator. The QGAN circuit uses the parameter-shift rule for every independent rotation and encoded angle. Global gradient clipping and named-array Adam updates are provided.

**Phase 7 is partial.** The discriminator backward pass, complete V5 objective-to-parameter training step, complete straight-through Gumbel training integration, and optimizer parity tests against PyTorch remain outstanding. No trained model was updated, no checkpoint was saved, and no training or research reevaluation was performed. This implementation therefore makes no claim that the original training trajectory or checkpoints can be reproduced through the manual trainer.

## Mathematical implementation

For BCE-with-logits, the stable elementwise loss is `max(x,0) - xy + log(1+exp(-|x|))`, with derivative `sigmoid(x)-y`. MSE uses `(x-y)^2` and derivative `2(x-y)`, adjusted for the requested reduction.

Linear layers use `dX = G W`, `dW = G^T X`, and `db = sum_rows(G)`. Layer normalization uses the population variance over the feature axis and its closed-form centered derivative. Softmax uses `p * (g - sum(p*g))`. V4 circuit angles use `dL/dphi = [L(phi+pi/2)-L(phi-pi/2)]/2`, since each rotation generator has eigenvalues `+/-1/2` and every supported angle occurs once.

V5 physical objective gradients preserve the source hard-selected family in the forward calculation and use identity straight-through derivative for the family selection. V3 feasibility gradients retain their source soft-family weighting. Adam is non-AMSGrad with coupled weight decay and bias correction; default epsilon and betas are exposed.

## Verification performed

`tests/from_scratch/test_training_manual.py` was directly invoked with Python 3.11 and NumPy 2.4.6. The finite-difference checks for linear, layer normalization, BCE, V5 feasibility penalty, and hybrid QGAN parameter shift passed; Adam/clipping and generator gradient-shape checks passed. The test runner `pytest` is not installed in the available Python environments, so this was not a full repository test run. Torch/PennyLane numerical parity, checkpoint compatibility for training states, stochastic trajectory comparisons, integration testing, and the frozen artifact hash audit have not been completed for Phase 7.

## Remaining work

1. Implement manual discriminator backward, including spectral-normalization derivative and state-update behavior.
2. Wire the original V5 adversarial, policy, physical, and information objectives into complete G and D steps, with exact clipping and optimizer settings for each historical trainer.
3. Add deterministic Gumbel straight-through gradients and fixed-mask/dropout parity tests.
4. Compare gradients and Adam updates with Torch/PennyLane references, verify checkpoint inference compatibility, run all existing suites, recheck frozen artifact hashes, and exercise the guarded NumPy-only demonstration.
5. Only after these checks decide whether training is required. Existing checkpoints are inference-compatible inputs to the NumPy forwards; they do not contain optimizer moments. Demonstrating matched training updates from those checkpoints requires a fresh optimizer state, but does not itself require retraining the research models.
