# Phase 7B: Mathematical training completion and verification

**Status: COMPLETE for the approved mathematical training scope.** This completes the Phase 7A partial implementation. It does not run research training, modify the original research method, or claim historical training-trajectory reproduction. Full deployment and research checkpoint training-state migration remain outside this phase.

## Repository state and preservation

- Repository/worktree: `C:\Users\lenovo\BB84_QGAN_from-scratch-implementation`
- Branch: `from-scratch-implementation`
- Phase 7A parent: `2b63a9835a97465d50f707b37e4f35bcc2b3b069`
- The original checkout was not changed; all Phase 7B edits are confined to this worktree.
- Existing research artifacts were not overwritten, regenerated, or used for optimization. All **15/15** frozen dataset, checkpoint, result, and evaluation SHA-256 values matched the Phase 1 manifest.
- The separate metadata discrepancy remains: a QGAN selection record references an absent `qgan_v5_full_50epochs_seed42` checkpoint, while the available model is `qgan_v5_physical_run1`. No trained-checkpoint parity is claimed for the missing path.

## Phase 7A audit and corrections

The Phase 7A losses and core formulas were checked against source code and reference gradients. The audit found that the classical generator backward pass reran a different forward path: it dropped the Gumbel sample and did not guarantee reuse of the forward dropout masks. The Phase 7B changes add explicit caches for those values and accept the forward result used to form the loss. The hard forward remains one-hot; its backward uses the soft temperature-scaled Gumbel derivative.

The discriminator forward cache now retains the exact effective weights, detached spectral vectors and dropout masks used by that forward. The backward pass returns named gradients for all trainable discriminator parameters and cotangents for policy and condition inputs. Frozen-discriminator mode computes input cotangents without returning parameter gradients. Spectral vectors are buffers, not trainable parameters, and retain the reference training/evaluation update behavior.

Phase 7A's `ParameterCollection` owns copies, so the synthetic trainer uses direct references to the actual layer arrays instead of optimizing those snapshots. The provided controlled step does not serialize model checkpoints.

## Discriminator and spectral-normalization mathematics

The source architecture is unchanged: seven concatenated policy/condition features, hidden widths 128 and 64, scalar raw logit, spectral-normalized linear layers, LeakyReLU slope 0.2, and dropout after each hidden activation. The implementation remains dimension-generic so the same backward code can be tested with small disposable networks.

For each linear layer, with row-batched inputs `X` and logit cotangent `G`, the gradients are `dX = G W_eff`, `dW_eff = G.T X`, and `db = sum_rows(G)`. The hidden backward applies the cached inverted-dropout mask, followed by the source LeakyReLU derivative and the next linear VJP.

For `W_eff = W/sigma` and detached `u,v`, where `sigma = u.T W v`, the implementation uses:

`dW = G/sigma - sum(G*W) * outer(u,v)/sigma^2`.

The installed Torch spectral-normalization parametrization was inspected and compared directly. Its `eps=1e-12` normalizes power-iteration vectors; it does not add epsilon to the scalar sigma denominator. One training power iteration updates `u` then `v`; evaluation uses the stored vectors. No SVD approximation is used.

## Generator, Gumbel, losses, quantum gradients, and optimizer

- **Classical generator:** Explicit VJPs cover every trunk/head Linear, feature-axis LayerNorm, LeakyReLU, inverted dropout, sigmoid, softmax/Gumbel family selection, policy masks, and latent/condition inputs. The fixed-mask Torch comparison covers all parameter and input gradients.
- **Straight-through Gumbel-Softmax:** With fixed uniform samples, the hard output is exactly one-hot. Its surrogate gradient is `p * (g - sum(p*g, axis)) / tau`; both the direct operation and generator policy-mask path match PyTorch autograd. Hard argmax was not finite-differenced.
- **V3/V5 losses:** BCE-with-logits and MSE retain mean reduction conventions and stable BCE evaluation. V3 family-weighted feasibility and V5 hard-selected forward/straight-through family-gate objective retain source coefficients, entropy base-2/clamp behavior, and active-violation rules. Synthetic Torch comparisons passed for V3/V5 values and gradients.
- **Hybrid QGAN:** Every supported `RY`, `RX`, and `RZ` gate occurrence has its own parameter-shift calculation. In the current V4 architecture, every stored rotation and encoded angle occurs exactly once, so `dL/dphi = (L(phi+pi/2)-L(phi-pi/2))/2` applies to probability cotangents. Classical readout, latent encoder, condition encoder, condition clipping, and input gradients use the chain rule. No nonlinear end-to-end loss is shifted as if it were a gate observable.
- **Adam and clipping:** Adam matches Torch's non-AMSGrad equation and epsilon placement, supports named parameter groups, per-parameter steps and missing gradients, and implements coupled weight decay. Global L2 clipping uses the Torch coefficient including `1e-6` denominator safeguard. V5 controlled updates use the original generator clipping threshold of 1.0 when requested.
- **Controlled update:** `controlled_v5_step` uses synthetic data only, updates D first, then G; D gradients are accumulated from real and detached fake batches. Its G step includes adversarial BCE, `0.1*MSE`, `+2*feasibility`, and `-2*information`, freezes D parameters while retaining its policy-input gradient, clips G gradients, and updates Adam state. Spectral buffers can still update during D's frozen G forward as in the reference training mode.

## Numerical reference errors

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

## Test and execution results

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

`python -m from_scratch.training.demo`

It dynamically displays input vectors, forward outputs/logits, hard/soft Gumbel values, D/G losses and representative gradients, an analytic quantum probability and parameter-shift derivative, clipping norm, Adam moments, and synthetic parameter values before/after updates.

## Preservation, limitations, and completion

No original model was retrained; no production-scale optimization or adaptive policy experiment ran. No checkpoints, result files, datasets, or paper were changed. Existing Phase 1–6 regression tests continue to verify checkpoint inference mapping and parity for the available checkpoint files. This phase demonstrates mathematical gradients and synthetic optimizer updates, **not** an identical historical training trajectory. Phase 8 read-only inspection found that the available saved research checkpoints contain Torch optimizer state dictionaries; Phase 7B did not map or verify those states through NumPy Adam. One QGAN lineage path is absent as documented above. See [PHASE_8_REPORT.md](PHASE_8_REPORT.md) for the corrected checkpoint metadata statement.

The NumPy optimizer is a controlled mathematical training component, not a drop-in production checkpoint manager. Full save/resume workflows, original training scripts, stochastic training-trajectory reproduction, and reevaluation of research conclusions remain outside Phase 7B. These are not blockers for the explicitly scoped mathematical implementation and reference-validation phase.

**Phase 7 is complete** for the approved scope: discriminator and generator backpropagation, spectral normalization, hard/soft Gumbel straight-through gradients, controlled V5 classical and hybrid training updates, loss/optimizer parity, finite-difference checks, Torch/PennyLane comparisons, regression suites, and frozen-artifact integrity all passed.

### Recommended Phase 8 scope

Only after separate approval, Phase 8 can design the isolated manual training package's configuration/checkpoint interoperability and a larger scale controlled reproducibility study. Do not retrain research models or change reported results without a specific approved plan.
