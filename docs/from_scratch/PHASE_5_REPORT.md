# Phase 5 report: classical GAN forward propagation

## State and scope

- Baseline: clean `from-scratch-implementation` at Phase 4 commit `2a9ca3f05d5afe315b13ebe0f9577bc400776e5c`.
- The implementation is confined to `from_scratch/models`, the NumPy demo, Phase 5 tests, and these Phase 5 documents. Original `src/`, experiment scripts, tests, checkpoint, results, and dataset files are unchanged.
- The five pre-existing modified cGAN source files in the user's `main` checkout were inspected read-only. After stripping docstrings, their executable ASTs match the isolated source versions; the edits are educational documentation/comments, so no competing executable model architecture was found.
- Phase 5 is forward-only. Backpropagation, the Gumbel straight-through estimator, optimizer logic, GAN training, and quantum models remain out of scope.

## Architecture audit

`src/cgan/models.py` defines the architecture. `experiments/train_cgan_v5_matched.py` constructs the saved model with generator `(latent_dim=16, condition_dim=2, hidden_dims=[128,128], dropout=0.1)` and the discriminator defaults `(policy_dim=5, condition_dim=2, hidden_dims=[128,64], dropout=0.1, use_spectral_norm=True)`. The V5 evaluation script strictly loads the generator state dict and sets it to evaluation mode.

The epoch-10 matched cGAN checkpoint contains generator/discriminator state dicts, optimizer states, epoch, seed, batch and training-method metadata, but **does not store model constructor configuration**. Architecture was derived from tensor shapes and verified against the training script and evaluation loader; no dimension mismatch was found. The generator state has 14 tensors: trunk Linear 18→128, LayerNorm(128), Linear 128→128, LayerNorm(128), then heads 128→2, 128→2, and 128→1. The discriminator has 12 tensors: spectral Linear 7→128, 128→64, and 64→1, with LeakyReLU and dropout between the first two affine layers. The generator concatenates `[z,c]`, returns family weights, alpha, beta, normalized angle, angle in radians, family logits, and canonical masked policy. The discriminator returns one raw real/fake logit, with no sigmoid. The matched-checkpoint training script uses the model's default Gumbel temperature `tau=1.0` and `hard=False`; the separate general `CGANTrainer` has an annealed schedule, but that trainer did not produce this matched checkpoint.

| Model | Dimensions and parameters | Trainable count |
|---|---|---:|
| Generator | 18→128→128; heads 128→2, 128→2, 128→1; LayerNorm after both trunk linears | 20,101 |
| Discriminator | 7→128→64→1; spectral normalization on all linears | 9,345 |

The discriminator state includes 392 saved spectral-normalization vector elements beyond trainable values. Its 9,737 total state array entries include those vectors. Linear weights use `[out,in]` orientation; biases and LayerNorm scale/offset are one-dimensional. Saved model tensors are float32. Both models default to float32. No source cGAN library or test files were changed.

## Operations implemented

`from_scratch.models` includes named shape-checked parameters, affine layers, stable ReLU/LeakyReLU/sigmoid/tanh/softmax, feature-axis population LayerNorm with epsilon `1e-5`, inverted dropout, PyTorch-compatible spectral-normalized Linear power iteration, Gumbel-Softmax forward sampling, masked policy composition, and the exact conditional generator/discriminator forward architectures. Reference parity tests alone import PyTorch. The generator's original initialization bounds are implemented, although framework RNG streams are not promised to match. Manual Gumbel hard mode returns the hard one-hot forward value and deliberately provides no gradient.

## Checkpoint mapping and parity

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

## Verification status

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

## Limitations and next phase

This stage does not provide automatic differentiation. The hard Gumbel mode is forward-equivalent only; its straight-through gradient is explicitly deferred. Checkpoint metadata lacks a serialized architecture config, so construction relies on verified tensor shapes plus the training/evaluation source. Random initialization values and random dropout/Gumbel sequences are not expected to match across frameworks, but their distributions and explicit-mask/uniform pathways are covered. Phase 6 may implement the quantum generator forward path using the verified Phase 1–3 statevector and gate APIs; do not begin it until Phase 5 review.
