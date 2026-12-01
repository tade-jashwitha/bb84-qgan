# Phase 8 NumPy package architecture

`from_scratch` is the framework-independent research mathematics package. Importing it does not start a simulation or import Torch, PennyLane, Qiskit, SciPy, scikit-learn, JAX, or TensorFlow.

| Package area | Responsibility |
|---|---|
| `math/` | Basic linear algebra and probability primitives |
| `quantum/` | State vectors, density matrices, gates, Kraus channels, noise |
| `bb84/` | Alice/Bob, protocol engine, Eve models, information metrics |
| `statistics/` | Distributions, confidence intervals, hypothesis tests |
| `dataset/` | Schema validation, feature conversion, normalization, batching |
| `models/` | Classical/quantum generators, discriminator, activations and layers |
| `training/` | Losses, explicit VJPs, parameter shift, clipping, NumPy Adam and controlled updates |
| `config.py` | Validated dataclass configuration and model construction |
| `reproducibility.py` | Named RNG streams and execution provenance |
| `checkpoint.py` | Safe, versioned JSON + NPZ local checkpoints |
| `pipeline.py` | Fixed-input, synthetic-only end-to-end smoke demonstration |
| `cli.py`, `__main__.py` | Optional command-line entry point |

The Phase 8 pipeline composes already-reviewed Phase 1–7 functions. It does not access research datasets, train production models, run adaptive searches, or rewrite result files. The optional legacy checkpoint inspection script under `tools/` is separate from production imports and needs PyTorch only when explicitly invoked.

```text
configuration + named RNG streams
        ├── quantum state/noise ── BB84 engine ── Wilson metrics
        │                                    └── synthetic schema record
        └── synthetic model init ── cGAN / QGAN ── discriminator
                                          └── controlled V5 manual update
                                                └── synthetic JSON + NPZ checkpoint
```
