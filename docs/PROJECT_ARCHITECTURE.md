# Project Architecture

This consolidated reference replaces multiple development-era documents. Original local copies are preserved in the organization worktree but are not included as separate public files.


## BB84-QGAN 2.0 — Final project report

### Project status

The Phase 1–16 software implementation is complete for its stated simulated and educational scope. This means the implemented paths, checks, documentation, and fixed demonstrations are present; it does **not** mean the research claims have been independently reproduced, QKD security has been certified, quantum advantage has been shown, or a paper has been accepted.

### System in brief

The project comprises (1) the original Qiskit/PennyLane research implementation and frozen checkpoints/results, (2) a separate Python+NumPy, source-specific mathematical implementation with quantum state/channel, BB84, statistics, dataset, GAN/QGAN, explicit gradient and optimizer paths, (3) a separate benign-channel defensive dataset and transparent baseline comparison, (4) a conditional finite-key educational evaluator, and (5) a local Streamlit teaching/evidence browser. Exact boundaries and formula-to-source locations are in [architecture](PROJECT_ARCHITECTURE.md) and [mathematics guide](MATHEMATICAL_REFERENCE.md).

### Main evidence

- Existing unit and numerical-parity evidence is enumerated in [validation](VALIDATION_AND_COMPLIANCE.md) and the Phase 9 [validation tables](VALIDATION_AND_COMPLIANCE.md).
- Phase 11 used 360 synthetic runs, 120 scenario groups, six benign channel categories and group-separated train/validation/test/held-out-condition partitions. Direct observed QBER had the lowest test and held-out-condition MAE among the evaluated methods. This is a simulator benchmark, not physical QKD validation.
- The two-qubit QGAN is classically simulated. The original saved comparisons are narrow, historical and checkpoint-dependent; complete original training lineage is not reconstructed.
- The finite-key example illustrates one published theorem under its own assumptions. It consumes fixed synthetic example inputs and returns no certified key.

### Publication recommendation

The original paper manuscript is absent. A proposed draft is supplied, clearly labeled. The generative-method reproducibility study and the newer benign-channel statistical benchmark have different tasks and evidence; publication plans should treat them as two papers or two separate submissions. The Phase 11 direct-estimator result should be reported even though it does not favor a neural model.

### Remaining work outside this phase

Human browser review at actual desktop/mobile viewport sizes; author/institution metadata; independent research reproduction; independent QKD/cryptographic review; protocol and device characterization sufficient for a real proof; and any future paper submission. No additional implementation phase is authorized by this report.


## Final system architecture

### Layered view

```mermaid
flowchart TD
  A[Original research code and frozen evidence] --> B[From-scratch Python and NumPy mathematics]
  B --> C[Fixed synthetic demos and reproducibility pipeline]
  B --> D[Phase 13 observation parser and defensive assessment]
  E[Phase 11 JSONL and baseline JSON] --> F[Read-only frontend adapters]
  D --> F
  G[Phase 14 conditional finite-key evaluator] --> F
  B --> F
  F --> H[11-page local Streamlit laboratory]
```

The diagram shows data and call boundaries, not a single runtime or security protocol. The original research package and the framework-independent implementation coexist; they are not interchangeable checkpoints or training histories.

### Components and boundaries

| Component | Implementation | Inputs/outputs | Boundary |
|---|---|---|---|
| Original research | Existing Qiskit/PennyLane/Torch code, frozen files | Research configurations, trained checkpoints, historical CSV/JSON | Historical findings; do not retrain or infer lineage that is absent |
| Mathematical core | `from_scratch/` Python + NumPy | Fixed arrays, states, protocol parameters; numerical outputs | Source-specific supported domain, not a universal quantum/statistics library |
| Defensive task | `from_scratch/defensive/`, Phase 11 JSONL and baseline | Benign channel counts and Wilson features; expected simulator QBER estimate | Synthetic channel support only |
| Assessment | `from_scratch/defensive_assessment/` | Validated numeric count observation; explanation/status | Does not infer an adversary or certify security |
| Finite-key education | `from_scratch/finite_key_education/` | Explicit theorem-profile fields and synthetic demo | TLGR assumptions unverified; `certified=false` |
| Frontend | `frontend/app.py`, `pages/`, `adapters/` | Read-only repository evidence and fixed educational controls | Local visualization; no checkpoint loading, training, arbitrary path/command, live QKD or cryptographic key |

### Core paths

Quantum gate and state/density calculations are in `from_scratch/quantum/`; Kraus channels and noise composition are in the same package. BB84 preparation, sampling and sifting live under `from_scratch/bb84/`. Project-owned statistics and Wilson calculations are under `from_scratch/statistics/`; schemas, normalization and batches under `from_scratch/dataset/`. Classical and hybrid models are in `from_scratch/models/`; explicit backward, quantum parameter shift, losses, clipping and Adam are in `from_scratch/training/`. The repeatable composition and safe JSON+NPZ checkpoint are `synthetic_demo_pipeline.py` and `checkpoint.py`.

Frontend pages are: overview; gates/states; noise/BB84; statistics; GAN architectures; manual training math; defensive dataset/baselines; assessment; finite-key education; validation/reproducibility; study guide/viva. Adapter code maps controls to existing functions rather than rewriting them.

### Runtime dependency boundary

The mathematical production package uses Python standard library and NumPy. Torch/PennyLane/Qiskit/SciPy/scikit-learn are framework/reference dependencies for original research or validation tests, not the package's production inference path. Streamlit and Matplotlib are isolated in `frontend/requirements.txt`. A NumPy dependency is present; the project is not library-free.


## Final system architecture

This is an implementation diagram and dimension summary derived from the final source tree. It describes the supported model configuration, not every optional hidden width accepted by the lower-level classes. The configurable modules retain their original checkpoint-compatible defaults.

### End-to-end software/data flow

```mermaid
flowchart TD
    CFG[Validated config] --> RNG[Named NumPy RNG streams]
    RNG --> ALICE[Alice bits and bases]
    ALICE --> PREP[BB84 state preparation]
    PREP --> EVE[Existing optional Eve interaction]
    NOISE[Kraus noise model] --> EVE
    EVE --> BOB[Bob basis measurement]
    BOB --> SIFT[Basis reconciliation and sifting]
    SIFT --> METRIC[QBER, information and Wilson evaluation]
    METRIC --> REC[Schema-validated synthetic/data record]
    REC --> FEATURES[Condition/policy feature mapping]
    FEATURES --> CG[Classical generator]
    FEATURES --> QG[Two-qubit quantum generator]
    CG --> DISC[Conditional discriminator]
    QG --> DISC
    DISC --> LOSS[Source V5 objectives]
    LOSS --> BP[Manual VJPs / parameter shift]
    BP --> OPT[NumPy clipping and Adam]
    CFG --> CHECK[Versioned JSON + NPZ checkpoint]
    OPT --> CHECK
```

The Phase 8 integrated smoke pipeline uses fixed synthetic inputs and disposable models. It does not load the research datasets or checkpoints. The actual protocol engine and dataset loader are separately exercised read-only by their tests.

### Classical generator

Default inputs are `z ∈ R^(B×16)` and observable condition `c ∈ R^(B×2)`, concatenated into width 18. Each of two blocks is `Linear → LayerNorm → LeakyReLU(0.2) → Dropout(0.1)`.

```mermaid
flowchart LR
    IN[z:16 || c:2] --> L1[Linear 18→128]
    L1 --> N1[LayerNorm 128]
    N1 --> A1[LeakyReLU 0.2]
    A1 --> D1[Dropout 0.1]
    D1 --> L2[Linear 128→128]
    L2 --> N2[LayerNorm 128]
    N2 --> A2[LeakyReLU 0.2]
    A2 --> D2[Dropout 0.1]
    D2 --> FH[Family head 128→2]
    D2 --> PH[PIR head 128→2]
    D2 --> TH[Probe head 128→1]
    FH --> SM[Softmax / optional ST Gumbel]
    PH --> SIG1[Sigmoid α, β]
    TH --> SIG2[Sigmoid θ norm]
    SM --> MASK[Canonical five-value policy mask]
    SIG1 --> MASK
    SIG2 --> MASK
```

The mask output is `[w_PIR, w_probe, w_PIR*alpha, w_PIR*beta, w_probe*theta_norm]`. With defaults, trainable parameter count is 20,101. The hard family Gumbel path is used only in training; evaluation uses the two-family softmax.

### Quantum generator

The source V4/V5 hybrid QGAN accepts `z (B,16)` and `c (B,2)`. Fixed normalization buffers are center `[0.08,0.02]`, scale `[0.03,0.02]`, then clip to `[-4,4]`. Separate encoders are Linear `16→2` and Linear `2→2`; tanh outputs are multiplied by pi to form two latent and two condition angles.

#### Exact gate sequence

Statevector starts at `|00>`. `q0`/`q1` below refer to source PennyLane wire labels; source wire 0 is represented as the more significant bit in the probability output ordering `[00,01,10,11]`.

1. Data encoding: `RY(z0)` on q0, `RX(c0)` on q0; then `RY(z1)` on q1, `RX(c1)` on q1.
2. For each variational layer `l=0,1`:
   - q0: `RY(weights[l,0,0])`, then `RZ(weights[l,0,1])`.
   - q1: `RY(weights[l,1,0])`, then `RZ(weights[l,1,1])`.
   - `CNOT(control=q0,target=q1)`.
3. Evaluate `p_i=|psi_i|²` analytically. The implementation does not sample the circuit measurement.

The full circuit therefore has 4 data rotations, 8 trainable rotations and 2 CNOTs: 14 operations/sample. The supported CNOT-free ablation omits exactly those 2 CNOTs and keeps 12 operations. It has the same parameter tensor shape `(2,2,2)` and 437 trainable parameters (8 quantum, 429 classical). Center/scale are non-trainable buffers. No rationale beyond the source architecture is asserted for its two-qubit size or entanglement choice.

```mermaid
flowchart LR
    Z[z:16] --> EZ[Linear 16→2, tanh×π]
    C[c:2] --> CN[center/scale, clip ±4]
    CN --> EC[Linear 2→2, tanh×π]
    EZ --> ENC[RY/RX data encoding]
    EC --> ENC
    ENC --> V1[Variational layer 1: q0 RY/RZ; q1 RY/RZ; CNOT 0→1]
    V1 --> V2[Variational layer 2: q0 RY/RZ; q1 RY/RZ; CNOT 0→1]
    V2 --> PR[Analytic four Born probabilities]
    PR --> RD[Concat with c scaled: 6→32 tanh→5]
    CN --> RD
    RD --> POL[2 softmax family + 3 sigmoid heads]
    POL --> MASK[Same canonical five-value mask]
```

### Discriminator

Concatenated width is `policy 5 + condition 2 = 7`. The layers are spectral-normalized Linear `7→128`, `128→64`, and `64→1`. LeakyReLU(0.2) and dropout(0.1) follow only the first two layers. Output is a raw scalar logit; sigmoid is part of the BCE formula when interpreted as a probability, not appended to the discriminator output. The trainable affine parameter count is 9,345. Spectral-normalization `u,v` vectors are model state buffers (392 scalar buffer values across three layers), not trainable parameters.

### Training and gradient flow

```mermaid
flowchart TD
    REAL[Real policy batch] --> D1[D BCE real]
    LATENT[z, condition] --> GEN[Generator forward]
    GEN --> FAKE[Fake policy; detached for D update]
    FAKE --> D2[D BCE fake]
    D1 --> DGRAD[Manual D VJPs]
    D2 --> DGRAD
    DGRAD --> DOPT[Adam D update]
    GEN --> DGEN[D forward with D weights frozen]
    DGEN --> GLOSS[Adversarial BCE + 0.1 MSE + 2 feasibility - 2 information]
    GLOSS --> DG[Manual D input VJP]
    DG --> GG[Generator manual backprop OR QGAN shift + classical chain rule]
    GG --> CLIP[Global norm clip, max 1]
    CLIP --> GOPT[Adam G update]
```

The synthetic `controlled_v5_step` runs D before G, uses independent fixed masks/uniform values in reproducibility tests, preserves D's input derivative during the generator step, and checks D trainable parameters stay fixed during that update. Spectral buffers may update when the D executes in training mode, consistent with the reference forward behavior.

For each supported quantum rotation, a parameter shift evaluates the observable/probability cotangent at `phi±pi/2`, then encoder and readout derivatives propagate classically. It is not finite-differencing an entire arbitrary nonlinear loss.

### Dependency architecture

```mermaid
flowchart LR
    PKG[from_scratch production] --> STD[Python standard library]
    PKG --> NP[NumPy arrays, elementwise kernels, RNG]
    REF[Original src / experiments] --> TORCH[PyTorch]
    REF --> PL[PennyLane]
    REF --> QISKIT[Qiskit / Aer]
    TEST[Reference parity tests] --> REF
    TEST --> PKG
    TOOL[Optional legacy .pt descriptor tool] --> TORCH
```

There is no edge from production `from_scratch` to original `src/` or framework code. The reference implementation remains intact. The exact production module inventory is in [PRODUCTION_API_INVENTORY.md](PROJECT_ARCHITECTURE.md).


## Phase 8 NumPy package architecture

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
| `synthetic_demo_pipeline.py` | Fixed-input, synthetic-only end-to-end smoke demonstration |
| `command_line_interface.py`, `__main__.py` | Optional command-line entry point |

The Phase 8 pipeline composes already-reviewed Phase 1–7 functions. It does not access research datasets, train production models, run adaptive searches, or rewrite result files. The optional legacy checkpoint inspection script under `tools/` is separate from production imports and needs PyTorch only when explicitly invoked.

```text
configuration + named RNG streams
        ├── quantum state/noise ── BB84 engine ── Wilson metrics
        │                                    └── synthetic schema record
        └── synthetic model init ── cGAN / QGAN ── discriminator
                                          └── controlled V5 manual update
                                                └── synthetic JSON + NPZ checkpoint
```


## Final implementation report

### Result

The project implements the existing BB84-QGAN mathematics and supported training steps in Python and NumPy, retaining the original Torch/Qiskit/PennyLane/SciPy code as a reference. It preserves the original data schema, architecture, parameter conventions, QBER/statistical definitions, and available checkpoint inference mapping. It does not claim to recreate the complete research training run or reproduce the paper's scientific conclusions independently.

### Architecture at a glance

- **BB84:** Alice encodes Z/X states; Bob measures in his basis; the engine applies the existing interaction model and configured channel, reconciles bases, computes sifted errors/QBER and conditional information.
- **Classical generator:** `z(16)` plus condition `c(2)` passes through two 128-wide Linear–LayerNorm–LeakyReLU–Dropout blocks. Three heads produce two family scores, two PIR parameters, and a normalized probe angle; masks create a five-value canonical policy.
- **Quantum generator:** Separate `16→2` and `2→2` classical encoders drive a two-qubit statevector circuit. Two variational layers each apply four trainable rotations and a directed CNOT. Four analytic probabilities plus two scaled conditions feed `6→32 tanh→5` readout. Default state has 437 trainable parameters.
- **Discriminator:** Seven input values (five policy plus two conditions) pass through spectral-normalized `7→128→64→1` Linear layers, with LeakyReLU/dropout after the first two, producing a raw logit.
- **Manual training:** Explicit VJPs, source-compatible hard/straight-through family gating, analytic parameter-shift at each circuit rotation, global clipping, and named Adam updates support controlled synthetic V5 steps.

The complete dimensions and executable flow are derived from source in [FINAL_SYSTEM_ARCHITECTURE.md](PROJECT_ARCHITECTURE.md). Equations/functions/tests are in [FORMULA_TO_CODE_MAPPING.md](MATHEMATICAL_REFERENCE.md).

### Dependency claim

Production package import and supported execution require Python 3.11+ and NumPy. Optional framework packages are used by reference tests and the read-only legacy checkpoint descriptor tool only. The exact final environments and import checks are reported in [VALIDATION_RESULTS.md](VALIDATION_AND_COMPLIANCE.md).

### Preservation and limitation

No existing model was retrained; frozen research result, dataset, checkpoint, and paper files remain unmodified. The missing QGAN warm-start and selection checkpoint, unavailable no-entanglement trained checkpoint, and unresolved historical optimizer-state mapping prevent complete training-lineage reconstruction. See [LIMITATIONS_AND_REPRODUCIBILITY.md](RESEARCH_AND_REPRODUCIBILITY.md).

### Faculty review

Start with [USER_GUIDE.md](GETTING_STARTED.md), then run the ordered [demonstration guide](FACULTY_GUIDE.md). The central summary, numerical evidence, and viva answers are in [PHASE_9_REPORT.md](DEVELOPMENT_HISTORY.md), [VALIDATION_RESULTS.md](VALIDATION_AND_COMPLIANCE.md), and [FACULTY_VIVA_QUESTIONS.md](FACULTY_GUIDE.md).


## Production module and API inventory

Generated from the Phase 9 source tree with Python AST. This inventory covers every production `.py` file under `from_scratch/`, including demonstration and command modules. Private helpers (leading underscore) are omitted except where they define the algorithm and are described in the relevant mathematical reference.

### `from_scratch/__init__.py`

Explicit NumPy mathematical implementation of BB84-QGAN components.  This package is framework independent. Importing it has no execution side effects.

Public API: No public top-level class or function.

### `from_scratch/__main__.py`

`python -m from_scratch` entry point.

Public API: No public top-level class or function.

### `from_scratch/bb84/__init__.py`

From-scratch BB84 protocol simulation, implemented with Python and NumPy.

Public API: No public top-level class or function.

### `from_scratch/bb84/state_preparation.py`

BB84 sender state preparation using only the Phase 1 NumPy engine.

Public API: `generate_random_bits(n, rng)`; `generate_random_bases(n, rng)`; `prepare_bb84_state(bit, basis)`; `prepare_bb84_density(bit, basis)`; `class Alice` (methods: `generate`, `prepare`)

### `from_scratch/bb84/eavesdropping_models.py`

Existing synthetic Eve models in explicit NumPy quantum mathematics.

Public API: `class InterceptResendModel` (methods: `theoretical_qber_by_basis`, `theoretical_information_gain`); `build_probe_unitary(theta_E)`; `class FuchsPeresBrandtModel` (methods: `theoretical_disturbance`, `theoretical_information_gain`); `class ControlledRotationModel` (methods: `theoretical_disturbance`, `theoretical_information_gain`); `probe_joint_density(carrier_state, model)`; `controlled_rotation_eve_basis(model)`

### `from_scratch/bb84/measurement.py`

Born-rule BB84 measurement and classical basis reconciliation.

Public API: `generate_random_bases(n, rng)`; `born_probabilities(state, basis)`; `measure_state(state, basis, rng)`; `reconcile_bases(alice_bases, bob_bases, alice_bits, bob_bits)`; `error_statistics(alice_sifted_bits, bob_sifted_bits)`

### `from_scratch/bb84/protocol_simulator.py`

Pure Python/NumPy end-to-end BB84 simulation (no framework imports).

Public API: `class BB84SimulationResult`; `class BB84Engine` (methods: `simulate`)

### `from_scratch/bb84/protocol_metrics.py`

BB84 finite-sample metrics matching the project's plug-in conventions.

Public API: `binary_entropy(p)`; `conditional_mutual_information(alice, eve, bases)`; `theoretical_probe_information(theta_E)`

### `from_scratch/checkpoint.py`

Safe, framework-independent local model checkpoint format (JSON + NPZ).  Only numeric arrays are loaded; NumPy pickle support is always disabled. Saving refuses an existing target directory and publishes via an atomic rename.

Public API: `class CheckpointError`; `class LoadedCheckpoint`; `architecture_of(model)`; `model_config(model)`; `model_arrays(model)`; `save_checkpoint(path, model)`; `load_checkpoint(path)`; `restore_model(checkpoint)`; `restore_optimizer(model, checkpoint)`; `inspect_checkpoint(path)`

### `from_scratch/command_line_interface.py`

Command-line interface for the framework-independent mathematical package.

Public API: `build_parser()`; `main(argv)`

### `from_scratch/config.py`

Validated configuration objects for the independent mathematical package.

Public API: `class ModelConfig`; `class TrainingConfig`; `class ConditionNormalizationConfig`; `class NoiseConfig`; `class PipelineConfig`; `model_config_to_dict(config)`; `pipeline_config_to_dict(config)`; `pipeline_config_from_dict(data)`; `build_model(config, parameters)`

### `from_scratch/dataset/__init__.py`

Framework-independent readers and batches for frozen BB84 policy datasets.

Public API: No public top-level class or function.

### `from_scratch/dataset/batch_iterator.py`

Deterministic and weighted NumPy minibatches with PyTorch loader semantics.

Public API: `class BatchIterator` (methods: `indices`); `create_policy_datasets(records)`

### `from_scratch/dataset/loader.py`

Read-only JSON loading and metadata inspection for frozen dataset files.

Public API: `load_dataset(path)`; `inspect_dataset(path)`

### `from_scratch/dataset/normalization.py`

NumPy implementation of the original two-feature condition normalizer.

Public API: `class ConditionNormalizer` (methods: `fit_from_training_records`, `transform`, `inverse_transform`, `to_dict`, `from_dict`)

### `from_scratch/dataset/partitioning.py`

Preserve condition-level train/validation/test partitions without resplitting.

Public API: `partition_records(records)`; `verify_partition_integrity(records)`

### `from_scratch/dataset/sampling.py`

Dataset filtering, feature arrays and explicit probability-based sampling.

Public API: `normalized_sample_probabilities(weights)`; `sample_indices(weights, num_samples, rng, replacement)`; `class PolicyDataset` (methods: `from_records`)

### `from_scratch/dataset/schema.py`

Strict validation and canonical feature extraction for schema 1.0.0 records.

Public API: `class DatasetValidationError`; `class DatasetContainer`; `validate_record(record, index)`; `validate_dataset(data, source_path)`; `record_to_arrays(record)`

### `from_scratch/demo.py`

Standalone from-scratch quantum/noise/BB84 demonstration.

Public API: `main()`

### `from_scratch/demo_phase4.py`

Synthetic end-to-end statistical/data example: python -m from_scratch.demo_phase4.

Public API: `main()`

### `from_scratch/demo_phase5.py`

Dynamically demonstrate NumPy linear, activation, normalization, and cGAN forwards.

Public API: `main()`

### `from_scratch/demo_phase6.py`

Framework-independent QGAN demonstration using fixed synthetic inputs.

Public API: `main()`

### `from_scratch/math/__init__.py`

Small explicit numerical routines used by the NumPy quantum engine.

Public API: No public top-level class or function.

### `from_scratch/math/linear_algebra.py`

Basic matrix operations used by the explicit quantum implementation.

Public API: `matrix_trace(matrix)`; `is_hermitian(matrix, atol)`; `is_positive_semidefinite_2x2(matrix, atol)`; `is_positive_semidefinite(matrix, atol)`

### `from_scratch/math/probability.py`

Probability utilities implemented from their defining equations.

Public API: `normalize_weights(weights)`; `validate_distribution(probabilities, atol)`; `sample_categorical(weights, rng)`; `binary_entropy(probability, tolerance)`; `softmax(logits, axis)`

### `from_scratch/models/__init__.py`

NumPy forward models for the original BB84 conditional GAN architecture.

Public API: No public top-level class or function.

### `from_scratch/models/activations.py`

Elementwise and categorical activations implemented with NumPy.

Public API: `relu(x)`; `leaky_relu(x, negative_slope)`; `sigmoid(x)`; `tanh(x)`; `softmax(logits, axis)`

### `from_scratch/models/classical_conditional_generator.py`

Original BB84 conditional generator, expressed as NumPy forward equations.

Public API: `canonical_mask_policy(family_weights, alpha, beta, theta_norm)`; `class ConditionalGenerator` (methods: `train`, `eval`, `forward`)

### `from_scratch/models/conditional_discriminator.py`

Original conditional spectral-normalized discriminator with logit output.

Public API: `class ConditionalDiscriminator` (methods: `train`, `eval`, `forward`)

### `from_scratch/models/gumbel.py`

Gumbel-Softmax forward sampling; no straight-through gradient is provided.

Public API: `gumbel_softmax(logits, temperature)`

### `from_scratch/models/layers.py`

Explicit NumPy linear, layer-normalization, dropout, and spectral layers.

Public API: `class Linear`; `class LayerNorm`; `class Dropout`; `class SpectralNormLinear` (methods: `effective_weight`)

### `from_scratch/models/normalization.py`

Manual learned feature-axis layer normalization.

Public API: No public top-level class or function.

### `from_scratch/models/parameters.py`

Named, shape-checked NumPy model parameters.

Public API: `as_float_array(value)`; `class ParameterCollection` (methods: `items`, `state_dict`, `load_state_dict`, `count`); `linear_parameters(in_features, out_features, rng)`

### `from_scratch/models/hybrid_quantum_generator.py`

Checkpoint-compatible NumPy forward model for the hybrid QGAN V4/V5 generator.

Public API: `class ConditionalQuantumGenerator` (methods: `train`, `eval`, `quantum_features`, `forward`)

### `from_scratch/models/parameterized_quantum_circuit.py`

Two-qubit analytic circuits using the verified Phase 1 statevector engine.

Public API: `class V4ParameterizedCircuit` (methods: `run`, `run_batch`)

### `from_scratch/models/quantum_input_encoder.py`

Manual classical encoders for the checkpoint-matched QGAN V4 model.

Public API: `class V4QuantumEncoder` (methods: `forward`)

### `from_scratch/models/quantum_probability_readout.py`

Classical readout and canonical policy mapping for the V4 quantum generator.

Public API: `class V4QuantumReadout` (methods: `forward`)

### `from_scratch/synthetic_demo_pipeline.py`

Integrated, synthetic-only NumPy demonstration across Phases 1-7.

Public API: `run_demo(config)`; `summarize_demo(result)`; `verify_reproducibility_and_checkpoint(config)`

### `from_scratch/quantum/__init__.py`

Explicit NumPy gates, statevectors, and density-matrix operations.

Public API: No public top-level class or function.

### `from_scratch/quantum/channels.py`

Manual Kraus-channel evolution and explicit channel composition.

Public API: `identity_kraus(dimension)`; `kraus_completeness_matrix(kraus_ops)`; `verify_kraus_completeness(kraus_ops, atol)`; `apply_kraus_channel(rho, kraus_ops, wires, atol)`; `compose_kraus_channels(channels)`; `apply_channel_sequence(rho, channels, wires, atol)`; `channel_trace_preserving(kraus_ops, atol)`; `validate_channel_output(rho, atol)`

### `from_scratch/quantum/density.py`

Explicit density-matrix construction, evolution, validation, and reduction.

Public API: `pure_state_density(state)`; `mixed_state_density(states, weights)`; `evolve_density(rho, unitary)`; `validate_density(rho, n_qubits, atol, check_positivity)`; `partial_trace(rho, n_qubits, trace_out)`; `measurement_probabilities(rho)`

### `from_scratch/quantum/gates.py`

Complex matrix definitions for the single- and two-qubit gates in the project.

Public API: `RX(theta)`; `RY(theta)`; `RZ(theta)`

### `from_scratch/quantum/noise_models.py`

NumPy-only Kraus operators and BB84 QBER formulas matching the reference model.

Public API: `class ManualNoiseProfile`; `get_identity_kraus()`; `get_depolarizing_kraus(p)`; `get_amplitude_damping_kraus(gamma)`; `get_phase_damping_kraus(lam)`; `validate_thermal_parameters(t1, t2, time, p_excited)`; `get_thermal_relaxation_kraus(t1, t2, time, p_excited)`; `apply_kraus_channel(rho, kraus_ops, wires)`; `apply_kraus_channel_impl(rho, kraus_ops, wires)`; `predict_depolarizing_qber(p)`; `predict_amplitude_damping_qber(gamma, f1)`; `predict_phase_damping_qber(lam)`; `predict_thermal_relaxation_qber(t1, t2, time)`; `compute_basis_qber_from_density_matrices(kraus_ops, f1)`; `build_depolarizing_noise_model(p)`; `build_amplitude_damping_noise_model(gamma)`; `build_phase_damping_noise_model(lam)`; `build_thermal_relaxation_noise_model(t1, t2, time, p_excited)`; `build_combined_noise_model(depol_p, amp_gamma, phase_lam)`

### `from_scratch/quantum/statevector.py`

Small-system statevector evolution with qubit 0 as the least-significant bit.

Public API: `validate_statevector(state, n_qubits, atol)`; `zero_state(n_qubits)`; `computational_basis_state(index, n_qubits)`; `tensor_product(states)`; `apply_single_qubit_gate(state, gate, wire)`; `apply_two_qubit_gate(state, gate, wires)`; `probabilities(state)`; `measure(state, rng, collapse)`

### `from_scratch/reproducibility.py`

Named NumPy random streams and execution provenance metadata.

Public API: `create_rng_streams(seed, names)`; `read_git_commit(root)`; `execution_metadata()`

### `from_scratch/statistics/__init__.py`

NumPy/standard-library statistics for the BB84 project.

Public API: No public top-level class or function.

### `from_scratch/statistics/confidence_intervals.py`

Wilson score bounds and original BB84 feasibility classifications.

Public API: `class WilsonInterval`; `class EmpiricalOutcomeStats`; `standard_normal_critical(confidence)`; `wilson_interval(k, n, confidence)`; `classify_feasibility(q_lcb, q_ucb, q_budget)`; `protocol_aborted(qber_test, q_budget)`; `evaluate_binomial_qber(k, n, q_budget, confidence)`; `empirical_outcome_stats(abort_outcomes, confidence)`

### `from_scratch/statistics/normal_distribution.py`

Standard normal CDF and inverse quantile using project-owned approximations.

Public API: `normal_cdf(x)`; `normal_quantile(p)`

### `from_scratch/statistics/hypothesis_tests.py`

Project benchmark paired tests using explicit scalar probability routines.

Public API: `regularized_incomplete_beta(x, a, b)`; `student_t_cdf(t, df)`; `student_t_two_sided_pvalue(t, df)`; `student_t_quantile(p, df, atol, max_iter)`; `wilcoxon_signed_rank(differences)`; `paired_statistical_comparison(cgan_episodes, baseline_episodes, alpha)`

### `from_scratch/statistics/special_functions.py`

Project-owned scalar special functions used by statistical routines.  The implementations use Lanczos log-gamma and the series/continued-fraction forms of the regularized incomplete gamma. Only elementary ``math`` functions are used; no SciPy, libc erfc/lgamma, or framework implementation is called.

Public API: `log_gamma_positive(z)`; `regularized_gamma_q(a, x)`; `complementary_error_function(x)`

### `from_scratch/training/__init__.py`

Explicit NumPy losses, backward equations, quantum gradients, and optimizers.

Public API: No public top-level class or function.

### `from_scratch/training/manual_backpropagation.py`

Explicit backward pass for Phase 5 conditional generator and discriminator.

Public API: `conditional_generator_backward(model, z, c, output_cotangents)`; `conditional_quantum_generator_backward(model, z, c, output_cotangents)`; `conditional_discriminator_backward(model, policy, condition, logit_cotangent)`

### `from_scratch/training/manual_training_demo.py`

Guarded, small synthetic example of the manual Phase 7 training math.  Run from repository root with: python -m from_scratch.training.manual_training_demo No project datasets, checkpoints, or experiment scripts are read.

Public API: `main()`

### `from_scratch/training/gradient_utilities.py`

Small explicit vector-Jacobian products and norm clipping.

Public API: `linear_backward(x, weight, upstream)`; `layer_norm_backward(x, weight, upstream, eps)`; `softmax_backward(probabilities, upstream, axis)`; `spectral_norm_backward(weight, u, v, sigma, effective_weight_gradient)`; `clip_grad_norm(gradients, max_norm)`

### `from_scratch/training/losses.py`

Stable NumPy loss functions and the original V3/V5 physical objectives.

Public API: `binary_cross_entropy_with_logits(logits, targets, reduction)`; `mean_squared_error(prediction, target, reduction)`; `physical_objective_v5(output, condition, qber_target)`; `feasibility_loss_v3(output, conditions)`; `compose_v5_generator_loss(adversarial, matching, physical)`

### `from_scratch/training/adam_optimizer.py`

Named-parameter Adam optimizer implemented directly with NumPy.

Public API: `class AdamOptimizer` (methods: `step`, `state_dict`, `load_state_dict`)

### `from_scratch/training/parameter_shift_gradients.py`

Parameter-shift VJPs for the V4 two-qubit rotation circuit.

Public API: `parameter_shift_vjp(circuit, z_angles, condition_angles, weights, probability_upstream)`

### `from_scratch/training/synthetic_training_step.py`

Controlled synthetic V5 GAN update; never opens research data/checkpoints.

Public API: `direct_parameters(model, role)`; `controlled_v5_step(generator, discriminator, optimizer_g, optimizer_d, real, condition, latent)`


## NumPy checkpoint format (version 1)

A checkpoint is a new directory containing `metadata.json` and `arrays.npz`. It is intended for disposable NumPy mathematical models and is distinct from the existing research `.pt` files.

The JSON descriptor records the format identifier/version, architecture, validated model configuration, source provenance, creation time, array-file SHA-256, and a manifest of each logical array's role, key, shape, and dtype. Trainable values and persistent model buffers are stored as numeric arrays. Optional Adam state stores first/second moments and per-parameter/group settings. Checkpoints reject object arrays and non-finite values.

Loading verifies the file hash and manifest, then opens NPZ with `allow_pickle=False`. Saving stages both files in a sibling temporary directory and atomically renames it; an existing target is never overwritten. A hash provides accidental-corruption detection, not authenticity or protection against an attacker able to replace both files.

Legacy Torch state dictionaries require architecture-specific tensor mapping and optimizer semantic review. Phase 8 does not convert or mutate them. Available original checkpoints contain Torch optimizer state dictionaries; Phase 7 did not map those states into NumPy Adam or establish trajectory equivalence. The absent QGAN V4 warm-start checkpoint and unresolved checkpoint-selection metadata remain lineage limitations.


## Existing architecture assessment

### Source-verified model structure

| Component | Source implementation | Trainable parameters and evidence |
|---|---|---|
| Classical generator | Concatenate latent width 16 and condition width 2. Two blocks of Linear, LayerNorm, LeakyReLU(0.2), and Dropout(0.1), each width 128. Heads emit two family logits, two parameters for the existing policy, and one probe scalar; a mask creates a five-value policy. | 20,101 generator parameters in the stored CPU benchmark |
| Hybrid quantum generator | Separate 16→2 latent and 2→2 condition encoders; centered/scaled conditions; two-qubit statevector circuit; two variational layers with four trainable rotations each and one directed CNOT per layer; four analytic probabilities plus two scaled conditions; 6→32 tanh→5 readout. | 437 generator parameters: 8 quantum and 429 classical. Four data rotations + eight trainable rotations + two CNOTs = 14 logical operations/sample. |
| Discriminator | Concatenate five policy values and two condition values; spectral-normalized Linear 7→128→64→1 with LeakyReLU and Dropout after the hidden layers; return raw logit. | Its affine layers have 9,345 trainable parameters under the documented default. |
| Simulator | Source QGAN uses PennyLane default.qubit with analytic probabilities. Phase 9 implements its supported circuit with a four-amplitude NumPy statevector. | Exact classical simulation for two qubits; no physical quantum processor or shot-noise experiment was used. |

The architecture details agree with src/cgan/models.py, src/qgan/quantum_generator_v4.py, the training/evaluation scripts, and the Phase 9 mathematical documentation.

### Efficiency and expressiveness

The QGAN has about 46 times fewer trainable generator parameters than the cGAN. That is a parameter-count comparison only. The hybrid model still has 429 classical trainable parameters, and its two-qubit circuit represents a four-amplitude state. The full statevector method requires storage proportional to 2^n amplitudes and gate work proportional to gate count times 2^n; the current n=2 case is very small and does not establish scalable quantum expressiveness.

The stored CPU benchmark reports that the QGAN path is slower than the cGAN path at every tested batch size. Raw QGAN/cGAN latency ratios range from about 35.9 at batch 1 to 448.7 at batch 32; with the Wilson decoder the recorded ratios range from about 5.1 to 237.3. These are historical simulator measurements on the environment in that JSON, not a current device benchmark. They demonstrate that fewer parameters did not mean lower inference latency in this implementation.

The classical and quantum models are not capacity-matched. A useful future study would also compare against simple, transparent models that directly fit the defensive task, with equal data access, tuning budget, validation protocol, and compute accounting.

### Ablation evidence

The stored five-model ablation covers four conditions and ten trials per condition. It compares the QGAN V5 E8 with E10 ablation checkpoints; the no-entanglement model is reported as having an entangled V4 warm start. The no-entanglement result is numerically close to the full QGAN in that exploratory set. This cannot isolate entanglement's causal effect because the trained ablation checkpoint and training histories do not provide a clean matched initialization/training comparison.

### Better comparison candidates for a defensive task

Use the following order before proposing a quantum learner:

1. Predeclared threshold rules using calibration limits and a binomial confidence bound.
2. Logistic regression or a generalized linear model for interpretable channel classification.
3. A calibrated tree ensemble or random forest for nonlinear classical performance.
4. A temporal detector such as a simple change-point or EWMA/CUSUM rule if the task is a stream.
5. An optional hybrid circuit only if a precise task-specific question survives the statistical and classical baselines.

Score detection sensitivity at a fixed false-alarm rate, calibration, Brier score, precision/recall under declared prevalence, false-alarm burden, detection delay for streams, and abstention coverage. Report wall-clock and compute budgets, not only parameter counts. Do not use QBER-only classification as a security proof.

### Phase 10 decision

Preserve both research generators unchanged and keep them outside the defensive decision path. The architecture proposal in PROPOSED_SYSTEM_ARCHITECTURE.md separates the original research models from the future monitor and key-security analysis.
