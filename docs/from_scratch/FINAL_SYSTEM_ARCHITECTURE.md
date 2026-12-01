# Final system architecture

This is an implementation diagram and dimension summary derived from the final source tree. It describes the supported model configuration, not every optional hidden width accepted by the lower-level classes. The configurable modules retain their original checkpoint-compatible defaults.

## End-to-end software/data flow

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

## Classical generator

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

## Quantum generator

The source V4/V5 hybrid QGAN accepts `z (B,16)` and `c (B,2)`. Fixed normalization buffers are center `[0.08,0.02]`, scale `[0.03,0.02]`, then clip to `[-4,4]`. Separate encoders are Linear `16→2` and Linear `2→2`; tanh outputs are multiplied by pi to form two latent and two condition angles.

### Exact gate sequence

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

## Discriminator

Concatenated width is `policy 5 + condition 2 = 7`. The layers are spectral-normalized Linear `7→128`, `128→64`, and `64→1`. LeakyReLU(0.2) and dropout(0.1) follow only the first two layers. Output is a raw scalar logit; sigmoid is part of the BCE formula when interpreted as a probability, not appended to the discriminator output. The trainable affine parameter count is 9,345. Spectral-normalization `u,v` vectors are model state buffers (392 scalar buffer values across three layers), not trainable parameters.

## Training and gradient flow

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

## Dependency architecture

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

There is no edge from production `from_scratch` to original `src/` or framework code. The reference implementation remains intact. The exact production module inventory is in [PRODUCTION_API_INVENTORY.md](PRODUCTION_API_INVENTORY.md).
