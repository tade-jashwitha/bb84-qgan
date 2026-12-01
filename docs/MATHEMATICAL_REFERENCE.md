# Mathematical Reference

This consolidated reference replaces multiple development-era documents. Original local copies are preserved in the organization worktree but are not included as separate public files.


## Complete project mathematical guide

This undergraduate guide summarizes the supported equations and points to the exact source maps. Each formula below is limited to the project's implemented model; it should not be read as a general-purpose quantum or QKD theorem.

### Quantum mechanics and BB84

For a normalized state vector \(|\psi\rangle\in\mathbb C^d\), a unitary gate \(U\in\mathbb C^{d\times d}\) evolves the state as \(|\psi'\rangle=U|\psi\rangle\). A computational-basis measurement gives \(p_j=|\langle j|\psi'\rangle|^2\), with \(\sum_jp_j=1\). A mixed state is a positive semidefinite, unit-trace matrix \(\rho\); a channel with Kraus operators \(K_i\) maps \(\rho' =\sum_i K_i\rho K_i^\dagger\), where trace preservation requires \(\sum_iK_i^\dagger K_i=I\). Sources: `quantum/gates.py`, `statevector.py`, `density.py`, `channels.py`.

BB84's four ideal states are \(|0\rangle,|1\rangle,|+\rangle=(|0\rangle+|1\rangle)/\sqrt2,| -\rangle=(|0\rangle-|1\rangle)/\sqrt2\). The simulator samples Alice bit/basis and Bob basis/outcome with supplied random streams. Sifting keeps matched bases. For \(e\) errors among \(n\) compared sifted bits, observed QBER is \(\hat q=e/n\) when \(n>0\). It is a sample statistic, not a composable finite-key bound. Sources: `bb84/protocol_simulator.py`, `statistics/confidence_intervals.py`.

For independent fair bases the expected sifting fraction is \(1/2\); empirical sifting is matched-basis detections divided by transmitted signals. This expectation assumes ideal independent fair basis choices and is not a guarantee on a finite run.

### Confidence intervals and information

For a binomial proportion \(\hat p=x/n\) and normal quantile \(z\), Wilson's interval center and half-width are
\[
 c=\frac{\hat p+z^2/(2n)}{1+z^2/n},\qquad
 h=\frac{z}{1+z^2/n}\sqrt{\frac{\hat p(1-\hat p)}n+\frac{z^2}{4n^2}}.
\]
The interval is \([c-h,c+h]\), for integers \(0\le x\le n, n>0\), and a selected nominal confidence level. Its binomial sampling interpretation does not cover Eve's quantum side information and does not substitute for theorem-specific sampling. Code: `statistics/confidence_intervals.py`.

Binary entropy is \(h_2(p)=-p\log_2p-(1-p)\log_2(1-p)\), continuously defined as zero at endpoints, for \(p\in[0,1]\). Empirical mutual information for a finite joint table is \(I(X;Y)=\sum_{x,y}p(x,y)\log_2[p(x,y)/(p(x)p(y))]\), omitting zero terms. The project's conditional information is a plug-in statistic on recorded labels; it is not Eve's quantum Holevo information. Code: `statistics/information.py` and Phase 1 mappings.

### Classical and hybrid networks

An affine layer computes \(Y=XW^T+b\); activation and normalization functions are applied in source-defined order. Layer normalization standardizes each row using its feature mean and variance plus epsilon, then learned scale/shift. Spectral normalization scales a matrix by an estimated leading singular value. The cGAN conditions on two values and combines a 16-dimensional latent vector with condition features; the discriminator returns a logit. Exact tensor widths and parameter counts are given by instantiated models in the Phase 15 page and source: `models/classical_conditional_generator.py`, `models/conditional_discriminator.py`, `models/layers.py`.

The hybrid model has classical encoders, a two-qubit statevector circuit, rotation gates and (in its entangled variant) CNOT operations, then four computational-basis probabilities and a classical readout. The circuit's probabilities come from Born's rule. Circuit order must be read from `models/quantum_input_encoder.py` and `parameterized_quantum_circuit.py`; the architecture is not an unspecified generic PQC. It is evaluated on a classical simulator.

Binary cross entropy with logits has per-example form \(-[y\log\sigma(a)+(1-y)\log(1-\sigma(a))]\); the logit derivative is \(\sigma(a)-y\). Mean squared error is \(m^{-1}\sum_i(\hat y_i-y_i)^2\), with source-specific reduction and scaling. The manual implementations are in `training/losses.py`.

For a supported Pauli rotation gate with one occurrence, \(\partial_\theta f(\theta)=\tfrac12[f(\theta+\pi/2)-f(\theta-\pi/2)]\). The project uses this for supported circuit expectation/probability derivatives and chains it through the hybrid classical readout. It is not a derivative rule for every arbitrary nonlinear loss or for arbitrary repeated gate parameters. Code: `training/parameter_shift_gradients.py`, `manual_backpropagation.py`.

Global norm clipping uses \(g'=g\min(1,c/\|g\|_2)\) for threshold \(c>0\). Adam maintains first/second moments \(m_t=\beta_1m_{t-1}+(1-\beta_1)g_t\), \(v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2\), bias-corrects them, and applies the configured epsilon/weight-decay convention. Sources: `training/gradient_utilities.py`, `adam_optimizer.py`. Exact parity evidence applies to the tested convention and fixtures, not every optimizer variant.

### Defensive estimator and finite-key theorem

Phase 11 target is the simulator's expected mean benign-channel QBER; direct observed estimator is \(\hat q=e/n\), compared with training-mean constant, ridge, and a small NumPy MLP. It uses grouped scenario partitions; no class is an attack label. The Phase 11 report and data card give the full feature/target definitions.

The conditional TLGR expression is reproduced only in [the theorem guide](FINITE_KEY_EDUCATION.md): its phase-error sampling margin, smooth-min-entropy term, bounded reconciliation leakage, verification cost, and privacy-amplification budget have meanings only under that paper's specified asymmetric protocol and assumptions. The actual mathematical expression, symbol domains, theorem/equation references, and abort conditions are documented in [theorem review](FINITE_KEY_EDUCATION.md) and [mapping](FINITE_KEY_EDUCATION.md). It is not evaluated on Phase 11 records and does not certify current simulator output.

### Formula-to-code index and limitations

| Topic | Source map |
|---|---|
| Gate, state, density, Kraus | `docs/MATHEMATICAL_REFERENCE.md`; `from_scratch/quantum/` |
| BB84, QBER, sifting, Wilson, information | `docs/MATHEMATICAL_REFERENCE.md`; `STATISTICS_AND_DATASET_MATHEMATICS.md` |
| Linear/layer norm/spectral norm, cGAN/QGAN | `docs/MATHEMATICAL_REFERENCE.md`; `QUANTUM_GENERATOR_MATHEMATICS.md` |
| BCE/MSE, manual derivatives, parameter shift, clipping, Adam | `docs/MATHEMATICAL_REFERENCE.md`; `from_scratch/training/` |
| Defensive benchmark | `docs/DEFENSIVE_ASSESSMENT.md`; `from_scratch/defensive/` |
| TLGR equations | `docs/FINITE_KEY_EDUCATION.md`; `docs/FINITE_KEY_EDUCATION.md` |

The supported implementation is source-specific. Positivity checking is bounded to dimension 4; the simulator is not a scalable hardware simulator. Statistical confidence and empirical information are not security proofs. See [claims and limitations](RESEARCH_AND_REPRODUCIBILITY.md).


## Complete mathematical reference and component status

This describes the implementation that is in the repository. “Verified” means the named mathematical path has unit/reference tests; it does not mean the entire physical experiment was rerun. Function names link through the source and [formula map](MATHEMATICAL_REFERENCE.md). The exhaustive module/class/function inventory is [PRODUCTION_API_INVENTORY.md](PROJECT_ARCHITECTURE.md).

### Quantum mathematics

| Required item | Status and evidence |
|---|---|
| I, X, Y, Z, H, RX, RY, RZ and CNOT matrices | **Implemented and verified.** Constructors/constants are in `quantum/gates.py`; unitary action, randomized sequences and reference comparisons are tested in `test_gates.py`, `test_statevector.py`, `test_reference_parity.py`. |
| State initialization and evolution | **Implemented and verified.** Little-endian wire indices, paired amplitude update, one-/two-qubit gates, and normalized states; tests include basis, Bell, gate sequences and Qiskit parity. |
| Born probabilities and measurement/collapse | **Implemented and verified.** Probability normalization and injected-RNG categorical measurement are tested, including empirical distribution checks. RNG strings are not expected to match Qiskit. |
| Pure/mixed density construction and unitary evolution | **Implemented and verified.** Direct outer products and `U rho U†`; density tests cover trace, Hermiticity, positivity, probabilities and Bell states. |
| Partial trace | **Implemented and verified** for tested supported systems, including product/Bell states and Qiskit reduced-state parity. |
| Hermiticity and trace | **Implemented and verified** by elementwise matrix checks and trace sums. |
| Positivity | **Implemented with a dimension limit.** Closed-form 2×2 principal-minor checks and permutation-determinant principal-minor checks are available through dimension 4. Dimension above 4 is explicitly rejected; no eigensolver fallback exists. |

### Quantum noise

| Required item | Status and evidence |
|---|---|
| Identity, depolarizing, amplitude-damping, phase-damping maps | **Implemented and verified** at boundaries and against Qiskit/Aer density maps. |
| Thermal relaxation and generalized amplitude damping | **Implemented and verified with stated model assumptions.** Kraus construction separates energy relaxation from residual phase decay; tests cover T2/T1 regimes, equilibrium populations, zero-time and Aer SuperOp parity. |
| Kraus completeness and channel application | **Implemented and verified.** Checks `sum K†K=I`; applies `sum K rho K†` including local wires and composed/sequential channels. |
| Combined channel evolution | **Implemented and verified.** Original order is depolarizing, then amplitude damping, then phase damping. The original approximate compound QBER field formulas are preserved rather than replaced by a new physical model. |

### BB84 protocol

| Required item | Status and evidence |
|---|---|
| Alice preparation and Bob basis measurement | **Implemented and verified.** Z states and H-rotated X states, Born sampling and supplied-RNG paths are exercised against Qiskit fixtures. |
| Existing Eve models | **Implemented and verified for the source models:** probabilistic intercept/resend, Fuchs–Peres–Brandt probe/joint-density model, and controlled rotation. This is not a claim about arbitrary attack strategies. |
| Noise placement | **Implemented and verified** for transit, before Eve, and after-Eve placement supported by the source engine; deterministic and sampled placement checks exist. |
| Reconciliation, sifting, QBER, information | **Implemented and verified.** Fixed-input cases match exactly; conditional mutual information uses the source's empirical definition. |
| Abort behavior | **Implemented and verified** at empty-key and budget boundaries with the source's test-QBER/threshold convention. |

### Statistics and dataset processing

| Required item | Status and evidence |
|---|---|
| Normal CDF/quantile; Student-t CDF/quantile; incomplete beta | **Implemented and verified** against SciPy fixtures at documented float64 errors. The quantile routines use source-specific bounded iterative methods, not a general statistical package. |
| Wilson interval and feasibility/abort definitions | **Implemented and verified.** Center, endpoints and margins reproduce every frozen record; feasibility labels agree exactly on both available datasets. |
| Paired t/CI/effect summary and Wilcoxon signed-rank | **Implemented and verified for the current scalar paired benchmark contract.** Tie/zero and exact/asymptotic rules match source behavior. Not a replacement for all of SciPy. |
| Dataset schema/features/normalization | **Implemented and verified.** Schema 1.0.0 only; canonical condition `(budget, estimated noise)` and five-element policy mapping; fixed normalization and training-only fitting are tested. |
| Partitions/weighted sampling/batches | **Implemented and verified.** Existing partition labels are preserved; tests cover leakage, sampling weights, fixed batch parity and 100,000-draw frequency criteria. |

### Neural networks and training mathematics

| Required item | Status and evidence |
|---|---|
| Linear/activations/LayerNorm/dropout/softmax | **Implemented and verified** in NumPy layers and activation functions; intermediate checkpoint-forward parity and fixed-mask tests are present. |
| Spectral normalization and backward | **Implemented and verified** with power iteration state and explicit VJP against Torch parametrization, including `u,v` update behavior. |
| Classical conditional generator, policy masks, discriminator | **Implemented and verified** for the source architecture and available checkpoint forward paths; output is a masked policy and a raw discriminator logit. |
| Gumbel-Softmax and straight-through | **Implemented and verified** with fixed uniform samples; hard argmax forward is exact and the soft surrogate VJP matches Torch autograd. This discontinuous surrogate is not finite-difference differentiated through argmax. |
| Two-qubit conditional QGAN and CNOT-free variant | **Implemented and verified** at forward level against PennyLane/Torch, including available trained physical E8 checkpoint. CNOT-free forward parity is architecture-level; its trained checkpoint is unavailable. |
| BCE-with-logits, MSE, V3 and V5 objectives | **Implemented and verified** for source reduction, hard-selected V5 family forward, straight-through family derivative, entropy clamp and source coefficients. |
| Classical backpropagation, LayerNorm and spectral VJPs | **Implemented and verified** against Torch gradients and finite differences on differentiable smooth paths. Dropout masks are fixed/injected for parity. |
| Quantum parameter shift and hybrid chain rule | **Implemented and verified** for supported V4 circuit rotations and input/readout/encoder chain rule. Each gate parameter occurs once in this circuit; this formula is not asserted for arbitrary reused-gate circuits. |
| Gradient clipping and Adam | **Implemented and verified** against Torch non-AMSGrad Adam across six updates; source epsilon/bias-correction/weight-decay conventions are retained. |
| Controlled V5 synthetic update | **Implemented and verified.** D step then G step, D parameters frozen for G gradient while input gradient remains active, fixed masks/noise, and synthetic data only. |

### Software integration

| Required item | Status and evidence |
|---|---|
| Configuration and named random streams | **Implemented and verified** with strict dataclasses, JSON round-trip tests and separate `SeedSequence` child streams. Calls that omit RNG/seed use NumPy's nondeterministic default and must not be treated as reproducible runs. |
| JSON+NPZ checkpoint integrity and model state | **Implemented and verified** for the new NumPy format: hash/manifest/dtype/shape checks, numeric arrays only, `allow_pickle=False`, model/buffer/Adam round-trip, no-overwrite, tamper rejection. It does not deserialize Torch files. |
| CLI, reproducible examples, NumPy-only execution | **Implemented and verified** for the documented demo/verify commands in an isolated Python+NumPy environment. Framework validation runs separately in tests. |

### Overall boundary

The source-specific mathematical path is complete for the stated project. Positivity above dimension 4, arbitrary high-qubit simulation, arbitrary statistical APIs, arbitrary attack optimization, historical full-run reconstruction, and independent reproduction of research performance are outside this implementation. A pass here establishes tested mathematical/forward/update equivalence under each documented fixture, not new research findings.


## From-Scratch BB84 Protocol Mathematics

This module adds the protocol layer over the Phase 1 state engine and Phase 2 Kraus channels. Production imports use Python and NumPy only; framework comparisons remain under `tests/from_scratch/`.

### Conventions and equations

For bit (b\in\{0,1\}), Alice's states are

\[
|\psi_{b,Z}\rangle=|b\rangle,\qquad
|\psi_{b,X}\rangle=H|b\rangle,\qquad H=\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}.
\]

Pure states are represented by vectors and their density matrices by \(\rho=|\psi\rangle\langle\psi|\). A measurement in basis (B\) first applies (H) for (B=X), then samples (k\) with Born probability (p_k=\langle k|\rho|k\rangle). For a statevector, this is (p_k=|\psi_k|^2). Sampling is from an injected NumPy generator.

Channel noise uses Phase 2's explicit map \(\mathcal E(\rho)=\sum_jK_j\rho K_j^\dagger\), preserving its channel parameters and composition. Local probe noise targets carrier wire 0, with wire 0 least significant.

Basis reconciliation keeps (S=\{i:x_{A,i}=x_{B,i}\}\), in transmission order. The sifted length is \(|S|\), efficiency is \(|S|/N\) (zero when (N=0\)), error count is \(\sum_{i\in S}\mathbf1[b_{A,i}\ne b_{B,i}]\), and QBER is that count divided by \(|S|\) (zero for an empty sifted set). Per-basis counts and QBERs use the same convention.

The empirical Eve statistic preserves the reference plug-in estimator

\[
I(A;E\mid B)=\sum_b\widehat P(b)\sum_{a,e}\widehat P(a,e\mid b)\log_2\frac{\widehat P(a,e\mid b)}{\widehat P(a\mid b)\widehat P(e\mid b)},
\]

with observed categories, no finite-sample bias correction, and zero for empty data. Intercept-resend also retains the historical empirical proxy (1-h_2(p_e)), where each un-intercepted sifted pulse contributes expected error (1/2). The analytical PIR formula and FPB / controlled-rotation formulas remain separate metadata fields.

### Existing Eve models

* **Probabilistic intercept-resend:** intercept probability \(\alpha\); Eve selects Z with probability \(\beta\), otherwise X; performs Born sampling; resends the corresponding BB84 state. Existing channel placement is retained: for `before_eve`, the channel acts on Alice's state before Eve's measurement; otherwise it follows Eve's resend (or direct transmission).
* **FPB probe:** uses the source 4x4 unitary matrix, attaches ancilla \(|0\rangle\), and evolves the joint state. Bob measures the carrier; channel noise acts on carrier wire 0 after the interaction. The existing result reports its analytical information proxy; it does not simulate a separate FPB ancilla outcome.
* **Controlled-rotation probe:** uses its existing distinct unitary, derives the Z-state Helstrom basis (analytically equal to Z for this unitary), samples Bob and Eve jointly, and computes the same empirical conditional mutual information on sifted records.

### Execution sequence

1. Alice generates bits then bases from her seeded stream and prepares each state.
2. Bob independently generates bases.
3. Direct-transmission, intercept-resend, or the existing two-qubit probe path is applied; the original placement/order is kept.
4. The manual channel map is composed at the source-defined point.
5. Bob receives a Born-rule measurement in his selected basis. For controlled rotation, the retained ancilla is measured in the source's delayed Helstrom basis.
6. Public bases are reconciled, keys are sifted, and total and basis-resolved QBER and attack metrics are calculated.

The original engine contains no abort decision or confidence interval in its end-to-end result; this module does not add one. It preserves its empty-key values and result field meanings.

### Limitations

Inputs use the new lightweight manual attack classes and Phase 2 `ManualNoiseProfile`, not original Qiskit attack/profile instances. Existing checkpoints, QGAN policy decoding, Wilson intervals, and trained-model integration are outside this phase. Framework reference tests are optional dependencies. Statistical comparisons use independent RNG streams and pooled binomial tolerances; identical random strings are neither expected nor required.


## Classical conditional GAN: NumPy forward mathematics

This module reproduces the existing PyTorch model's forward equations. It is a forward-only implementation: no automatic differentiation, backward pass, optimizer, or GAN training is provided.

### Generator

For batch row (b), the generator input is the concatenation (x_b=[z_b,c_b]in\mathbb R^{18}), where (z\in\mathbb R^{16}) and the observable condition is (c=[Q_{budget},\gamma_{noise\_hat}]\in\mathbb R^2). The checkpoint-derived hidden widths are 128 and 128. Each trunk block applies, in order,

\[
h^{(j)}=W^{(j)}h^{(j-1)}+b^{(j)},\quad
\operatorname{LN}(h)=\gamma\odot\frac{h-\mu(h)}{\sqrt{\operatorname{var}(h)+10^{-5}}}+\beta,\quad
\operatorname{LReLU}_{0.2}(h),\quad \operatorname{Dropout}_{0.1}(h).
\]

Layer normalization uses the population variance across the last (feature) axis. Dropout is active only in training mode and uses inverted scaling. In evaluation mode it is identity.

The final hidden representation feeds three affine heads: family logits in \(\mathbb R^2\), PIR logits in \(\mathbb R^2\), and probe logits in \(\mathbb R\). Normal evaluation applies softmax to family logits and sigmoid to scalar policy heads. Training applies Gumbel-Softmax only when `use_gumbel=True` and the model is in training mode:

\[
g=-\log(-\log u),\qquad w=\operatorname{softmax}((\ell+g)/\tau).
\]

The `hard` forward option returns the first-maximum one-hot category. This NumPy function does not implement the PyTorch straight-through gradient estimator. The physical output is \([w_{PIR},w_{Probe},w_{PIR}\alpha,w_{PIR}\beta,w_{Probe}\theta_{norm}]\), and \(\theta_E=(\pi/4)\theta_{norm}\).

The default/saved generator parameter count is 20,101. State-dict names retain the original `trunk.{0,1,4,5}` and three head naming convention. PyTorch Linear's default initialization distribution is implemented as independent uniform draws in \([-1/\sqrt{fan\_in},1/\sqrt{fan\_in}]\); matching the random draw stream across frameworks is not promised.

### Discriminator

The discriminator concatenates policy \(a\in\mathbb R^5\) and condition \(c\in\mathbb R^2\), then applies spectral-normalized Linear layers of dimensions 7→128→64→1, LeakyReLU(0.2) and Dropout(0.1) after the first two layers. It returns an unconstrained scalar logit; there is no final sigmoid.

For each linear weight matrix (W), the original PyTorch parametrization stores the unnormalized matrix and unit vectors (u,v). Each training forward performs one power iteration in source order: (u\leftarrow Wv/\|Wv\|_2), then (v\leftarrow W^Tu/\|W^Tu\|_2). It estimates \(\sigma=u^TWv\), and uses \(W/\sigma\). In evaluation mode it uses stored vectors without updating them. The implementation follows `dim=0`, one iteration, and epsilon \(10^{-12}\). The saved discriminator has 9,345 trainable values; its state also includes 392 normalization-vector values (9,737 total state array elements).

### Numeric and compatibility scope

The checkpoint's floating tensors are float32. The NumPy models default to float32 but accept supplied parameters and an explicit dtype. Inputs are represented as one- or two-dimensional batches. Checkpoint keys and shapes are loaded externally in the reference test, never embedded in production code. Reference tests compare saved-state PyTorch output at each trunk/network module as well as heads and final outputs. Gumbel randomness uses explicit open-interval uniforms or an injected NumPy Generator; equivalent seeds do not imply identical PyTorch and NumPy random sequences.


## Formula-to-code mapping

Notation: `B` is batch size, `d` feature width, `n` signal/sample count, `rho` a density matrix, `psi` a statevector, and `G` an upstream derivative/cotangent. All paths are local project functions; NumPy supplies arrays and elementary numerical kernels. Test names are relative to `tests/from_scratch/` unless noted.

### Quantum state and channels

| Equation and symbols | Purpose; shapes | Source function | Verification/test | Original operation replaced / numerical result |
|---|---|---|---|---|
| `RX(t)=cos(t/2)I-i sin(t/2)X`; `RY(t)=cos(t/2)I-i sin(t/2)Y`; `RZ(t)=diag(e^-it/2,e^it/2)` | Each rotation is a `(2,2)` unitary. | `quantum/gates.py: RX, RY, RZ` | `test_gates.py`; Qiskit/PennyLane parity | Qiskit/PennyLane gate constructors. State-vector max error `2.80e-17` (individual gates); rotation-sequence state vs PennyLane `0` in Phase 1 fixture. |
| `CNOT |c,t> = |c,t xor c>` | `(4,4)` unitary; explicit local little-endian matrix and wire mapping. | `quantum/gates.py:CNOT`; `statevector.py:apply_two_qubit_gate` | `test_gates.py`, `test_statevector.py`, `test_reference_parity.py` | Qiskit controlled gate; 12 random 10-layer sequences max state error `2.29e-16`, probability error `2.78e-16`. |
| `|0...0>` and `psi' = U_wire psi` | State dimension `2^q`; gate update pairs amplitudes whose selected bit differs. | `statevector.py:zero_state, computational_basis_state, apply_single_qubit_gate, apply_two_qubit_gate` | `test_statevector.py`, `test_parameterized_circuit.py` | Statevector simulator gate path; matrix/state parity tested to `1e-10` target. |
| `p_j=|psi_j|^2`, `sum_j p_j=1` | Pure state computational-basis Born probabilities `(2^q,)`. Measurement samples using supplied NumPy generator; collapse renormalizes the selected branch. | `statevector.py:probabilities, measure, collapse`; `math/probability.py:sample_categorical` | `test_statevector.py`, `test_probability.py` | Qiskit/PennyLane `probs`/sampling; measurement frequencies compared statistically, not same bit strings. |
| `rho_pure=|psi><psi|`; `rho_mix=sum_i w_i |psi_i><psi_i|` | Density `(2^q,2^q)`; mixture weights normalized/validated. | `density.py:pure_state_density,mixed_state_density` | `test_density.py`, `test_reference_parity.py` | DensityMatrix construction; reduced density max error `1.39e-17` in Phase 1 fixture. |
| `rho'=U rho U†` | Density evolution preserving Hermiticity/trace for unitary `U`. | `density.py:evolve_density` | `test_density.py` | Qiskit density evolution. |
| `rho_A=Tr_B(rho_AB)` | Explicit index/reshape summation; outputs subsystem density of selected wires. | `density.py:partial_trace` | `test_density.py`, Qiskit reduced-state parity | Quantum-info partial trace; reduced matrix error `1.39e-17` in Phase 1 fixture. |
| `Tr(rho)=1`; `rho=rho†`; all principal minors nonnegative | Physical-state checks. Determinant for dimensions ≤4 uses the project-owned permutation formula; no eigendecomposition. | `math/linear_algebra.py:matrix_trace,is_hermitian,is_positive_semidefinite`; `density.py:validate_density` | `test_density.py`, `test_channels.py` | Replaces general library matrix checks for supported dimensions. Dimensions >4 intentionally unsupported. |
| `E(rho)=sum_j K_j rho K_j†`; `sum_j K_j†K_j=I` | CPTP channel map and trace-preserving Kraus completeness. | `quantum/channels.py:apply_kraus_channel,verify_kraus_completeness,compose_kraus_channels,apply_channel_sequence` | `test_channels.py`, `test_noise_reference_parity.py` | Qiskit `Kraus`, `SuperOp`, Aer channel; max density errors `8.88e-16`–`2.22e-15` for listed maps. |
| `K_I=[I]`; depolarizing Kraus weights; amplitude damping `K0=[[1,0],[0,sqrt(1-g)]]`, `K1=[[0,sqrt(g)],[0,0]]`; phase damping diagonal Kraus | One-qubit channels; parameters are probability/decay values in `[0,1]`. | `quantum/noise_models.py:get_identity_kraus,get_depolarizing_kraus,get_amplitude_damping_kraus,get_phase_damping_kraus` | `test_noise_models.py`, `test_noise_reference_parity.py` | Qiskit/Aer channel constructors; errors in Phase 2 report, all below `1e-10`. |
| `gamma=1-e^(-t/T1)`; residual phase rate `max(0,1/T2-1/(2T1))`; composition `GAD(gamma,q)` then phase damping | Thermal relaxation under source's T1/T2/population convention. | `noise_models.py:validate_thermal_parameters,get_thermal_relaxation_kraus` | `test_noise_models.py`, Aer SuperOp parity | Thermal relaxation instruction; largest documented SuperOp error `1.33e-15`. Model assumptions are not generalized beyond source convention. |

### BB84 and statistics

| Equation and symbols | Purpose; shapes | Source function | Verification/test | Original operation replaced / numerical result |
|---|---|---|---|---|
| `psi_(b,Z)=|b>`; `psi_(b,X)=H|b>` | Encode Alice's bit in one of two bases. | `bb84/state_preparation.py:prepare_bb84_state` | `test_bb84_protocol.py`, Qiskit parity | Circuit preparation; deterministic four-state comparison max error `0`. |
| `P(k|rho)=<k|rho|k>`; sample with categorical CDF | Bob measures in the chosen basis; X basis uses H before computational measurement. | `bb84/measurement.py:measure_qubit`; `bb84/protocol_simulator.py:BB84Engine.simulate` | `test_bb84_protocol.py`, `test_bb84_reference_parity.py` | Qiskit circuit/Aer sampling; stochastic streams intentionally need not match. |
| `S={i:basis_A[i]=basis_B[i]}`; `eta_sift=|S|/n`; `QBER=k/n` | Reconcile basis, sift bits and count disagreements. Empty-key convention is tested. | `bb84/measurement.py:reconcile_bases,error_statistics`; `engine.py:simulate` | `test_bb84_protocol.py` | Original circuit protocol; fixed-input sift/QBER parity exact. |
| `I(A;E|Bpub)=sum p(a,e,b) log2[p(a,e|b)/(p(a|b)p(e|b))]` | Empirical conditional mutual information for the implemented probe observations. | `bb84/protocol_metrics.py:conditional_mutual_information` | `test_bb84_protocol.py`, `test_eve_information_cmi.py` | Replaces original metric aggregation, not an attack optimizer. |
| `z=Phi^-1((1+C)/2)`; Wilson center `(p+z²/(2n))/(1+z²/n)`; half-width `z/(1+z²/n)*sqrt(p(1-p)/n+z²/(4n²))`, where `p=k/n` | 95% (or requested confidence) interval for binomial QBER, avoiding normal-Wald boundary behavior. | `statistics/confidence_intervals.py:standard_normal_critical,wilson_interval,evaluate_binomial_qber` | `test_statistics.py`; frozen record comparison | Replaces SciPy/reference Wilson calculations; exact equality on 2,304 records. |
| `safe=max(Q_budget-margin,0)`; compare interval endpoints with safe/budget | Source feasibility categories and protocol-abort rule; no redefinition. | `confidence_intervals.py:classify_feasibility,protocol_aborted` | `test_statistics.py`; `test_dataset_reference_parity.py` | Source labels recompute exactly on all v2 records. |
| `Q(a,x)=Gamma(a,x)/Gamma(a)` from lower-gamma power series or upper-gamma continued fraction; `erfc(x)=Q(1/2,x²)`; `log Gamma(z)` by Lanczos/reflection | Supplies the project-owned normal CDF/tails and log-beta prefactor; only elementary `exp`, `log`, `sin`, `sqrt` calls remain from `math`. | `statistics/special_functions.py:log_gamma_positive,regularized_gamma_q,complementary_error_function` | `test_statistics.py:test_project_owned_special_functions_against_scipy` | Replaces `math.lgamma` and `math.erfc`; gamma-Q reference max error `3.61e-15`, log-gamma `1.78e-15` on the listed grid. |
| `Phi(x)=0.5*erfc(-x/sqrt(2))`; inverse by Acklam rational approximation plus bounded Newton steps; `I_x(a,b)` by continued fraction; t CDF/quantile from incomplete beta | Source statistical CDF/quantile routines, paired t summaries and Wilcoxon signed rank. | `statistics/normal_distribution.py`; `statistics/hypothesis_tests.py:regularized_incomplete_beta,student_t_cdf,student_t_quantile,wilcoxon_signed_rank,paired_statistical_comparison` | `test_statistics.py` | Replaces SciPy benchmark calls. Final Phase 9 normal CDF/quantile max errors `1.67e-16`/`1.78e-15`; Student-t `3.33e-15`/`4.01e-13`; paired t p-value difference `~7.2e-16`; Wilcoxon matched fixture. |
| `c=[q_budget,gamma_hat]`; `a=[w0,w1,w0 alpha,w0 beta,w1 theta_norm]` | Canonical observable and policy features; preserve existing partitions; normalization uses only training partition when fitted. | `dataset/schema.py:record_to_arrays`; `dataset/normalization.py:ConditionNormalizer`; `dataset/partitioning.py`; `dataset/sampling.py`; `dataset/batch_iterator.py` | schema/sampling/normalization/loader suites | Replaces source/Torch feature path and sampler; feature arrays/fixed batches matched; weighted frequency max deviation `9.2e-4` in 100,000 draws, within five standard errors. |

### Neural networks and learning

| Equation and symbols | Purpose; shapes | Source function | Verification/test | Original operation replaced / numerical result |
|---|---|---|---|---|
| `Y=X W^T+b` | Batch Linear, `(B,d_in)→(B,d_out)`. | `models/layers.py:Linear` | `test_model_layers.py`, `test_cgan_reference_parity.py` | Torch Linear; generator float32 max forward difference `1.1921e-6`. |
| `LN(x)=gamma*(x-mu)/sqrt(var+eps)+beta` | Per-example feature LayerNorm; mean/variance across last axis. | `models/layers.py:LayerNorm` | `test_model_layers.py`, finite-difference/manual training tests | Torch LayerNorm; input and all parameter VJPs tested. |
| `LeakyReLU(x)=max(x,0.2x)`; sigmoid, tanh, stable softmax | Elementwise activations and normalized family probabilities. | `models/activations.py` | `test_model_activations.py` | Torch activations. |
| `drop(x)=x*m/(1-p)` with Bernoulli mask `m`; identity in eval | Inverted dropout with injectable mask for reference comparison. | `models/layers.py:Dropout` | `test_model_layers.py`, parity tests | Torch dropout mask behavior. |
| `W_eff=W/sigma`, `sigma=u^T W v`; power iteration updates `u,v` | Per-layer spectral normalization, with persistent vectors. | `models/layers.py:SpectralNormLinear` | `test_model_layers.py`, `test_cgan_reference_parity.py` | Torch spectral parametrization; weights, buffer update and derivative parity. |
| `softmax_i(x)=exp(x_i-m)/sum_j exp(x_j-m)`; `g=-log(-log(u))`; `softmax((logits+g)/tau)` | Gumbel family choice; hard one-hot forward and soft straight-through backward. | `models/activations.py:softmax`; `models/gumbel.py:gumbel_softmax` | `test_gumbel.py`, `test_phase7b_reference.py` | Torch Gumbel-Softmax; fixed-uniform forward and VJP matched exactly in reported fixture. |
| cGAN trunk: `[z,c]→Linear→LN→LeakyReLU→Dropout` twice; family `2`, PIR `2`, probe `1`; policy mask as above | Generate two-family distribution and bounded parameters, then canonical five outputs. | `models/classical_conditional_generator.py:ConditionalGenerator.forward,canonical_mask_policy` | cGAN forward/reference tests | Torch modules and source policy multiplication; all compared checkpoint intermediates and outputs. |
| D: `[policy,c]→SN Linear→LeakyReLU→Dropout` twice→SN Linear(1) | Return real/fake logit without sigmoid. | `models/conditional_discriminator.py:ConditionalDiscriminator.forward` | discriminator/reference parity tests | Torch sequential discriminator; every layer/logit parity. |
| `c_s=clip((c-c0)/s,-4,4)`; `phi_z=pi*tanh(W_z z+b_z)`; `phi_c=pi*tanh(W_c c_s+b_c)` | QGAN two encoders output two angles each. | `models/quantum_input_encoder.py:V4QuantumEncoder.forward` | `test_quantum_input_encoder.py`, QGAN reference tests | Torch encoder and clipping; float32 stage errors in validation table. |
| `psi=U(phi) |00>`; `p_i=|psi_i|²`; readout `[p,c_s]→Linear(6,32)→tanh→Linear(32,5)` | Two-qubit hybrid generator; readout outputs family softmax, three sigmoid values, canonical mask. | `models/parameterized_quantum_circuit.py:V4ParameterizedCircuit.run`; `models/hybrid_quantum_generator.py:ConditionalQuantumGenerator.forward`; `models/quantum_probability_readout.py:V4QuantumReadout.forward` | circuit/QGAN forward parity tests | PennyLane QNode/`probs` plus Torch layers; available E8 checkpoint state key/shape/dtype and forward parity verified. |
| `BCE(x,y)=max(x,0)-xy+log(1+e^-|x|)`; `dL/dx=sigmoid(x)-y` | Stable logit BCE and reduction-aware derivative. | `training/losses.py:binary_cross_entropy_with_logits` | manual finite-difference and Phase 7B reference tests | Torch BCE-with-logits; gradient max abs `1.39e-17`. |
| `MSE=mean((x-y)^2)`; derivative `2(x-y)/N` | Mean/sum/none square error. | `training/losses.py:mean_squared_error` | manual and Phase 7B reference tests | Torch MSE; gradient max abs `0`. |
| V3: `d_PIR=alpha/4`, `d_probe=sin²(theta)`; `q=n+d-2nd`; `L_feas=mean[w_PIR(max(q_PIR-safe,0)/.05)^2+w_probe(max(q_probe-safe,0)/.05)^2]` | Soft family-weighted V3 disturbance feasibility objective, with `safe=max(budget-.015,0)` under the source defaults. | `training/losses.py:feasibility_loss_v3` | Phase 7A/7B objective and finite-difference fixtures | Replaces source Torch objective; coefficients/margins retained. |
| V5: `e=(1-sin(theta))/2`; `I_PIR=alpha/2`; `I_probe=(1-H2(e))/2`; `d_PIR=alpha/4`; `d_probe=(1-cos(theta))/4`; `q=n+d-2nd`; `P=mean[(max(q-target,0)/.05)^2]` | Hard-selected family forward with straight-through family derivative; generator loss `L_adv + .1 L_MSE + 2P - 2I`. `H2` is base-2 binary entropy with the source clamp. | `training/losses.py:physical_objective_v5,compose_v5_generator_loss`; `training/synthetic_training_step.py:controlled_v5_step` | Phase 7B Torch values/gradients and synthetic G/D update | Preserves source V5 coefficients and selected-family behavior; this is a controlled synthetic step, not a historical training replay. |
| `dX=G W`; `dW=G^T X`; `db=sum_rows(G)`; `dsoftmax=p*(g-sum(pg))` | Explicit VJPs through Linear, heads and softmax. | `training/gradient_utilities.py`; `training/manual_backpropagation.py:conditional_generator_backward,conditional_discriminator_backward` | Phase 7A/7B tests, centered finite differences | Torch autograd; discriminator max grad abs `4.44e-16`, cGAN max `1.71e-15`. |
| `dW=G/sigma - <G,W> uv^T/sigma²` for detached `u,v` | VJP through effective spectral-normalized weight. | `training/gradient_utilities.py:spectral_norm_backward` | Phase 7B Torch parity | Max abs `2.22e-16`; source uses power iteration, not SVD. |
| `dL/dphi=[L(phi+pi/2)-L(phi-pi/2)]/2` | Parameter-shift derivative per Pauli rotation; classical chain rule propagates to encoders/readout/inputs. | `training/parameter_shift_gradients.py:parameter_shift_vjp`; `training/manual_backpropagation.py:conditional_quantum_generator_backward` | PennyLane, finite difference, entangled/CNOT-free tests | QNode autograd replaced by explicit shift; max parameter-gradient error `2.22e-16` entangled and `5.55e-17` CNOT-free. |
| `g_bar=g*min(1,M/(||g||+1e-6))` | Global L2 norm clipping across gradient mapping. | `training/gradient_utilities.py:clip_grad_norm` | `test_training_manual.py`, Phase 7B | Torch clip; matches fixture. |
| `m_t=beta1*m+(1-beta1)g`, `v_t=beta2*v+(1-beta2)g²`; bias-correct; `p-=lr*mhat/(sqrt(vhat)+eps)` | Named, grouped non-AMSGrad Adam with source epsilon placement/weight decay. | `training/adam_optimizer.py:AdamOptimizer.step` | Phase 7B six-step Torch parity; Phase 8 checkpoint resume | Torch Adam; parameter updates max absolute `0` across six updates. |

### Verification scope note

The maximum errors above come from distinct tests, dtypes and fixtures. Do not compare them as a single benchmark. Exact absolute/relative/RMSE values, precision and tested tolerances are tabulated in [VALIDATION_RESULTS.md](VALIDATION_AND_COMPLIANCE.md). “Replaced” means replaced in the production manual path; the framework implementation remains present as a reference.


## Phase 1 Mathematical Foundations

### Conventions

Statevectors are complex128 arrays of length (2^n). Qubit 0 is the least-significant basis bit: array index (j) represents (|q_{n-1}\ldots q_1q_0\rangle), with (j=\sum_k q_k2^k). A one-wire gate multiplies the amplitudes paired across that wire. For a two-wire gate passed ordered wires `(w0,w1)`, `w0` is local bit 0. For CNOT pass `(control,target)`. A Kronecker product `tensor_product([a,b])` uses conventional `np.kron(a,b)`, so `a` is the most-significant factor.

PennyLane and Qiskit adapters must state their wire mapping explicitly. The parity test maps the manual qubit 0 to PennyLane wire 1 and manual qubit 1 to PennyLane wire 0 so the amplitude arrays share the same index convention. No adapter silently permutes states.

### Gates

The fixed gates are

\[
I=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad
X=\begin{bmatrix}0&1\\1&0\end{bmatrix},\quad
Y=\begin{bmatrix}0&-i\\i&0\end{bmatrix},\quad
Z=\begin{bmatrix}1&0\\0&-1\end{bmatrix},\quad
H=\frac1{\sqrt2}\begin{bmatrix}1&1\\1&-1\end{bmatrix}.
\]

Rotations use the Pauli exponential (R_a(\theta)=e^{-i\theta\sigma_a/2}):

\[
R_X=\begin{bmatrix}c&-is\\-is&c\end{bmatrix},\quad
R_Y=\begin{bmatrix}c&-s\\s&c\end{bmatrix},\quad
R_Z=\begin{bmatrix}e^{-i\theta/2}&0\\0&e^{i\theta/2}\end{bmatrix},
\quad c=\cos(\theta/2),\ s=\sin(\theta/2).
\]

CNOT maps computational basis bits as ((c,t)\mapsto(c,t\oplus c)), where `c` is its control and `t` its target. In the two-wire local little-endian ordering used here its matrix is defined directly in `from_scratch/quantum/gates.py`.

### Statevector evolution and measurement

For a normalized pure state, a gate acts as ( |\psi'\rangle=U|\psi\rangle). Single-wire and two-wire functions explicitly gather affected amplitudes, multiply by the supplied matrix, and write them back. They check dimensions, unitarity, and normalization; they do not repair an invalid input state.

Born probabilities are (p_j=|\psi_j|^2). Categorical sampling normalizes valid nonnegative weights, draws (u\in[0,1)) from an injected RNG, then returns the first index whose cumulative probability exceeds (u). A measured state collapses to the basis vector (|j\rangle) selected by the draw.

### Density matrices

Pure and mixed states use

\[
\rho=|\psi\rangle\langle\psi|,\qquad
\rho=\sum_k p_k|\psi_k\rangle\langle\psi_k|.
\]

Unitary evolution is (\rho'=U\rho U^\dagger), and the trace is (\mathrm{Tr}(\rho)=\sum_i\rho_{ii}). Hermiticity is checked against (\rho^\dagger\). For a 2x2 Hermitian matrix (\begin{bmatrix}a&b\\b^*&d\end{bmatrix}), the implementation computes eigenvalues explicitly as

\[
\lambda_\pm=\frac{a+d}{2}\pm\sqrt{\left(\frac{a-d}{2}\right)^2+|b|^2}.
\]

For a subsystem retained as `keep`, partial trace sums equal traced-out indices: (\rho_{A}[i,j]=\sum_e\rho_{(i,e),(j,e)}). The implementation follows the documented q0-least-significant convention and returns retained wires in ascending order.

### Probability routines

Weights (w_i\ge0), (\sum_iw_i>0), become (p_i=w_i/\sum_jw_j). `validate_distribution` requires finite nonnegative values whose sum is one within the supplied tolerance. Binary entropy is

\[
H_2(p)=-p\log_2p-(1-p)\log_2(1-p),\quad H_2(0)=H_2(1)=0.
\]

Softmax subtracts the largest logit before exponentiation: (s_i=e^{x_i-m}/\sum_je^{x_j-m}), (m=\max_jx_j), to avoid overflow for large finite logits.

### Verification policy

Reference frameworks occur only in `tests/from_scratch/test_reference_parity.py`. State comparisons allow global phase when appropriate; probability and density comparisons use direct values. Deterministic float64 checks use absolute and relative tolerance (10^{-10}). Stochastic measurement parity is checked by frequencies and binomial uncertainty, not by matching framework-specific random bitstrings.


## QGAN V4/V5 quantum generator mathematics

The frozen physical QGAN E8 model is the V4 hybrid architecture fine-tuned by `train_qgan_v5_physical.py`. Phase 6 implements its analytic forward path and the source no-entanglement circuit variant. It does not implement gradients, parameter shift, optimization, or training.

### Architecture and parameters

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

### Equations

With (c_0=(0.08,0.02)), (s=(0.03,0.02)):

\[
c_s=\operatorname{clip}((c-c_0)/s,-4,4),\quad
\phi_z=\pi\tanh(W_z z+b_z),\quad
\phi_c=\pi\tanh(W_c c_s+b_c).
\]

For each operation in the source sequence, the state changes as \(|\psi'\rangle=U|\psi\rangle\). Single-qubit rotations use the verified Phase 1 half-angle matrices, e.g. (R_Y(\theta)=\begin{bmatrix}\cos(\theta/2)&-\sin(\theta/2)\\\sin(\theta/2)&\cos(\theta/2)\end{bmatrix}). CNOT uses control wire 0 and target wire 1 in the source/PennyLane wire convention. The Phase 1 engine uses wire 0 as the local least-significant bit; source wire `i` therefore maps to local wire `1-i`, and a source CNOT(0→1) maps to local wires `(1,0)`. This ordered mapping makes the final state array and returned probabilities already align with PennyLane's `[wire0,wire1]` basis order; there is no post-hoc probability relabeling.

For a normalized pure state, (p_j=|\psi_j|^2), (p_j\ge0), and (sum_j p_j=1). No measurements are sampled. Invalid state norms are rejected by the Phase 1 gate engine rather than repaired. Readout uses (r=[p_0,p_1,p_2,p_3,c_{s,0},c_{s,1}]), (h=\tanh(W_1r+b_1)), (o=W_2h+b_2). Then (w=\operatorname{softmax}(o_{0:2})), ((\alpha,\beta,\theta_n)=\operatorname{sigmoid}(o_{2:5})), and (a=[w_0,w_1,w_0\alpha,w_0\beta,w_1\theta_n]). The output angle is (	heta_E=(\pi/4)\theta_n).

### Checkpoint provenance and scope

The available `checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt` was loaded read-only with weights-only loading. Its tensor names/shapes strictly match this architecture. The frozen CPU benchmark JSON records this exact path and its SHA-256; the V5 physical training script identifies its method and V4 warm-start path. The warm-start V4 checkpoint itself is absent, so the full training lineage cannot be reconstructed from current files. Separately, `qgan_v5_checkpoint_selection.json` points to a different absent 50-epoch checkpoint and a different hash. That discrepancy is preserved: the frozen CPU benchmark's actual physical-run checkpoint is independently identified, but the selection metadata's referenced run is not present. The source no-entanglement model is implemented and parity-tested against its source architecture using independently initialized parameters; no trained no-entanglement checkpoint is in the available checkpoint inventory, so no checkpoint-level claim is made for that ablation.

The earlier simple `QuantumGenerator` prototype in `src/qgan/quantum_generator.py` is not the model associated with the V5 E8 checkpoint. The checkpoint-matched model is specifically `ConditionalQuantumGeneratorV4` from `src/qgan/quantum_generator_v4.py`, used by the V5 physical trainer.


## Quantum Noise Mathematics

### Reference conventions retained

The definitions below follow `src/channel/noise_models.py` from the committed project. All matrices are complex128. Each channel acts as

\[
\mathcal E(\rho)=\sum_i K_i\rho K_i^\dagger,
\qquad \sum_iK_i^\dagger K_i=I.
\]

The original depolarizing parameter (p) is specifically the replacement-map parameter

\[
\mathcal D_p(\rho)=(1-p)\rho+pI/2,
\]

not the total Pauli-error probability. Its Pauli Kraus representation is

\[
K_0=\sqrt{1-3p/4}I,\quad K_1=\sqrt{p/4}X,\quad
K_2=\sqrt{p/4}Y,\quad K_3=\sqrt{p/4}Z.
\]

Thus both BB84 basis error rates and their average are (p/2), matching the dataset relation (q_\mathrm{env}=p_\mathrm{depol}/2).

### Amplitude and phase damping

Zero-temperature amplitude damping uses (γ\in[0,1]):

\[
K_0=\begin{bmatrix}1&0\\0&\sqrt{1-\gamma}\end{bmatrix},\quad
K_1=\begin{bmatrix}0&\sqrt{\gamma}\\0&0\end{bmatrix}.
\]

It transfers excited-state population to (|0\rangle). The original analytic QBER is (q_Z=f_1\gamma), (q_X=(1-\sqrt{1-\gamma})/2), (q=(q_Z+q_X)/2), with (f_1=1/2) for balanced BB84 bits.

Pure phase damping uses (\lambda\in[0,1]):

\[
K_0=\begin{bmatrix}1&0\\0&\sqrt{1-\lambda}\end{bmatrix},\quad
K_1=\begin{bmatrix}0&0\\0&\sqrt{\lambda}\end{bmatrix}.
\]

It leaves the Z populations unchanged and scales each coherence by (\sqrt{1-\lambda}). Consequently (q_Z=0), (q_X=(1-\sqrt{1-\lambda})/2), and the source convention reports (q=q_X/2).

### Thermal relaxation: exact T1/T2 channel

Parameters are T1 and T2 in seconds, duration (t\ge0), and equilibrium excited-state population (q_1\in[0,1]). Set (q_0=1-q_1),

\[
r=1-e^{-t/T_1},\qquad c=e^{-t/T_2}.
\]

The thermal map has the matrix-element action

\[
\rho'_{11}=q_1+(\rho_{11}-q_1)e^{-t/T_1},\quad
\rho'_{00}=1-\rho'_{11},\quad
\rho'_{01}=e^{-t/T_2}\rho_{01},\quad \rho'_{10}=(\rho'_{01})^*.
\]

The source requires (T_1>0), (T_2>0), (t\ge0), (q_1\in[0,1]), and (T_2\le2T_1+10^{-12}\) seconds. The final additive tolerance is the original literal (10^{-12}), not a relative tolerance. Positive infinite T1/T2 and infinite time follow Aer's limiting conventions; NaNs are rejected explicitly.

An exact generalized amplitude damping (GAD) channel first applies population relaxation probability (r) toward (mathrm{diag}(q_0,q_1)):

\[
\begin{aligned}
A_0&=\sqrt{q_0}\,\mathrm{diag}(1,\sqrt{1-r}), &
A_1&=\sqrt{q_0}\begin{bmatrix}0&\sqrt r\\0&0\end{bmatrix},\\
B_0&=\sqrt{q_1}\,\mathrm{diag}(\sqrt{1-r},1), &
B_1&=\sqrt{q_1}\begin{bmatrix}0&0\\\sqrt r&0\end{bmatrix}.
\end{aligned}
\]

Its coherence factor is (e^{-t/(2T_1)}). The residual pure-dephasing factor is

\[
d=e^{-t(1/T_2-1/(2T_1))},\qquad \lambda_\phi=1-d^2.
\]

For the original constraint (T_2\le2T_1), the residual rate is nonnegative. Applying the project's phase-damping channel with parameter (lambda_\phi) after GAD yields total coherence (e^{-t/(2T_1)}d=e^{-t/T_2}). The Kraus set is all products (P_jA_i), where (P_j) are phase-damping operators. This reproduces Aer thermal relaxation for both (T_2\le T_1) and (T_1<T_2\le2T_1), and for all allowed equilibrium populations. It is equivalent to Aer’s reset/Z mixture or canonical Kraus representation, despite the representation differing by regime.

The closed-form theoretical QBER from the reference is

\[
q_Z=\frac{1-e^{-t/T_1}}2,\quad q_X=\frac{1-e^{-t/T_2}}2,\quad q=\frac{q_Z+q_X}2.
\]

For balanced BB84 bits this prediction is independent of (q_1); the test suite checks the map itself at nonzero (q_1).

### Composition and placement

The reference combined builder lists and composes depolarizing, amplitude damping, then phase damping:

\[
\mathcal E_\mathrm{combined}=\mathcal P_\lambda\circ\mathcal A_\gamma\circ\mathcal D_p.
\]

The returned Kraus operators are (P_kA_jD_i). This is the chronological Qiskit `depolarizing_error(...).compose(amplitude_damping_error(...)).compose(phase_damping_error(...))` chain; direct channel-action comparison verifies the order. The source's combined theoretical QBER remains its approximate binary-error composition (q_1+q_2-2q_1q_2), not a newly substituted exact analytic model.

In the original simulator, Aer noise is attached to an `id` transit marker on carrier qubit 0. Direct transmission receives noise at transit. The default Eve path applies the attack, then transit noise; the explicit `before_eve` special case applies noise before intercept-resend. Probe attacks receive noise after the probe on the carrier. Although `distributed` is named in channel documentation, no split-fraction implementation was found. Phase 2 implements channel mathematics and local-qubit placement only; it does not replace or alter the original engine's scheduling.

### Numerical validation

Kraus completeness, trace, Hermiticity, and output diagonal probabilities are checked directly. Positivity uses the closed-form 2x2 eigenvalue expression already present in Phase 1 and, for 4x4 Hermitian matrices, the criterion that every principal minor is nonnegative. Small determinants are computed from the explicit Leibniz formula. This method is limited to dimension four; larger state dimensions raise `NotImplementedError`. No general-purpose eigensolver or silent state renormalization is used.

For small complex128 calculations, reference tests compare density matrices and diagonal probabilities at absolute/relative tolerance (10^{-10}). Random state, mixture, entangled-local-channel, T2-boundary, zero-duration, maximum-noise, and equilibrium-limit cases are included.


## Phase 4: Statistics and Dataset Mathematics

This phase adds framework-independent confidence and benchmark statistics plus a read-only JSON/data path. It consumes Phase 1–3 APIs and does not generate or alter research records.

### Statistical procedures

The standard normal CDF is \(\Phi(x)=\tfrac12\operatorname{erfc}(-x/\sqrt2)\). The inverse uses the Acklam piecewise rational approximation for the lower tail and central region, symmetry \(\Phi^{-1}(p)=-\Phi^{-1}(1-p)\), and up to three Newton steps

\[
x_{j+1}=x_j-\frac{\Phi(x_j)-p}{\phi(x_j)},\quad
\phi(x)=e^{-x^2/2}/\sqrt{2\pi}.
\]

Refinement stops when the step is at most (2\times10^{-15}), or is rejected if the tail PDF makes it numerically unstable; the rational result remains the fallback. Two-sided confidence critical values are obtained from the tail probability \(\alpha/2=(1-c)/2\), avoiding the loss from forming a nearly-one CDF argument. This replaces the source's SciPy `erfinv` call for non-precomputed confidence levels. The exact source critical constants at 90%, 95%, and 99% are reproduced to numerical precision by the inverse calculation.

Wilson score intervals preserve the source formula. For (\hat p=k/n\) and the two-sided normal critical value (z\),

\[
C=\frac{\hat p+z^2/(2n)}{1+z^2/n},\quad
M=\frac{z}{1+z^2/n}\sqrt{\frac{\hat p(1-\hat p)}n+\frac{z^2}{4n^2}},\quad
[L,U]=[\max(0,C-M),\min(1,C+M)].
\]

The exact boundary rules (L=0) for (k=0) and (U=1) for (k=n) remain. Empty binomial samples remain invalid (the generator rejects fewer than one test bit). Feasibility remains **Feasible** iff (U\le Q_{budget}), **Infeasible** iff (L>Q_{budget}), and otherwise **Indeterminate**. Protocol abort remains a separate strict sample rule: abort iff (QBER_{test}>Q_{budget}).

`evaluate_binomial_qber(k, n, q_budget, confidence)` composes these unchanged operations for a measured test sample: it reports the empirical rate (k/n), Wilson bounds and classification, plus the independent strict abort flag. It rejects `n < 1` and invalid error counts rather than defining a value for an empty test sample. `empirical_outcome_stats` separately summarizes observed pass/abort counts with the same Wilson construction; it rejects empty outcome sequences.

For paired comparisons, the mean and sample standard deviation of differences use (\bar d=n^{-1}\sum d_i) and (s_d=\sqrt{\sum(d_i-\bar d)^2/(n-1)}); (t=\bar d/(s_d/\sqrt n)). The two-sided Student-t tail is calculated as

\[
p=I_{\nu/(\nu+t^2)}(\nu/2,1/2),\qquad \nu=n-1,
\]

where the regularized incomplete beta (I_x(a,b)) uses a modified Lentz continued fraction (tolerance (3\times10^{-14}), at most 300 iterations). Student-t quantiles use a bracketed bisection (relative/absolute tolerance (2\times10^{-13}), at most 160 iterations). The confidence interval and effect size preserve the source calculations. Wilcoxon uses `zero_method="wilcox"`: zero differences are removed; nonzero absolute ties receive average ranks. For at most 50 nonzero pairs the exact sign-permutation distribution is accumulated by integer subset-sum dynamic programming on doubled midranks. Above 50, the benchmark's tie-corrected normal approximation is used without continuity correction. The source benchmark's zero-variance shortcut (t=0, p=1, CI at the mean, Wilcoxon statistic null) is retained.

### Dataset schema and transformations

The reader accepts schema version `1.0.0`, preserving the container metadata and dictionaries for every record. Each record contains identifiers and attack family/parameters, `condition`, `raw_observation`, `derived_evaluation`, and `metadata`. Optional condition calibration values retain source defaults; condition `partition` may be absent/null. The source container defaults missing `records`, `hardware_info`, and `summary_statistics` to empty values; this reader retains the empty records and metadata defaults, then checks that declared and actual record counts agree. Required record measurements and provenance are validated; malformed or non-finite values, invalid labels, duplicate sample IDs, inconsistent totals, and invalid partition tags are rejected with a path-specific validation error.

Features preserve reference order and float32 model inputs:

* Condition input (c=[Q_{budget},\gamma_{noise\_hat}]\in\mathbb R^2); ground-truth (p_{depol}) and (q_{env}) are not inputs.
* Policy target (a=[w_{PIR},w_{Probe},w_{PIR}\alpha,w_{PIR}\beta,w_{Probe}\theta_{norm}]\in\mathbb R^5), with (\theta_{norm}=\operatorname{clip}((4/\pi)\theta_E,0,1)\).
* Info gain is retained as a float32 `(N,1)` signal and sample weight is (w_i=\exp(I_{AE,i}/\tau_I)\), where the source floor is \(\tau_I\ge10^{-4}\). Stable log shifting is used only when direct weights overflow/underflow; the normalized sampling probabilities are unchanged.

Condition modes are raw/identity, z-score, and min-max. Z-score uses ((c-\mu)/\sigma); min-max uses ((c-min)/(max-min)). Standard deviation is population (`ddof=0`). The source epsilon floor (10^{-6}) is applied to standard deviations and min-max ranges. No input clipping is performed. The default serialized/checkpoint values remain the fixed C01–C16 training constants. Explicit fitting uses only records with partition `train`; it never reads validation or test rows.

The partition loader does not resplit. It preserves the JSON partition field at condition level and verifies no sample or condition group crosses train, validation, and test. The dataset view keeps only the requested partition, filters to the stored `Feasible` label by default, and excludes Null records by default for partitioned training/validation/test views. An unpartitioned view defaults to include Null. Training weighted sampling uses replacement and exactly `len(train)` draws, matching the source sampler; validation and test batches remain sequential. Batch iteration keeps the final incomplete batch by default and exposes fixed indices for parity checks.

### Frozen dataset inventory and sensitivity

The files `full_training_dataset.json` and `full_training_dataset_v2.json` were read without writing. Their actual counts and partition group sizes are recorded in [PHASE_4_REPORT.md](DEVELOPMENT_HISTORY.md). The fixed C01–C16 defaults intentionally remain separate from fitting on v2's expanded 40-condition training partition; the latter produces new train-only statistics when explicitly requested.

The Phase 3 QBER gap is an aggregate stochastic difference between independent sample paths. Reapplying it as a fixed offset to each existing frozen test rate is a sensitivity scenario, not an estimated number of actual label changes. On identical ((k,n,Q_{budget})) inputs, the manual and reference Wilson intervals and all frozen feasibility labels match exactly; only an actual change in observed sample error counts can move a record across a confidence threshold.


## Complete Mathematical Formula-to-Code Mapping & Verification

This document verifies all **28 mathematical algorithms** specified in the original compliance audit across `from_scratch/` (baseline commit `4bffe1282a4042c9f6dde7d3e86feb4fd204bac1`), providing for each: (1) mathematical formula, (2) source file, (3) class/function name, (4) exact line numbers, (5) external functions used, (6) from-scratch assessment, (7) reference validation evidence, and (8) remaining dependencies or limitations.

---

#### 1. Quantum Gate Construction
1. **Mathematical Formula:**
   - Pauli/Hadamard: $I = \begin{pmatrix}1&0\\0&1\end{pmatrix}$, $X = \begin{pmatrix}0&1\\1&0\end{pmatrix}$, $Y = \begin{pmatrix}0&-i\\i&0\end{pmatrix}$, $Z = \begin{pmatrix}1&0\\0&-1\end{pmatrix}$, $H = \frac{1}{\sqrt{2}}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$.
   - Rotations: $R_X(\theta) = \cos(\theta/2)I - i\sin(\theta/2)X$, $R_Y(\theta) = \cos(\theta/2)I - i\sin(\theta/2)Y$, $R_Z(\theta) = \text{diag}(e^{-i\theta/2}, e^{i\theta/2})$.
   - Two-qubit gates: $\text{CNOT}_{|q_1 q_0\rangle}$, $U_{\text{FPB}}(\theta_E)$, $U_{\text{CR}}(\theta_E) = \begin{pmatrix}1&0&0&0\\0&\cos\theta&0&-\sin\theta\\0&0&1&0\\0&\sin\theta&0&\cos\theta\end{pmatrix}$.
2. **Source File:** `from_scratch/quantum/gates.py`; `from_scratch/bb84/eavesdropping_models.py`
3. **Function / Class:** `I`, `X`, `Y`, `Z`, `H`, `RX`, `RY`, `RZ`, `CNOT`; `build_probe_unitary`, `ControlledRotationModel.__init__`
4. **Line Numbers:** `gates.py:21–54`; `attacks.py:29–33, 50–54`
5. **External Functions Used:** `np.eye`, `np.array`, `np.exp`, `np.isfinite`, `math.sqrt`, `math.cos`, `math.sin`, `math.isfinite`.
6. **From-Scratch Status:** **Yes.** Explicitly constructed complex128 matrices without Qiskit or PennyLane gate objects.
7. **Validation Evidence:** `test_gates.py`, `test_reference_parity.py`, `test_bb84_reference_parity.py`. Max individual-gate statevector error vs. Qiskit `2.80e-17` (`tol 1e-10`).
8. **Limitations:** Supports the 1- and 2-qubit gate set used in BB84/V4 circuits; arbitrary multi-qubit gates are out of scope.

#### 2. Quantum State Evolution
1. **Mathematical Formula:** $|\psi'\rangle = U_{\text{wire}}|\psi\rangle$. Single-qubit paired-amplitude update on indices $(i_0, i_1)$ differing at bit $w$: $\psi'_{i_0} = U_{00}\psi_{i_0} + U_{01}\psi_{i_1}$, $\psi'_{i_1} = U_{10}\psi_{i_0} + U_{11}\psi_{i_1}$. Two-qubit local subspace $(b, b|2^{w_0}, b|2^{w_1}, b|2^{w_0}|2^{w_1})$ multiplied by $4\times 4$ unitary $U$. Tensor product $|\psi_A\rangle \otimes |\psi_B\rangle$.
2. **Source File:** `from_scratch/quantum/statevector.py`
3. **Function / Class:** `validate_statevector`, `zero_state`, `computational_basis_state`, `tensor_product`, `apply_single_qubit_gate`, `apply_two_qubit_gate`
4. **Line Numbers:** `20–123`
5. **External Functions Used:** `np.asarray`, `np.zeros`, `np.kron`, `np.vdot`, `np.eye`, `np.allclose`, `np.all`, `np.isfinite`, `@`, `.conj()`, `.T`, `.copy()`.
6. **From-Scratch Status:** **Yes.** Explicit bitwise amplitude pairing in LSB wire order (qubit 0 = LSB).
7. **Validation Evidence:** `test_statevector.py`, `test_reference_parity.py`. 12 random 10-layer sequences vs. Qiskit max state error `2.29e-16`; PennyLane rotation/CNOT sequence `0.0`.
8. **Limitations:** Exponential $2^n$ memory scaling; validates unitarity via `np.allclose` and checks normalization (`1e-9`/`1e-10`).

#### 3. Born Probability Calculations
1. **Mathematical Formula:** Pure state $p_j = |\langle j|\psi\rangle|^2 = |\psi_j|^2$, $\sum_j p_j = 1$; density matrix $p_i = \langle i|\rho|i\rangle = \text{Re}(\rho_{ii})$; basis-rotated measurement applies $H$ before computational-basis readout when basis is $X$. Sampling draws $u \in [0,1)$ and returns smallest $k$ with $u < \sum_{i \le k} p_i$.
2. **Source File:** `from_scratch/quantum/statevector.py`; `from_scratch/quantum/density.py`; `from_scratch/bb84/measurement.py`
3. **Function / Class:** `probabilities`, `measure`; `measurement_probabilities`; `born_probabilities`, `measure_state`
4. **Line Numbers:** `statevector.py:126–150`; `density.py:115–125`; `bob.py:19–32`
5. **External Functions Used:** `np.abs`, `np.diag`, `np.maximum`, `np.zeros_like`, `np.any`, `sum`. Sampling delegates to `sample_categorical` (`rng.random()`).
6. **From-Scratch Status:** **Yes.** Explicit Born modulus-squared and inverse-CDF sampling without Qiskit `Statevector.probabilities()` or `AerSimulator`.
7. **Validation Evidence:** `test_statevector.py`, `test_density.py`, `test_reference_parity.py` (probability vector max error `2.78e-16` vs. Qiskit).
8. **Limitations:** Computational-basis readout (with Hadamard rotation for $X$-basis).

#### 4. Density Matrix Construction
1. **Mathematical Formula:** Pure $\rho = |\psi\rangle\langle\psi|$; mixed $\rho = \sum_k p_k |\psi_k\rangle\langle\psi_k|$; unitary evolution $\rho' = U\rho U^\dagger$. Physical validation: $\rho = \rho^\dagger$, $\text{Tr}(\rho) = 1$, and $\rho \succeq 0$ via closed-form $2\times 2$ eigenvalues $\lambda_\pm = \frac{a+d}{2} \pm \sqrt{\left(\frac{a-d}{2}\right)^2 + |b|^2}$ or Leibniz principal minors up to $4\times 4$.
2. **Source File:** `from_scratch/quantum/density.py`; `from_scratch/math/linear_algebra.py`
3. **Function / Class:** `pure_state_density`, `mixed_state_density`, `evolve_density`, `validate_density`; `matrix_trace`, `is_hermitian`, `is_positive_semidefinite_2x2`, `_determinant_by_permutations`, `is_positive_semidefinite`
4. **Line Numbers:** `density.py:14–77`; `linear_algebra.py:18–92`
5. **External Functions Used:** `np.outer`, `np.zeros`, `np.asarray`, `np.allclose`, `np.eye`, `np.sqrt`, `np.ix_`, `@`, `.conj()`, `.T`, `itertools.permutations`, `sum`.
6. **From-Scratch Status:** **Yes.** No `qiskit.quantum_info.DensityMatrix` and no `np.linalg.eig`/`det`.
7. **Validation Evidence:** `test_density.py`, `test_channels.py`.
8. **Limitations:** Explicit PSD minor validation raises `NotImplementedError` for dimension $> 4$ (`linear_algebra.py:78–79`, `density.py:73–74`).

#### 5. Partial Trace
1. **Mathematical Formula:** $(\rho_{\text{keep}})_{a,b} = \sum_e \rho_{(a,e),(b,e)}$ over matching bit patterns on `trace_out` wires, preserving ascending order of kept wires.
2. **Source File:** `from_scratch/quantum/density.py`
3. **Function / Class:** `partial_trace`
4. **Line Numbers:** `80–112`
5. **External Functions Used:** `np.asarray`, `np.zeros`, `np.array`, `np.all`, `np.isfinite`.
6. **From-Scratch Status:** **Yes.** Direct bitwise index extraction and accumulation loops; no `qiskit.quantum_info.partial_trace`.
7. **Validation Evidence:** `test_density.py`, `test_reference_parity.py`. Reduced Bell/random state parity max error `1.39e-17` vs. Qiskit.
8. **Limitations:** $O(4^n)$ loop complexity; designed for small systems ($n \le 4$).

#### 6. Kraus Channel Evolution
1. **Mathematical Formula:**
   - Completeness: $S = \sum_i K_i^\dagger K_i = I$.
   - Evolution: $\mathcal{E}(\rho) = \sum_i K_i \rho K_i^\dagger$ (with explicit bitwise subsystem embedding `_embedded_operator` for multi-qubit `wires`).
   - Composition: $\{L_j K_i\}$ giving $\mathcal{E}_2(\mathcal{E}_1(\rho))$.
   - Noise Kraus sets: Depolarizing ($\sqrt{1-3p/4}I, \sqrt{p/4}\{X,Y,Z\}$); Amplitude Damping ($K_0=\text{diag}(1,\sqrt{1-\gamma}), K_1=\sqrt{\gamma}|0\rangle\langle 1|$); Phase Damping ($K_0=\text{diag}(1,\sqrt{1-\lambda}), K_1=\text{diag}(0,\sqrt{\lambda})$); Thermal Relaxation (GAD with $\gamma=1-e^{-t/T_1}, q=p_{\text{excited}}$ followed by pure dephasing $\lambda_\phi = 1-e^{-2t(1/T_2 - 1/(2T_1))}$ for $T_2 \le 2T_1$).
2. **Source File:** `from_scratch/quantum/channels.py`; `from_scratch/quantum/noise_models.py`
3. **Function / Class:** `kraus_completeness_matrix`, `verify_kraus_completeness`, `_embedded_operator`, `apply_kraus_channel`, `compose_kraus_channels`, `apply_channel_sequence`, `validate_channel_output`; `get_depolarizing_kraus`, `get_amplitude_damping_kraus`, `get_phase_damping_kraus`, `get_thermal_relaxation_kraus`, `build_*_noise_model`
4. **Line Numbers:** `channels.py:14–171`; `noise_models.py:47–293`
5. **External Functions Used:** `np.zeros_like`, `np.zeros`, `np.eye`, `np.allclose`, `np.diag`, `np.array`, `@`, `.conj()`, `.T`, `math.sqrt`, `math.expm1`, `math.isinf`, `math.isnan`, `itertools.product`.
6. **From-Scratch Status:** **Yes.** Replaces Qiskit `Kraus`, `SuperOp`, and Aer noise instructions.
7. **Validation Evidence:** `test_channels.py`, `test_noise_models.py`, `test_noise_reference_parity.py`. Max density errors vs. Qiskit/Aer: depolarizing `1.33e-15`, amplitude damping `8.88e-16`, phase damping `1.44e-15`, thermal relaxation `8.88e-16` (density) / `1.33e-15` (SuperOp), combined `2.22e-15`.
8. **Limitations:** Supports 1- and 2-qubit density matrices (`2x2`, `4x4`); `build_combined_noise_model` retains the original pairwise approximate QBER fields alongside exact composed Kraus matrices.

#### 7. QBER (Empirical & Analytical)
1. **Mathematical Formula:** Empirical $\text{QBER} = \frac{k}{n_{\text{sifted}}} = \frac{1}{|S|}\sum_{i \in S}\mathbb{I}[a_i \neq b_i]$ overall and split by $Z/X$ bases. Analytical channel predictions: Depolarizing $p/2$; Amplitude damping $q_Z = f_1\gamma, q_X = (1-\sqrt{1-\gamma})/2$; Phase damping $q_Z = 0, q_X = (1-\sqrt{1-\lambda})/2$; Thermal $q_Z = (1-e^{-t/T_1})/2, q_X = (1-e^{-t/T_2})/2$; Compound $q_1 + q_2 - 2q_1q_2$; PIR $\alpha/4$; CR probe $(1-\cos\theta)/4$.
2. **Source File:** `from_scratch/bb84/measurement.py`; `from_scratch/bb84/protocol_simulator.py`; `from_scratch/quantum/noise_models.py`; `from_scratch/bb84/eavesdropping_models.py`
3. **Function / Class:** `reconcile_bases`, `error_statistics`; `BB84Engine.simulate`; `predict_*_qber`, `compute_basis_qber_from_density_matrices`; `ControlledRotationModel.theoretical_disturbance`
4. **Line Numbers:** `bob.py:35–64`; `engine.py:62–173`; `noise_models.py:176–229, 264–293`; `attacks.py:20–21, 42, 56`
5. **External Functions Used:** `np.flatnonzero`, `np.count_nonzero`, `np.char.strip`, `np.char.upper`, `np.isin`, `math.sqrt`, `math.expm1`, `math.cos`.
6. **From-Scratch Status:** **Yes.**
7. **Validation Evidence:** `test_bb84_protocol.py`, `test_bb84_reference_parity.py`, `test_noise_reference_parity.py`. Analytical noise QBER max error `2.08e-17`; stochastic 14,400-pulse PIR comparison within 4-SE binomial bound.
8. **Limitations:** Uses NumPy `PCG64` RNG (`np.random.default_rng`) for stochastic measurement outcomes.

#### 8. Entropy
1. **Mathematical Formula:** Binary Shannon entropy $H_2(p) = -p\log_2 p - (1-p)\log_2(1-p)$ with $H_2(0)=H_2(1)=0$. Truncated TLGR entropy: $h(x) = H_2(x)$ for $x \le 0.5$, else $1.0$. Clamped training entropy ($p \in [10^{-7}, 1-10^{-7}]$) and derivative $\frac{dH_2}{dp} = \log_2\left(\frac{1-p}{p}\right)$ (zero outside clamp).
2. **Source File:** `from_scratch/math/probability.py`; `from_scratch/bb84/protocol_metrics.py`; `from_scratch/training/losses.py`; `from_scratch/finite_key_education/engine.py`
3. **Function / Class:** `binary_entropy`; `binary_entropy`; `_binary_entropy_and_derivative`; `binary_entropy_truncated`
4. **Line Numbers:** `probability.py:60–72`; `metrics.py:7–13`; `losses.py:41–48`; `finite_key_education/engine.py:21–32`
5. **External Functions Used:** `math.log2`, `math.isfinite`, `np.log2`, `np.clip`, `np.where`.
6. **From-Scratch Status:** **Yes.**
7. **Validation Evidence:** `test_probability.py`, `test_phase7a_discovery.py`, `test_phase14_finite_key_education.py`.
8. **Limitations:** Scalar/vector log2 primitives from `math`/`numpy`.

#### 9. Conditional Mutual Information (CMI)
1. **Mathematical Formula:** $\hat{I}(A; E \mid B_{\text{pub}}) = \sum_{b \in \{Z,X\}} \frac{n_b}{n} \sum_{(a,e)} \frac{c_{b}(a,e)}{n_b} \log_2\left(\frac{c_b(a,e) \cdot n_b}{c_b(a) c_b(e)}\right)$, clamped $\ge 0$.
2. **Source File:** `from_scratch/bb84/protocol_metrics.py`
3. **Function / Class:** `conditional_mutual_information`
4. **Line Numbers:** `16–40`
5. **External Functions Used:** `np.log2`, `np.generic` (scalar conversion), Python `dict` counting.
6. **From-Scratch Status:** **Yes.** Direct empirical plug-in contingency-table summation.
7. **Validation Evidence:** `test_bb84_protocol.py` (`test_conditional_information_edges_and_validation`), matching `src/bb84/bb84_engine_with_eve.py`.
8. **Limitations:** Uncorrected empirical plug-in estimator (exhibits known positive finite-sample bias without permutation null subtraction).

#### 10. Wilson Confidence Intervals
1. **Mathematical Formula:** $z = \Phi^{-1}\left(\frac{1+C}{2}\right)$, $\hat{p} = \frac{k}{n}$, $\text{center} = \frac{k + z^2/2}{n + z^2}$, $\text{margin} = \frac{z}{1 + z^2/n}\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}$, $\text{LCB} = \max(0, \text{center}-\text{margin})$ ($0$ if $k=0$), $\text{UCB} = \min(1, \text{center}+\text{margin})$ ($1$ if $k=n$).
2. **Source File:** `from_scratch/statistics/confidence_intervals.py`
3. **Function / Class:** `standard_normal_critical`, `wilson_interval`, `classify_feasibility`, `protocol_aborted`, `evaluate_binomial_qber`, `empirical_outcome_stats`
4. **Line Numbers:** `30–96`
5. **External Functions Used:** `math.sqrt`, `math.isfinite`. Uses project-owned `normal_quantile`.
6. **From-Scratch Status:** **Yes.** Eliminated `scipy.special.erfinv` present in `src/dataset/statistics.py`.
7. **Validation Evidence:** `test_statistics.py`, `test_dataset_reference_parity.py`. Max diff `2.78e-17` across all 3,456 frozen dataset records; exact 100% feasibility label match.
8. **Limitations:** Binomial i.i.d. sampling assumption (explicitly documented as non-composable security bound).

#### 11. Supported Probability Distributions & Special Functions
1. **Mathematical Formula:**
   - $\ln\Gamma(z)$ via 9-term Lanczos approximation ($g=7$, plus Euler reflection $\ln\pi - \ln\sin(\pi z) - \ln\Gamma(1-z)$ for $z < 0.5$).
   - Upper regularized incomplete gamma $Q(a,x)$ via lower power series ($x < a+1$) and modified Lentz continued fraction ($x \ge a+1$).
   - $\text{erfc}(x) = Q(1/2, x^2)$ for $x \ge 0$ (and $2 - Q(1/2, x^2)$ for $x < 0$).
   - Normal CDF $\Phi(x) = \frac{1}{2}\text{erfc}(-x/\sqrt{2})$; Inverse normal $\Phi^{-1}(p)$ via Acklam rational approximation + up to 3 Newton steps.
   - Categorical normalization & sampling; stable softmax $e^{x_i - \max x}/\sum_j e^{x_j - \max x}$.
2. **Source File:** `from_scratch/statistics/special_functions.py`; `from_scratch/statistics/normal_distribution.py`; `from_scratch/math/probability.py`
3. **Function / Class:** `log_gamma_positive`, `regularized_gamma_q`, `complementary_error_function`; `normal_cdf`, `normal_quantile`; `normalize_weights`, `validate_distribution`, `sample_categorical`, `softmax`
4. **Line Numbers:** `special_functions.py:24–106`; `normal_distribution.py:7–55`; `probability.py:11–85`
5. **External Functions Used:** `math.log`, `math.exp`, `math.sin`, `math.sqrt`, `math.isfinite`, `math.isinf`, `math.isnan`; `np.max`, `np.exp`, `np.sum`; `rng.random()`.
6. **From-Scratch Status:** **Yes.** Phase 9 removed even `math.lgamma` and `math.erfc`.
7. **Validation Evidence:** `test_statistics.py`, `test_probability.py`. vs. SciPy: `log_gamma` max error `1.78e-15`, `gamma_q` `3.61e-15`, `normal_cdf` `1.67e-16`, `normal_quantile` `1.78e-15`.
8. **Limitations:** Iterative convergence bounds (`max_iter=1000` for `gamma_q`, `3` Newton steps for `normal_quantile`).

#### 12. Hypothesis Tests
1. **Mathematical Formula:**
   - Regularized incomplete beta $I_x(a,b)$ via modified Lentz continued fraction.
   - Student-$t$ CDF & two-sided $p$-value: $I_{\text{df}/(\text{df}+t^2)}(\text{df}/2, 1/2)$; quantile via exponential bracket + bisection.
   - Wilcoxon signed-rank ($W^+$): mergesort on $|d_i| > 0$, average midranks for ties, exact subset-sum DP over doubled integer ranks for $n \le 50$ ($p = \min(1, 2\min(L,R)/2^n)$), and tie-corrected normal approximation $z = (W^+ - n(n+1)/4)/\sqrt{(n(n+1)(2n+1) - \sum(t^3-t)/2)/24}$ for $n > 50$.
   - Paired summary: mean difference, sample SD, SE, $t$-CI, Cohen's $d_z$, Student-$t$ and Wilcoxon $p$-values.
2. **Source File:** `from_scratch/statistics/hypothesis_tests.py`
3. **Function / Class:** `_beta_fraction`, `regularized_incomplete_beta`, `student_t_cdf`, `student_t_two_sided_pvalue`, `student_t_quantile`, `wilcoxon_signed_rank`, `paired_statistical_comparison`
4. **Line Numbers:** `11–151`
5. **External Functions Used:** `math.exp`, `math.log`, `math.log1p`, `math.sqrt`, `np.argsort(..., kind="mergesort")`, `np.rint`, `np.abs`, `np.sum`, `np.mean`, `np.std`.
6. **From-Scratch Status:** **Yes (special functions & DP written explicitly; uses `np.argsort` for sorting).** Replaces `scipy.stats.ttest_rel` and `scipy.stats.wilcoxon`.
7. **Validation Evidence:** `test_statistics.py`. Student-$t$ CDF `3.33e-15`, quantile `4.01e-13`, paired $t$ $p$-value diff `~7.2e-16`, Wilcoxon exact/large fixtures match SciPy.
8. **Limitations:** Uses `np.argsort` (flagged as algorithmic sort boundary).

#### 13. Neural Network Linear Layers
1. **Mathematical Formula:** $Y = X W^T + b$, with PyTorch-compatible uniform initialization $W_{ij}, b_i \sim \mathcal{U}(-1/\sqrt{d_{\text{in}}}, 1/\sqrt{d_{\text{in}}})$.
2. **Source File:** `from_scratch/models/layers.py`; `from_scratch/models/parameters.py`
3. **Function / Class:** `Linear.__init__`, `Linear.__call__`; `linear_parameters`, `ParameterCollection`
4. **Line Numbers:** `layers.py:17–31`; `parameters.py:14–66`
5. **External Functions Used:** `@`, `.T`, `np.asarray`, `np.sqrt`, `rng.uniform`.
6. **From-Scratch Status:** **Yes.** Replaces `torch.nn.Linear`.
7. **Validation Evidence:** `test_model_layers.py`, `test_cgan_reference_parity.py`.
8. **Limitations:** Uses `rng.uniform` for random weight initialization.

#### 14. Activation Functions (incl. Gumbel-Softmax)
1. **Mathematical Formula:** $\text{ReLU}(x) = \max(x, 0)$; $\text{LeakyReLU}(x) = x$ if $x \ge 0$ else $0.2x$; $\sigma(x) = \frac{1}{1+e^{-x}}$ (branch-split for stability); $\tanh(x)$; $\text{softmax}(x)_i = \frac{e^{x_i - \max x}}{\sum_j e^{x_j - \max x}}$; Gumbel-Softmax $y = \text{softmax}((x + g)/\tau)$ with $g = -\ln(-\ln u)$, $u \in (0,1)$, and optional argmax one-hot scattering (`hard=True`).
2. **Source File:** `from_scratch/models/activations.py`; `from_scratch/models/gumbel.py`
3. **Function / Class:** `relu`, `leaky_relu`, `sigmoid`, `tanh`, `softmax`; `gumbel_softmax`
4. **Line Numbers:** `activations.py:5–39`; `gumbel.py:6–29`
5. **External Functions Used:** `np.maximum`, `np.where`, `np.exp`, `np.tanh`, `np.max`, `np.sum`, `np.log`, `np.argmax`, `np.put_along_axis`, `np.expand_dims`, `rng.random()`.
6. **From-Scratch Status:** **Yes.** Replaces `torch.nn.functional.{relu, leaky_relu, sigmoid, tanh, softmax, gumbel_softmax}`.
7. **Validation Evidence:** `test_model_activations.py`, `test_gumbel.py`, `test_phase7b_reference.py`.
8. **Limitations:** Forward `gumbel_softmax` does not attach an autograd graph; straight-through gradient is handled explicitly in `conditional_generator_backward`.

#### 15. Layer Normalization
1. **Mathematical Formula:** $\mu = \frac{1}{d}\sum_{j=1}^d x_j$, $\sigma^2 = \frac{1}{d}\sum_{j=1}^d (x_j - \mu)^2$, $\text{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$.
2. **Source File:** `from_scratch/models/layers.py`; `from_scratch/models/normalization.py`
3. **Function / Class:** `LayerNorm`
4. **Line Numbers:** `layers.py:34–50`; `normalization.py:1–4` (re-export)
5. **External Functions Used:** `np.mean`, `np.sqrt`, `np.ones`, `np.zeros`.
6. **From-Scratch Status:** **Yes.** Replaces `torch.nn.LayerNorm`.
7. **Validation Evidence:** `test_model_layers.py`, `test_cgan_reference_parity.py`.
8. **Limitations:** Normalizes over last feature axis (`axis=-1`), matching PyTorch `LayerNorm(features)`.

#### 16. Spectral Normalization and Power Iteration
1. **Mathematical Formula:** During training, perform $n_{\text{iter}}=1$ power iteration: $u \leftarrow \frac{W v}{\|W v\|_2}$, $v \leftarrow \frac{W^T u}{\|W^T u\|_2}$; spectral estimate $\sigma = u^T W v$; effective weight $W_{\text{eff}} = W / \sigma$; output $X W_{\text{eff}}^T + b$.
2. **Source File:** `from_scratch/models/layers.py`
3. **Function / Class:** `_unit`, `SpectralNormLinear`
4. **Line Numbers:** `73–112`
5. **External Functions Used:** `@`, `.T`, `np.sqrt`, `np.sum`, `np.ones` (computes vector L2 norm manually without `np.linalg.norm`).
6. **From-Scratch Status:** **Yes.** Replaces `torch.nn.utils.parametrizations.spectral_norm`.
7. **Validation Evidence:** `test_model_layers.py`, `test_cgan_reference_parity.py` (matches Torch power-iteration state updates & logits).
8. **Limitations:** Single spectral dimension (`dim=0`), matching research discriminator.

#### 17. Classical Forward Propagation (cGAN Generator & Discriminator)
1. **Mathematical Formula:**
   - Generator: $h_0 = [z, c] \in \mathbb{R}^{B \times 18} \to [\text{Linear} \to \text{LayerNorm} \to \text{LeakyReLU}_{0.2} \to \text{Dropout}]^{\times 2} \to$ heads (`family` 2D softmax/Gumbel, `pir` 2D sigmoid, `probe` 1D sigmoid) $\to a_{\text{masked}} = [w_0, w_1, w_0\alpha, w_0\beta, w_1\theta_{\text{norm}}]$.
   - Discriminator: $[a_{\text{masked}}, c] \in \mathbb{R}^{B \times 7} \to [\text{SpectralLinear} \to \text{LeakyReLU}_{0.2} \to \text{Dropout}]^{\times 2} \to \text{SpectralLinear}(64, 1) \to \text{logit}$.
2. **Source File:** `from_scratch/models/classical_conditional_generator.py`; `from_scratch/models/conditional_discriminator.py`
3. **Function / Class:** `canonical_mask_policy`, `ConditionalGenerator`; `ConditionalDiscriminator`
4. **Line Numbers:** `classical_conditional_generator.py:10–79`; `conditional_discriminator.py:8–63`
5. **External Functions Used:** `np.concatenate`, `np.asarray`, `@`, `math.pi`, `rng.random()`.
6. **From-Scratch Status:** **Yes.** Replaces PyTorch `nn.Module` forward passes.
7. **Validation Evidence:** `test_cgan_forward.py`, `test_discriminator_forward.py`, `test_cgan_reference_parity.py`. Generator float32 max error vs. Torch `1.1921e-6`, discriminator `1.1921e-7`.
8. **Limitations:** Supports the project's canonical 2-family / 5-policy architecture.

#### 18. Hybrid Quantum Forward Propagation (QGAN V4/V5)
1. **Mathematical Formula:**
   - Encoder: $c_s = \text{clip}((c - c_0)/s, -4, 4)$; $\phi_z = \pi\tanh(W_z z + b_z)$; $\phi_c = \pi\tanh(W_c c_s + b_c)$.
   - Circuit: $|\psi(\phi, w)\rangle = \left(\prod_{\ell=0}^{L-1} \text{CNOT}_{0,1} \prod_{q=0}^1 R_Z(w_{\ell,q,1}) R_Y(w_{\ell,q,0})\right) \left(\prod_{q=0}^1 R_X(\phi_{c,q}) R_Y(\phi_{z,q})\right)|00\rangle$.
   - Readout: $[p_{00}, p_{01}, p_{10}, p_{11}, c_{s,0}, c_{s,1}] \to \text{Linear}(6,32) \to \tanh \to \text{Linear}(32,5) \to$ softmax/sigmoid heads + canonical 5D mask.
2. **Source File:** `from_scratch/models/quantum_input_encoder.py`; `from_scratch/models/parameterized_quantum_circuit.py`; `from_scratch/models/quantum_probability_readout.py`; `from_scratch/models/hybrid_quantum_generator.py`
3. **Function / Class:** `V4QuantumEncoder`; `V4ParameterizedCircuit`; `V4QuantumReadout`; `ConditionalQuantumGenerator`
4. **Line Numbers:** `quantum_input_encoder.py:8–41`; `parameterized_quantum_circuit.py:7–53`; `quantum_probability_readout.py:8–23`; `hybrid_quantum_generator.py:9–58`
5. **External Functions Used:** `np.clip`, `np.pi`, `np.stack`, `np.concatenate`, `rng.standard_normal` (init only).
6. **From-Scratch Status:** **Yes.** Replaces PennyLane `QNode` + PyTorch `nn.Module`.
7. **Validation Evidence:** `test_quantum_input_encoder.py`, `test_parameterized_circuit.py`, `test_qgan_forward.py`, `test_qgan_reference_parity.py`. Quantum state error vs. PennyLane `1.2413e-16`; final policy float32 error vs. Torch/PennyLane `5.9605e-8`.
8. **Limitations:** Supports 2-qubit V4/V5 circuit topology (`entanglement=True/False`).

#### 19. Quantum Probability Calculations (Parameterized Circuit)
1. **Mathematical Formula:** $p_j = |\langle j | \psi_{\text{out}} \rangle|^2$ for $j \in \{00, 01, 10, 11\}$, translating PennyLane MSB wire ordering (`wire 0` MSB) to local LSB ordering (`local_wire = 1 - source_wire`).
2. **Source File:** `from_scratch/models/parameterized_quantum_circuit.py`; `from_scratch/quantum/statevector.py`
3. **Function / Class:** `V4ParameterizedCircuit.run`, `V4ParameterizedCircuit.run_batch`; `probabilities`
4. **Line Numbers:** `parameterized_quantum_circuit.py:14–53`; `statevector.py:126–134`
5. **External Functions Used:** `np.abs`, `np.isclose`, `np.stack`.
6. **From-Scratch Status:** **Yes.** Replaces `qml.probs(wires=[0, 1])`.
7. **Validation Evidence:** `test_parameterized_circuit.py`, `test_qgan_reference_parity.py`. Probabilities match PennyLane (`2.6584e-8` across float64-vs-float32 comparison).
8. **Limitations:** Fixed to 2 qubits (`4` basis states).

#### 20. Classical Loss Functions & Physical V3/V5 Objectives
1. **Mathematical Formula:**
   - BCE-with-logits: $\ell(x, y) = \max(x,0) - xy + \ln(1 + e^{-|x|})$, $\frac{\partial \ell}{\partial x} = \sigma(x) - y$.
   - MSE: $\ell(\hat{y}, y) = (\hat{y}-y)^2$, $\frac{\partial \ell}{\partial \hat{y}} = 2(\hat{y}-y)$.
   - Physical V5: $p_e = \frac{1-\sin\theta}{2}$, $I_{\text{PIR}}=\frac{\alpha}{2}$, $I_{\text{probe}}=\frac{1-H_2(p_e)}{2}$, $d_{\text{PIR}}=\frac{\alpha}{4}$, $d_{\text{probe}}=\frac{1-\cos\theta}{4}$, $q_{\text{pred}} = \gamma + d - 2\gamma d$, $P = \text{mean}\left[\left(\frac{\max(q_{\text{pred}} - q_{\text{target}}, 0)}{0.05}\right)^2\right]$, $\mathcal{L}_G = \mathcal{L}_{\text{adv}} + 0.1\mathcal{L}_{\text{MSE}} + 2 P - 2 I$.
2. **Source File:** `from_scratch/training/losses.py`
3. **Function / Class:** `binary_cross_entropy_with_logits`, `mean_squared_error`, `_binary_entropy_and_derivative`, `physical_objective_v5`, `feasibility_loss_v3`, `compose_v5_generator_loss`
4. **Line Numbers:** `20–117`
5. **External Functions Used:** `np.maximum`, `np.log1p`, `np.exp`, `np.abs`, `np.clip`, `np.log2`, `np.where`, `np.sin`, `np.cos`, `np.argmax`, `np.arange`, `np.mean`, `np.sum`.
6. **From-Scratch Status:** **Yes.** Exact analytic gradients computed without PyTorch autograd.
7. **Validation Evidence:** `test_phase7a_discovery.py`, `test_phase7b_reference.py`. BCE/MSE gradients vs. Torch: `1.39e-17` / `0.0`.
8. **Limitations:** Assumes `qber_target` and `condition` are treated as constants w.r.t. generator gradients, matching `src/qgan/physical_objective_v5.py`.

#### 21. Manual Backpropagation
1. **Mathematical Formula:**
   - Linear VJP: $\nabla_X = G W$, $\nabla_W = G^T X$, $\nabla_b = \sum_{\text{batch}} G$.
   - LayerNorm VJP: $\nabla_x = \frac{\text{inv}}{d}\left(d\,\widehat{dx} - \sum_j \widehat{dx}_j - \hat{x}\sum_j \widehat{dx}_j \hat{x}_j\right)$, $\nabla_\gamma = \sum_{\text{batch}} G \odot \hat{x}$, $\nabla_\beta = \sum_{\text{batch}} G$.
   - Softmax VJP: $p \odot (g - \sum_k g_k p_k)$; Sigmoid VJP: $g \odot y(1-y)$; Tanh VJP: $g \odot (1-h^2)$; LeakyReLU VJP: $g \odot \mathbb{I}[y>0 ? 1 : 0.2]$.
   - SpectralNorm VJP (detached $u,v$): $\nabla_W = \frac{G}{\sigma} - \frac{\langle G, W\rangle}{\sigma^2} u v^T$.
   - ReLU MLP backprop in defensive baselines: $\delta = \frac{2(\hat{y}-y)}{N}$, $\nabla_{W_2} = H^T\delta$, $\nabla_{W_1} = X^T(\delta W_2^T \odot \mathbb{I}[Z_1 > 0])$.
2. **Source File:** `from_scratch/training/gradient_utilities.py`; `from_scratch/training/manual_backpropagation.py`; `from_scratch/defensive/baselines.py`
3. **Function / Class:** `linear_backward`, `layer_norm_backward`, `softmax_backward`, `spectral_norm_backward`; `conditional_generator_backward`, `conditional_quantum_generator_backward`, `conditional_discriminator_backward`; `_mlp_train`
4. **Line Numbers:** `gradient_utilities.py:5–35`; `manual_backpropagation.py:7–130`; `baselines.py:43–56`
5. **External Functions Used:** `@`, `.T`, `np.sum`, `np.mean`, `np.sqrt`, `np.where`, `np.outer`, `np.concatenate`.
6. **From-Scratch Status:** **Yes.** Full manual reverse-mode VJPs across cGAN, QGAN, discriminator, and defensive MLP.
7. **Validation Evidence:** `test_phase7a_discovery.py`, `test_phase7b_reference.py`. Max param VJP errors vs. Torch: cGAN `1.71e-15`, Discriminator `4.44e-16`, SpectralNorm `2.22e-16`, Hybrid QGAN `2.22e-16` (entangled) / `5.55e-17` (no-CNOT).
8. **Limitations:** Training dropout backward requires the exact forward mask; Gumbel straight-through uses soft surrogate VJP.

#### 22. Quantum Parameter-Shift Derivatives
1. **Mathematical Formula:** For each independent Pauli rotation angle $\phi_k$ with generator eigenvalues $\pm 1/2$:
   $$\frac{\partial \mathcal{L}}{\partial \phi_k} = \frac{\mathcal{L}(\phi_k + \pi/2) - \mathcal{L}(\phi_k - \pi/2)}{2}, \quad \mathcal{L}(\phi) = \sum_{b,j} g_{b,j}\, p_j(\phi_b)$$
2. **Source File:** `from_scratch/training/parameter_shift_gradients.py`
3. **Function / Class:** `parameter_shift_vjp`
4. **Line Numbers:** `5–25`
5. **External Functions Used:** `np.sum`, `np.ndindex`, `np.empty_like`, `np.result_type`, `np.pi`.
6. **From-Scratch Status:** **Yes.** Replaces PennyLane QNode backpropagation / parameter-shift differentiation.
7. **Validation Evidence:** `test_phase7a_discovery.py`, `test_phase7b_reference.py`. Max parameter-shift error vs. PennyLane: `2.78e-16` (entangled) and `1.11e-16` (CNOT-free).
8. **Limitations:** Assumes each stored weight and encoded angle appears once per circuit evaluation (`V4ParameterizedCircuit`).

#### 23. Gradient Clipping
1. **Mathematical Formula:** $\|g\|_p = \left(\sum_k \sum |g_k|^p\right)^{1/p}$, $\text{scale} = \min\left(1, \frac{M}{\|g\|_p + \epsilon}\right)$, $\bar{g}_k = \text{scale} \cdot g_k$ ($\epsilon = 10^{-6}$).
2. **Source File:** `from_scratch/training/gradient_utilities.py`
3. **Function / Class:** `clip_grad_norm`
4. **Line Numbers:** `37–44`
5. **External Functions Used:** `np.abs`, `np.sum`, `np.all`, `np.isfinite` (explicitly avoids `np.linalg.norm`).
6. **From-Scratch Status:** **Yes.** Replaces `torch.nn.utils.clip_grad_norm_`.
7. **Validation Evidence:** `test_phase7a_discovery.py`, `test_phase7b_reference.py`.
8. **Limitations:** Returns clipped dict + pre-clipping norm without mutating input dict.

#### 24. Adam Optimization
1. **Mathematical Formula:** $g_t \leftarrow g_t + \lambda_{\text{wd}} p_{t-1}$; $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$; $v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$; $p_t = p_{t-1} - \frac{\alpha}{1-\beta_1^t} \cdot \frac{m_t}{\sqrt{v_t}/\sqrt{1-\beta_2^t} + \epsilon}$.
2. **Source File:** `from_scratch/training/adam_optimizer.py`; `from_scratch/defensive/baselines.py`
3. **Function / Class:** `AdamOptimizer`; `_mlp_train`
4. **Line Numbers:** `adam_optimizer.py:5–64`; `baselines.py:43–56`
5. **External Functions Used:** `np.sqrt`, `np.zeros_like`, `np.issubdtype`, `np.all`, `np.isfinite`.
6. **From-Scratch Status:** **Yes.** Replaces `torch.optim.Adam`.
7. **Validation Evidence:** `test_phase7a_discovery.py`, `test_phase7b_reference.py`, `test_phase8_package.py`. Matches Torch non-AMSGrad Adam across 6 steps with `0.0` max error (`tol 2e-14`).
8. **Limitations:** Non-AMSGrad Adam only; does not import Torch optimizer state dictionaries directly.

#### 25. Ridge Regression
1. **Mathematical Formula:** Standardized features $\tilde{X} = (X - \mu)/\sigma$; objective $\mathcal{L}(w,b) = \frac{1}{2m}\|\tilde{X}w + b - y\|_2^2 + \frac{\lambda}{2}\|w\|_2^2$; full-batch gradient descent $w \leftarrow w - \eta\left(\frac{1}{m}\tilde{X}^T(\tilde{X}w+b-y) + \lambda w\right)$, $b \leftarrow b - \frac{\eta}{m}\sum(\tilde{X}w+b-y)$ (`epochs=1200, lr=0.03, l2=0.001`).
2. **Source File:** `from_scratch/defensive/baselines.py`
3. **Function / Class:** `_scale_fit`, `_linear_train`, `_predict`, `fit_baselines`, `predict_model`
4. **Line Numbers:** `15–29, 59–96`
5. **External Functions Used:** `@`, `.T`, `np.column_stack`, `np.ones`, `np.zeros`, `np.mean`, `np.std`, `np.clip`.
6. **From-Scratch Status:** **Yes.** Explicitly avoids `sklearn.linear_model.Ridge` and `np.linalg.solve`/`inv`.
7. **Validation Evidence:** `test_phase11_defensive.py` and Phase 11 `baseline_results.json` (Test MAE `0.00704`, Held-out MAE `0.00604`).
8. **Limitations:** Fixed optimization schedule (`1200` steps, `lr=0.03`, `l2=0.001`); group-bootstrap evaluation uses `rng.choice`; percentile summaries use the project-owned `linear_quantile`.

#### 26. MLP Training (Defensive Baseline)
1. **Mathematical Formula:** 1-hidden-layer ReLU MLP ($\mathbb{R}^{16} \to \text{ReLU}(8) \to \mathbb{R}^1$), He normal init $\mathcal{N}(0, \sqrt{2/d_{\text{in}}})$, MSE loss with manual ReLU backprop and manual Adam updates; validation MAE model selection over `epochs in (150, 400, 900)` across seeds `(11, 29, 47)`.
2. **Source File:** `from_scratch/defensive/baselines.py`
3. **Function / Class:** `_mlp_init`, `_mlp_forward`, `_mlp_train`, `fit_baselines`, `predict_model`
4. **Line Numbers:** `32–56, 67–96`
5. **External Functions Used:** `@`, `.T`, `np.maximum`, `np.sqrt`, `np.zeros`, `np.zeros_like`, `np.mean`, `np.abs`, `np.stack`, `np.clip`, `rng.normal`.
6. **From-Scratch Status:** **Yes (except `rng.normal` for He init).**
7. **Validation Evidence:** `test_phase11_defensive.py` and Phase 11 `baseline_results.json` (3-seed Test MAE `0.04297`, Held-out MAE `0.03676`).
8. **Limitations:** Uses `rng.normal` in `_mlp_init` and `rng.choice` for bootstrap resampling; quantiles use the project-owned `linear_quantile`.

#### 27. Defensive Statistical Assessment
1. **Mathematical Formula:** Direct $\hat{q} = k/n$, sifting efficiency $n_{\text{sift}}/n_{\text{tx}}$, descriptive SE $\sqrt{\hat{q}(1-\hat{q})/n}$, 95% (or configured) Wilson interval $[q_L, q_U]$, Bonferroni basis difference $[q_{Z,L} - q_{X,U},\, q_{Z,U} - q_{X,L}]$ at per-component confidence $1 - (1-C)/2$, minimum-count sufficiency ($n \ge 30$), and threshold classification (`within_configured_limit` if $q_U \le L$, `elevated_observed_disturbance` if $q_L > L$, else `inconclusive`).
2. **Source File:** `from_scratch/defensive_assessment/engine.py`; `from_scratch/defensive_assessment/schema.py`
3. **Function / Class:** `_basis_report`, `assess_observation`; `Observation`, `parse_observation`, `load_json_observations`
4. **Line Numbers:** `engine.py:26–217`; `schema.py:49–258`
5. **External Functions Used:** Standard Python + `from_scratch.statistics.confidence_intervals.wilson_interval` + `json` (`loads`). **Zero NumPy calls.**
6. **From-Scratch Status:** **Yes (100% pure Python + project-owned `wilson_interval`).**
7. **Validation Evidence:** `test_phase13_defensive_assessment.py` (19 tests) and Phase 13 compatibility check across 360 Phase 11 records (`0.0` max Wilson difference).
8. **Limitations:** Descriptive binomial statistics only; explicitly marks `is_finite_key_security_certification: False`.

#### 28. Educational Finite-Key Equations (TLGR 2012 Eqs. S3–S4)
1. **Mathematical Formula:**
   $$\mu = \sqrt{\frac{n+k}{nk}\cdot\frac{k+1}{k}\ln\left(\frac{1}{\epsilon}\right)}, \quad \ell \le \left\lfloor n\big(q - h_{\text{trunc}}(Q_{\text{tol}} + \mu)\big) + 2 + 2\log_2\bar{\epsilon} - \text{leak}_{\text{EC}} + \log_2\epsilon_{\text{cor}} - 1 \right\rfloor$$
   subject to $2\epsilon + \bar{\epsilon} \le \epsilon_{\text{sec}}$, $\lambda_{\text{obs}} = \text{errors}/k \le Q_{\text{tol}}$, and $n+k \le 2^{53}$.
2. **Source File:** `from_scratch/finite_key_education/engine.py`; `from_scratch/finite_key_education/schema.py`
3. **Function / Class:** `binary_entropy_truncated`, `_assumption_assessment`, `evaluate_finite_key`; `FiniteKeyInput`, `parse_finite_key_input`
4. **Line Numbers:** `engine.py:21–240`; `schema.py:67–182`
5. **External Functions Used:** `math.sqrt`, `math.log`, `math.log2`, `math.floor`, `math.isfinite`. **Zero NumPy calls.**
6. **From-Scratch Status:** **Yes (100% pure Python + `math`).**
7. **Validation Evidence:** `test_phase14_finite_key_education.py` (7 tests).
8. **Limitations:** Conditional educational arithmetic only; evaluates a single caller-supplied feasible $(\epsilon, \bar{\epsilon})$ allocation (no optimization over allocations), does not ingest Phase 13 records, and does not certify physical QKD security (`certified: False`).


### Quantile reference evidence

`tests/from_scratch/test_quantiles.py` compares the project-owned routine, introduced in correction commit `c37d65b`, to the original `np.quantile` defaults with `rtol=0`, `atol=1e-15` over endpoint and interior probabilities, ties, constant samples, a single value, flattened multidimensional samples, and seeded arrays of sizes 1 through 1000. Invalid out-of-range/NaN/infinite q values are rejected by both; empty samples are rejected by both (NumPy 2.4.6 raises IndexError, project API raises the documented ValueError). Complex/nonfinite samples and multidimensional q are explicitly outside the supported domain and rejected by the project routine.
