# Faculty Guide

This consolidated reference replaces multiple development-era documents. Original local copies are preserved in the organization worktree but are not included as separate public files.


## Viva questions and concise answers

1. **What is the research problem?** The original study evaluates simulated learned policies in a BB84 model; the later defensive task estimates benign-channel expected QBER. These are separate questions.
2. **Is this real QKD?** No. It is a simulator and local research UI; it has no real device/network.
3. **What is BB84?** Alice encodes random bits in one of two conjugate bases; Bob measures in a random basis; matching bases are sifted and sampled for disturbance.
4. **What is QBER?** Errors divided by compared sifted bits when the denominator is positive. It is an empirical statistic.
5. **Why use NumPy?** It provides array/matrix arithmetic and random-number infrastructure. Source algorithms such as gate evolution, channel application, model forward/backward, parameter shifts, clipping and Adam are explicitly implemented for the supported architecture.
6. **Is the software library-free?** No; NumPy is a fundamental dependency. Reference tests and original research use additional frameworks.
7. **What does parameter shift mean?** For a supported single-occurrence Pauli rotation and expectation, the derivative is half the difference at ±π/2 shifts. It is not universal for arbitrary nonlinear losses or repeated gates.
8. **What is the QGAN size?** A two-qubit variational circuit surrounded by classical encoders/readout, classically simulated. This size demonstrates formulas, not advantage.
9. **Was quantum advantage shown?** No. No quantum hardware or fair scalable advantage evidence exists.
10. **What does a Wilson interval provide?** An approximate binomial proportion interval under sampling assumptions; it is not a QKD composable security bound.
11. **What did Phase 11 find?** Direct observed QBER MAE was 0.00605 on test and 0.00550 on held-out conditions, below ridge and MLP. The conditions remain within the designed simulator support.
12. **Why keep a neural baseline that performs poorly?** To report the predeclared comparison honestly; the direct statistic is the stronger baseline for this target.
13. **What is the target?** Simulator-expected mean benign-channel QBER, not an attacker label or secret key.
14. **What is a phase error?** A proof quantity associated with complementary-basis disagreement and key-bit uncertainty; not automatically equal to total observed QBER.
15. **What is smooth min-entropy?** A composable measure of worst-case unpredictability of a key conditioned on Eve, allowing a bounded smoothing distance. Here it appears only in the selected paper's proof, not as an empirically measured project quantity.
16. **Why subtract reconciliation leakage?** Public error-correction messages reveal information; a proof must bound the total leakage.
17. **What does privacy amplification do?** A suitable universal hash compresses a reconciled raw key to reduce Eve's information under the theorem's bound.
18. **Does the Phase 14 evaluator make a key?** No; it computes illustrative conditional theorem arithmetic from synthetic values and always reports uncertified.
19. **Why select TLGR?** Its asymmetric BB84 theorem explicitly separates an X key, Z sampling, finite-size phase-error margin, leakage and security budgets. Its required protocol is not implemented here.
20. **What is the main Phase 11 limitation?** Entirely simulator-generated; held-out-condition data is not external hardware or a new physical distribution.
21. **Were original model results retrained?** No; frozen artifacts and reported research outputs are preserved.
22. **Can the historical training be exactly replayed?** Not established. Some checkpoint/selection lineage and the trained CNOT-free checkpoint are unavailable.
23. **What does a passing test suite establish?** The tested software behavior on those test cases; it does not validate a scientific hypothesis or cryptographic security.
24. **What remains before publication?** Human manuscript authorship/metadata, expert review, claim-by-claim scrutiny, external reproducibility where possible, and a coherent scope decision separating the generative and defensive studies.

### Detailed follow-up answers

#### Why is NumPy used if the project implements the mathematics manually?

NumPy supplies basic numerical infrastructure: arrays, matrix multiplication, elementwise operations, reductions and pseudorandom sampling. It is not an autodifferentiation or quantum simulator fallback in the `from_scratch` production path. The supported algorithmic routines—gate/state evolution, Kraus application, BB84 sampling logic, Wilson/statistical calculations, the specified network forward and backward operations, quantum parameter-shift calls, gradient clipping and Adam updates—are implemented in project code and tested against reference fixtures. “From scratch” therefore means the defined operations are explicitly implemented on top of NumPy, not that the project has no dependencies. Reference frameworks remain in research code and validation tests.

#### What exactly does the Phase 11 result say?

The task predicts a simulator-computed expected mean QBER for benign channel configurations from sixteen observed count/QBER/Wilson features. The split assigns whole scenario groups. On 54 test records the direct observed error fraction had MAE 0.00605, compared with ridge 0.00704 and a three-seed MLP mean 0.04297. On 36 held-out-condition records the corresponding errors were 0.00550, 0.00604 and 0.03676. MAE is measured in QBER probability units. The held-out groups are new configurations inside the designed simulator support. This does not show device generalization, attack detection, QKD security, or a general law that classical estimators always win.

#### Why can’t the Wilson interval be used as a QKD key-security bound?

Wilson quantifies uncertainty for a binomial proportion under its sampling model. A composable QKD proof must bound an adversary's information conditioned on the full public transcript, account for complementary-basis phase errors and finite sampling according to a precise protocol, subtract bounded reconciliation leakage, apply privacy amplification and correctness verification, and compose the authentication failure budget. The Phase 14 evaluator follows one published theorem's conditional arithmetic, but the project's symmetric simulator does not collect the required asymmetric protocol transcript or validate the source and measurement assumptions. It therefore reports no certified key.

#### Does the parameter-shift result differentiate the entire QGAN training objective?

The exact shift rule is used for supported single-occurrence Pauli rotations in the project circuit. The resulting probability/observable derivatives are chained through the classical encoder/readout according to the implemented model. The rule is not a universal derivative of an arbitrary nonlinear scalar loss, nor is the simple two-evaluation identity automatically valid for a parameter reused across multiple gates. Controlled gradient tests establish parity for the documented circuit/objective fixtures only.

#### Why are the two research tracks separated in the proposed paper plan?

The original generative track asks whether simulated conditional generators can select policy outputs under a simulated trade-off. The defensive track asks whether observed benign-channel counts can estimate expected channel QBER. They use different targets, datasets, baselines and evaluation protocols. A combined manuscript risks implying that the Phase 11 statistical result validates the QGAN or that policy feasibility constitutes defense/security. Separate submissions permit each result and limitation to be stated accurately; a software-artifact overview may cross-reference both without conflating evidence.


## Faculty demonstration workflow

### Before the session

Create a Python 3.11+ virtual environment; install root requirements and `frontend/requirements.txt`. Run the integrated demo, `verify`, and the frontend tests once. Start Streamlit on `127.0.0.1` and perform the outstanding manual browser checklist. Avoid running training jobs. Keep the project caveats slide visible.

### 20-minute order

1. **Research question (2 min):** simulated BB84 information/disturbance and whether a hybrid generator can be evaluated reproducibly. Clarify no physical device or advantage claim.
2. **Architecture (2 min):** original framework research, NumPy reimplementation, defensive benchmark, conditional finite-key education, frontend are distinct components.
3. **Quantum mechanics (2 min):** `python -m from_scratch.demo`; point out H/rotations, Born probabilities, density/Kraus trace checks.
4. **BB84 and statistics (2 min):** show benign seeded run and Wilson interval. Explain QBER is observed error fraction.
5. **Classical/hybrid models (3 min):** `python -m from_scratch classical-demo`; `python -m from_scratch quantum-demo`; name two qubits, classical simulator, 14 ordered operations in supported source circuit.
6. **Manual training (2 min):** `python -m from_scratch training-demo`; explain affine operations, loss gradients, parameter-shift on supported rotations, clipping and Adam. The update is disposable synthetic state.
7. **Defensive evidence (3 min):** show Phase 11 JSON-backed result chart. Direct QBER beats the MLP and ridge on test and held-out-condition simulator groups. Do not hide the neural result.
8. **Finite-key (1 min):** run `python -m from_scratch.finite_key_education demo`; say conditional arithmetic only, no security certificate or key.
9. **Frontend and validation (2 min):** navigate pages after browser review. Separate software checks from research claims.
10. **Limitations / questions (1 min):** simulation only, no QKD expert review or advantage, historical lineage gaps.

### Useful commands

```powershell
python -m from_scratch demo --seed 2026 --precision float64
python -m from_scratch verify
python -m unittest frontend.tests.test_frontend_adapters frontend.tests.test_app_smoke -q
Set-Location frontend
python -m streamlit run app.py --server.address 127.0.0.1
```

For short and detailed answers use [Viva questions](FACULTY_GUIDE.md). Cite exact source paths and recorded test fixtures, not demo outputs as study results.


## Faculty demonstration guide

### Setup

Run from the isolated repository root with Python 3.11+ and NumPy installed. For the independent check, use a clean environment with only Python and NumPy. No trained model or frozen dataset is needed for the demos. Every printed value is calculated from a seeded synthetic input; do not quote demo numbers as research results.

### Ordered review sequence

#### 1. Show available commands

```powershell
python -m from_scratch --help
```

This is the package CLI entry point and has no training side effect. It lists integrated, quantum, classical, training, verification and safe checkpoint-inspection commands. Source: `from_scratch/command_line_interface.py`, `from_scratch/__main__.py`.

#### 2. Show gate matrices, state evolution, measurement, density matrices and noise

```powershell
python -m from_scratch.demo
```

The demo constructs and prints I/X/Y/Z/H, RX/RY/RZ at a sample angle, and CNOT matrices; then it calculates BB84 Z/X states, a Bell state, Born probabilities, a reduced density matrix, composed Kraus operators, trace/completeness checks, sequential-vs-composed channel error, and a seeded synthetic BB84 run. The outputs are calculated from the source gate/channel routines. It replaces Qiskit circuit/state/density/noise operations in this production path. Inspect printed matrices and state vectors, probability normalization, trace, channel completeness, comparison residual and protocol counts/QBER. Source: `quantum/gates.py`, `statevector.py`, `density.py`, `channels.py`, `noise_models.py`, `bb84/protocol_simulator.py`, `bb84/eavesdropping_models.py`.

#### 3. Show Wilson uncertainty, feasibility and dataset features

```powershell
python -m from_scratch.demo_phase4
```

This builds one synthetic schema record and computes a 95% Wilson interval for its synthetic `6/50` errors, feasibility/abort status, canonical features, normalization/inverse transform, sample weight and batch shapes. It replaces the corresponding SciPy/statistics and Torch dataset operations for this source contract. Inspect the calculated interval endpoints, the `[budget, noise]` condition and five-element policy. Source: `statistics/confidence_intervals.py`, `statistics/normal_distribution.py`, `dataset/schema.py`, `dataset/normalization.py`, `dataset/sampling.py`, `dataset/batch_iterator.py`.

#### 4. Show classical layers, generator and discriminator

```powershell
python -m from_scratch classical-demo
```

Prints a calculated affine layer, LeakyReLU, LayerNorm, generator intermediates, canonical policy and discriminator logit on a small fixed synthetic vector. It replaces Torch Linear/LayerNorm/activation/dropout/module execution and spectral-normalized discriminator forward code in the manual package. Inspect layer widths, policy mask and raw logit. Source: `models/layers.py`, `models/activations.py`, `models/classical_conditional_generator.py`, `models/conditional_discriminator.py`.

#### 5. Show the exact hybrid two-qubit generator

```powershell
python -m from_scratch quantum-demo
```

Prints encoder values/angles, all 14 ordered gate operations and evolving states, final state, four analytic probabilities, readout intermediates, policy and compatible discriminator logit. It replaces the PennyLane device/QNode/rotation/CNOT/`probs` path and Torch encoder/readout operations. Inspect the q0-then-q1 encoding, two variational layers, probability sum and six-input readout. Source: `models/quantum_input_encoder.py`, `parameterized_quantum_circuit.py`, `hybrid_quantum_generator.py`, `quantum_probability_readout.py`.

#### 6. Show explicit losses, backpropagation, parameter shift and Adam

```powershell
python -m from_scratch training-demo
```

Uses seeded synthetic batches and disposable small models. Shows a hard/soft Gumbel example, cGAN and QGAN forward values, BCE/physical losses, representative manual gradients, a parameter-shift comparison, clipping and Adam moments/parameter values before and after a synthetic update. It replaces Torch autograd/optimizers and PennyLane differentiation only for the supported source architecture and defined straight-through convention. Inspect the displayed derivative comparison, gradient norms, optimizer moments and updated synthetic parameters. Nothing is saved to a research checkpoint. Source: `training/losses.py`, `manual_backpropagation.py`, `gradient_utilities.py`, `parameter_shift_gradients.py`, `adam_optimizer.py`, `synthetic_training_step.py`.

#### 7. Show integrated execution and provenance

```powershell
python -m from_scratch demo --seed 2026 --precision float64
```

Runs the fixed-input synthetic end-to-end composition: state/noise, BB84, Wilson metrics, schema/features, cGAN/QGAN/discriminator and one disposable V5 update. Prints JSON containing configuration, named stream seeds, effective model seeds, shapes, probabilities, losses and update checks. It does not load project training data or checkpoints. Source: `synthetic_demo_pipeline.py`, `reproducibility.py`, `config.py` and the modules above.

#### 8. Verify repeatability and checkpoint integrity

```powershell
python -m from_scratch verify
```

Repeats the same synthetic pipeline and checks exact equality, then writes and reloads a temporary NumPy model/Adam checkpoint, checks parameters and moments, and removes the temporary directory. It replaces no research checkpoint. Inspect the boolean verification fields. Source: `synthetic_demo_pipeline.py`, `checkpoint.py`.

#### 9. Run without frameworks

Create a fresh environment, install only NumPy, then run commands 1–8. For a compact check, `python -m from_scratch demo --seed 2026` and `python -m from_scratch verify` are sufficient; the full Phase 9 validation also runs each existing demo command. Confirm imports of Torch, PennyLane, Qiskit/Aer, SciPy, scikit-learn, JAX and TensorFlow are unavailable in that environment.

If a safe NumPy checkpoint file exists, inspect it with `python -m from_scratch checkpoint-inspect <checkpoint-directory>`. The legacy `.pt` metadata inspector is a separate optional Torch utility under `tools/from_scratch/`, not part of production execution.

### Discussion boundary

The demo is a code/math illustration using synthetic data. The QBER from a demo seed, generated policy, losses and parameter values are not experimental evidence. Numerical parity and limitations belong in [VALIDATION_RESULTS.md](VALIDATION_AND_COMPLIANCE.md) and [LIMITATIONS_AND_REPRODUCIBILITY.md](RESEARCH_AND_REPRODUCIBILITY.md).


## Faculty viva: questions and short answers

#### Why implement the algorithms from scratch?

To make the project's equations, forward passes, gradients and update rules explicit for review, then compare them against the original framework implementation on controlled inputs. The original remains a reference.

#### What does BB84 mean?

It is the four-state quantum key distribution protocol associated with Bennett and Brassard in 1984. Alice encodes bits in either the computational Z basis or the Hadamard-rotated X basis; Bob chooses a basis and later both keep positions where their basis choices match.

#### How are the four signal states prepared?

`|0>` and `|1>` represent Z-basis bits. `H|0>=(|0>+|1>)/sqrt(2)=|+>` and `H|1>=(|0>-|1>)/sqrt(2)=|->` represent X-basis bits. The source implementation creates these statevectors explicitly.

#### How does quantum measurement work here?

For state `psi`, computational-basis outcome `j` has probability `|psi_j|²`. The project sums and validates these probabilities, samples via an injected NumPy RNG, and projects/renormalizes the state after a measurement where needed.

#### What does quantum noise represent?

Noise is a probabilistic quantum channel mapping a density matrix to a new density matrix. This project implements identity, depolarizing, amplitude damping, phase damping, thermal relaxation and generalized amplitude damping with explicit Kraus operators.

#### Why use density matrices?

They represent mixed states and subsystems after discarding information, such as a local subsystem entangled with another system. Pure vectors alone cannot represent those reduced mixed states. Density matrices also support the implemented Kraus channel map.

#### What do Kraus operators do?

They define a completely positive trace-preserving map `E(rho)=sum_i K_i rho K_i†`; trace preservation requires `sum_i K_i†K_i=I`. The implementation checks that condition and applies each matrix product explicitly.

#### How is QBER calculated?

After basis reconciliation and sifting, it is the number of unequal Alice/Bob bits divided by the number of sifted test bits. The project also stores per-basis counts and uses the original abort convention.

#### Why is the Wilson confidence interval used?

It expresses sampling uncertainty around a binomial error rate, including small samples and boundary estimates more reliably than the simple normal/Wald interval. The project keeps the original confidence and feasibility definitions.

#### Why is a GAN used?

In this project the conditional generator maps observable conditions to a policy-shaped output, and the discriminator supplies an adversarial real/fake logit. This describes the implemented methodology; mathematical validation alone does not establish that GAN training improves research performance.

#### What is the difference between the cGAN and QGAN here?

The cGAN transforms latent and condition vectors through classical dense layers. The hybrid QGAN maps them through classical encoders, a two-qubit parameterized statevector circuit and analytic probabilities, then a classical readout. Both produce the same masked policy format.

#### Why does the quantum generator have two qubits?

The existing V4 source architecture fixes `n_qubits=2`, and the checkpoint/readout shape and wire sequence are built for exactly two. The from-scratch implementation preserves that design; it does not claim a new optimality rationale.

#### What do the classical encoders do?

They map the 16-dimensional latent input and 2-dimensional scaled condition separately to two angles each using Linear layers and `pi*tanh`. The conditions are centered/scaled with stored buffers and clipped to `[-4,4]` first.

#### What does the quantum circuit do?

It initializes `|00>`, applies one RY/RX data-encoding pair to each wire, then two trainable layers of RY/RZ rotations per wire and a CNOT from source wire 0 to 1. The CNOT-free variant omits those two entanglers only.

#### How are quantum probabilities calculated?

The simulator applies explicit rotation/CNOT matrices to the four complex amplitudes and then squares their magnitudes. It does not sample the QGAN circuit measurement.

#### What does the discriminator calculate?

It concatenates five policy values with two conditions, applies three spectral-normalized Linear layers of widths 128, 64 and 1, with LeakyReLU and dropout between hidden layers, and returns an un-sigmoided logit.

#### Why spectral normalization?

In this model it parametrizes each discriminator Linear weight as `W/sigma` using power-iteration vectors. This states the actual source operation; no undocumented design rationale is assumed. Its state updates and VJP are tested against the Torch parametrization.

#### How does backpropagation work?

The code propagates cotangents explicitly: Linear uses `dX=G W`, `dW=G^T X`, `db=sum(G)`; activation, LayerNorm, dropout, policy masks and spectral normalization each have corresponding VJPs. These are composed in reverse layer order.

#### Why use parameter shift for the quantum circuit?

Each supported trainable gate is a Pauli rotation with a single occurrence in this circuit. Its probability derivative follows `[f(phi+pi/2)-f(phi-pi/2)]/2`. Classical chain rules then propagate from probability cotangents through readout/encoders. This statement is limited to the supported circuit structure.

#### How does Adam work?

It maintains first and second gradient moments, applies bias correction, then updates each named parameter with the source epsilon and weight-decay convention. The manual update is checked against Torch on six fixed updates.

#### Why is NumPy still used in a from-scratch implementation?

NumPy provides arrays, elementary math, matrix products, reductions and random-number generation. The project implements the higher-level quantum channels, protocol, statistics, layers, objectives, derivatives and optimizer itself rather than calling predefined framework algorithms.

#### How was mathematical correctness checked?

With unit identities, analytic boundary cases, finite differences on smooth functions, Qiskit/Aer/PennyLane/PyTorch parity on fixed inputs, deterministic checkpoint forward comparisons, seeded stochastic tests with prespecified statistical criteria, full test suites and frozen-artifact hashes.

#### Why preserve the original results?

The request was to address implementation transparency without changing methodology or existing evidence. Original datasets, checkpoints, results and the paper therefore remain read-only while the parallel NumPy implementation is reviewed.

#### Were the original models retrained?

No. Only disposable synthetic models are initialized for demonstrations and controlled gradient/update tests.

#### What limitations remain?

The absent QGAN V4 warm-start and selection checkpoint, missing trained no-entanglement checkpoint, and unmapped Torch optimizer states prevent full training-lineage reproduction. The project establishes neither a full historical training trajectory nor independent reproduction of the paper's research performance.


## Faculty Explanation: From-Scratch Mathematical Implementation vs. Original Frameworks

This document explains how the BB84-QGAN research project satisfies the faculty requirement to implement underlying mathematical algorithms explicitly rather than delegating them to high-level library primitives (`torch`, `qiskit`, `qiskit_aer`, `pennylane`, `scipy`, `sklearn`). Side-by-side code excerpts compare the **actual original framework implementation** (`src/`), the **actual current mathematical implementation** (`from_scratch/`), and, where helpful, an **illustrative pure-Python educational alternative** (labeled separately; not part of production code).

---

### 1. Quantum Gates & Statevector Evolution

#### What the Original Code Did (`src/bb84/alice.py`, `src/bb84/bb84_engine_with_eve.py`)
The original code instantiated `qiskit.QuantumCircuit`, called `.x(0)`, `.h(0)`, `UnitaryGate`, and delegated circuit simulation to `qiskit_aer.AerSimulator`.

#### What the Current From-Scratch Code Does (`from_scratch/quantum/gates.py`, `statevector.py`)
Defines explicit complex $2\times 2$ and $4\times 4$ unitary matrices and evolves statevectors directly via bitwise amplitude-pair updates:

```python
## ACTUAL CURRENT IMPLEMENTATION: from_scratch/quantum/statevector.py:79-95
def apply_single_qubit_gate(state: np.ndarray, gate: np.ndarray, wire: int) -> np.ndarray:
    psi = validate_statevector(state)
    n = psi.size.bit_length() - 1
    ...
    u = _unitary(gate, 2)
    bit = 1 << int(wire)
    out = psi.copy()
    for base in range(psi.size):
        if base & bit == 0:
            i0, i1 = base, base | bit
            out[i0] = u[0, 0] * psi[i0] + u[0, 1] * psi[i1]
            out[i1] = u[1, 0] * psi[i0] + u[1, 1] * psi[i1]
    return validate_statevector(out, atol=1e-9)
```

Notice that no giant $2^n \times 2^n$ matrix is built — the code directly updates every computational-basis pair $(|...0_w...\rangle, |...1_w...\rangle)$, matching Qiskit statevectors to `2.80e-17` (single gates) and `2.29e-16` (12 random 10-layer circuits).

---

### 2. Kraus Noise Channels

#### Original Implementation (`src/channel/noise_models.py:48-55, 117-125`)
Used `qiskit.quantum_info.Kraus` and `qiskit_aer.noise` (`depolarizing_error`, `amplitude_damping_error`, `phase_damping_error`, `thermal_relaxation_error`) inside `AerSimulator(noise_model=...)`.

#### Current Mathematical Implementation (`from_scratch/quantum/channels.py:91-122`, `noise_models.py:132-156`)
Constructs explicit Kraus sets (including thermal relaxation as generalized amplitude damping followed by pure dephasing for $T_2 \le 2T_1$), verifies completeness $\sum_i K_i^\dagger K_i = I$, embeds local-qubit Kraus operators bitwise, and evaluates $\mathcal{E}(\rho) = \sum_i K_i \rho K_i^\dagger$:

```python
## ACTUAL CURRENT IMPLEMENTATION: from_scratch/quantum/channels.py:119-122
output = np.zeros_like(density, dtype=np.complex128)
for operator in full_ops:
    output += operator @ density @ operator.conj().T
return output
```

Matched against Qiskit Aer `SuperOp` and density simulators within `8.88e-16` to `2.22e-15`.

---

### 3. Wilson Intervals, Special Functions & Hypothesis Tests

#### Side-by-Side: Normal Quantile & Special Functions

```python
## ACTUAL ORIGINAL IMPLEMENTATION: src/dataset/statistics.py:100-103
try:
    from scipy.special import erfinv
    return float(math.sqrt(2.0) * erfinv(conf_val))
except Exception:
    ...
```

```python
## ACTUAL CURRENT IMPLEMENTATION: from_scratch/statistics/special_functions.py & normal_distribution.py
## 1) special_functions.py:24-37 — 9-term Lanczos log(Gamma(z)) + Euler reflection
## 2) special_functions.py:40-93 — regularized_gamma_q via lower power series / Lentz continued fraction
## 3) special_functions.py:96-106 — erfc(x) = Q(1/2, x^2)
## 4) normal_distribution.py:17-55 — Acklam rational approximation + Newton refinement using erfc & exp
```

Even `math.lgamma` and `math.erfc` were removed in Phase 9. Similarly, `wilcoxon_signed_rank` (`from_scratch/statistics/hypothesis_tests.py:86-120`) replaces `scipy.stats.wilcoxon` with an explicit integer-doubled subset-sum dynamic program for $n \le 50$ and tie-corrected normal tail for $n > 50$, while `student_t_two_sided_pvalue` evaluates $I_{\text{df}/(\text{df}+t^2)}(\text{df}/2, 1/2)$ via a Lentz continued-fraction incomplete beta function (`_beta_fraction`).

---

### 4. Classical cGAN, Spectral Normalization & Manual Backpropagation

#### Side-by-Side: Spectral Normalization & Discriminator Forward

```python
## ACTUAL ORIGINAL IMPLEMENTATION: src/cgan/models.py:289-290
lin = nn.Linear(curr_dim, h_dim)
layers.append(spectral_norm(lin) if use_spectral_norm else lin)
```

```python
## ACTUAL CURRENT IMPLEMENTATION: from_scratch/models/layers.py:95-112
def effective_weight(self, *, training=False):
    matrix = self.weight
    u, v = self.u.copy(), self.v.copy()
    if training:
        for _ in range(self.n_power_iterations):
            u = _unit(matrix @ v, self.eps)
            v = _unit(matrix.T @ u, self.eps)
        self.u, self.v = u, v
    sigma = float(u @ matrix @ v)
    return matrix / sigma
```

```python
## ACTUAL CURRENT BACKPROP: from_scratch/training/gradient_utilities.py:29-34
def spectral_norm_backward(weight, u, v, sigma, effective_weight_gradient):
    w, u, v, g = map(np.asarray, (weight, u, v, effective_weight_gradient))
    return g / sigma - (np.sum(g * w) / (sigma * sigma)) * np.outer(u, v)
```

#### Illustrative Pure-Python Alternative (Not Used in Production)
```python
## ILLUSTRATIVE ONLY: pure-Python matrix-vector product for power iteration
def matvec_pure(M, vec):
    return [sum(M[r][c] * vec[c] for c in range(len(vec))) for r in range(len(M))]
```

---

### 5. Hybrid QGAN Forward Pass & Quantum Parameter-Shift Gradients

#### Side-by-Side: PennyLane QNode vs. Explicit Circuit + Parameter-Shift VJP

```python
## ACTUAL ORIGINAL IMPLEMENTATION: src/qgan/quantum_generator_v4.py:83-122
@qml.qnode(device, interface="torch", diff_method="best")
def circuit(z_angles, condition_angles, weights):
    for wire in range(n_qubits):
        qml.RY(z_angles[wire], wires=wire)
        qml.RX(condition_angles[wire], wires=wire)
    for layer in range(n_layers):
        for wire in range(n_qubits):
            qml.RY(weights[layer, wire, 0], wires=wire)
            qml.RZ(weights[layer, wire, 1], wires=wire)
        qml.CNOT(wires=[0, 1])
    return qml.probs(wires=[0, 1])
```

```python
## ACTUAL CURRENT IMPLEMENTATION: from_scratch/models/parameterized_quantum_circuit.py:26-43
for wire in range(2):
    one("RY", z[wire], wire, RY)
    one("RX", c[wire], wire, RX)
for layer in range(self.n_layers):
    for wire in range(2):
        one("RY", w[layer, wire, 0], wire, RY)
        one("RZ", w[layer, wire, 1], wire, RZ)
    if self.entanglement:
        state = apply_two_qubit_gate(state, CNOT, (1, 0))
p = probabilities(state)
```

```python
## ACTUAL CURRENT GRADIENT: from_scratch/training/parameter_shift_gradients.py:15-25
def scalar(zz, cc, ww):
    return float(np.sum(circuit.run_batch(zz, cc, ww)["probabilities"] * g))
def derivative(zz, cc, ww, where, index):
    plus = [zz.copy(), cc.copy(), ww.copy()]
    minus = [zz.copy(), cc.copy(), ww.copy()]
    plus[where][index] += shift   # shift = pi / 2
    minus[where][index] -= shift
    return 0.5 * (scalar(*plus) - scalar(*minus))
```

In the original project, `loss.backward()` crossed PyTorch's autograd boundary into PennyLane's QNode differentiation engine. In `from_scratch/`, `conditional_quantum_generator_backward` backpropagates manually through the readout MLP (`linear_backward` + `1 - h^2`), calls `parameter_shift_vjp` to obtain exact quantum derivatives (`2.78e-16` parity error vs. PennyLane), and continues through `tanh * pi` into `latent_encoder` and `condition_encoder`.

---

### 6. Adam Optimization & Ridge Regression

- **`AdamOptimizer` (`from_scratch/training/adam_optimizer.py:30-49`):** Manually maintains biased first/second moments $m_t, v_t$, computes $\text{step\_size} = \text{lr}/(1-\beta_1^t)$ and $\text{denom} = \sqrt{v_t}/\sqrt{1-\beta_2^t} + \epsilon$, matching `torch.optim.Adam` to `0.0` across 6 updates (`tol 2e-14`).
- **Ridge Regression (`from_scratch/defensive/baselines.py:20-29`):** Instead of calling `sklearn.linear_model.Ridge` or `np.linalg.solve`, minimizes $\frac{1}{2m}\|Xw+b-y\|_2^2 + \frac{\lambda}{2}\|w\|_2^2$ via explicit full-batch gradient descent (`grad = (xb.T @ residual) / m; grad[:-1] += l2 * w[:-1]`).

---

### 7. Pedagogical Summary for Faculty Defense

- **Why keep NumPy?** NumPy provides contiguous IEEE-754 float32/float64/complex128 array buffers and BLAS `@` without hiding any domain algorithm (no quantum simulator, no autograd, no neural layers, no statistical distribution solvers).
- **What is Pure Python?** Special functions (`special_functions.py`), distributions (`normal_distribution.py`), Wilson intervals (`confidence_intervals.py`), defensive assessment (`defensive_assessment/`), and finite-key TLGR equations (`finite_key_education/`) run strictly in pure Python + `math`.
- **How are Frontend & Original Code Kept Safe?** Streamlit (`frontend/`) only invokes `from_scratch/` adapters and reads frozen artifacts with SHA-256/SHA-1 verification; original `src/`, `checkpoints/`, and `results/` remain untouched.


**Percentiles:** `from_scratch/statistics/quantiles.py:10` sorts the finite sample with Python `sorted()`, locates h=(n-1)q, and linearly interpolates between the lower and upper order statistics. The original calls used NumPy's default linear method for signed errors and bootstrap confidence endpoints. Eight tests compare it with `np.quantile`; that reference call is confined to tests.
