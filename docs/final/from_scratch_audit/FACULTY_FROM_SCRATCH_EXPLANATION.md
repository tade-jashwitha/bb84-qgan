# Faculty Explanation: From-Scratch Mathematical Implementation vs. Original Frameworks

This document explains how the BB84-QGAN research project satisfies the faculty requirement to implement underlying mathematical algorithms explicitly rather than delegating them to high-level library primitives (`torch`, `qiskit`, `qiskit_aer`, `pennylane`, `scipy`, `sklearn`). Side-by-side code excerpts compare the **actual original framework implementation** (`src/`), the **actual current mathematical implementation** (`from_scratch/`), and, where helpful, an **illustrative pure-Python educational alternative** (labeled separately; not part of production code).

---

## 1. Quantum Gates & Statevector Evolution

### What the Original Code Did (`src/bb84/alice.py`, `src/bb84/bb84_engine_with_eve.py`)
The original code instantiated `qiskit.QuantumCircuit`, called `.x(0)`, `.h(0)`, `UnitaryGate`, and delegated circuit simulation to `qiskit_aer.AerSimulator`.

### What the Current From-Scratch Code Does (`from_scratch/quantum/gates.py`, `statevector.py`)
Defines explicit complex $2\times 2$ and $4\times 4$ unitary matrices and evolves statevectors directly via bitwise amplitude-pair updates:

```python
# ACTUAL CURRENT IMPLEMENTATION: from_scratch/quantum/statevector.py:79-95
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

## 2. Kraus Noise Channels

### Original Implementation (`src/channel/noise_models.py:48-55, 117-125`)
Used `qiskit.quantum_info.Kraus` and `qiskit_aer.noise` (`depolarizing_error`, `amplitude_damping_error`, `phase_damping_error`, `thermal_relaxation_error`) inside `AerSimulator(noise_model=...)`.

### Current Mathematical Implementation (`from_scratch/quantum/channels.py:91-122`, `noise_models.py:132-156`)
Constructs explicit Kraus sets (including thermal relaxation as generalized amplitude damping followed by pure dephasing for $T_2 \le 2T_1$), verifies completeness $\sum_i K_i^\dagger K_i = I$, embeds local-qubit Kraus operators bitwise, and evaluates $\mathcal{E}(\rho) = \sum_i K_i \rho K_i^\dagger$:

```python
# ACTUAL CURRENT IMPLEMENTATION: from_scratch/quantum/channels.py:119-122
output = np.zeros_like(density, dtype=np.complex128)
for operator in full_ops:
    output += operator @ density @ operator.conj().T
return output
```

Matched against Qiskit Aer `SuperOp` and density simulators within `8.88e-16` to `2.22e-15`.

---

## 3. Wilson Intervals, Special Functions & Hypothesis Tests

### Side-by-Side: Normal Quantile & Special Functions

```python
# ACTUAL ORIGINAL IMPLEMENTATION: src/dataset/statistics.py:100-103
try:
    from scipy.special import erfinv
    return float(math.sqrt(2.0) * erfinv(conf_val))
except Exception:
    ...
```

```python
# ACTUAL CURRENT IMPLEMENTATION: from_scratch/statistics/special.py & distributions.py
# 1) special.py:24-37 — 9-term Lanczos log(Gamma(z)) + Euler reflection
# 2) special.py:40-93 — regularized_gamma_q via lower power series / Lentz continued fraction
# 3) special.py:96-106 — erfc(x) = Q(1/2, x^2)
# 4) distributions.py:17-55 — Acklam rational approximation + Newton refinement using erfc & exp
```

Even `math.lgamma` and `math.erfc` were removed in Phase 9. Similarly, `wilcoxon_signed_rank` (`from_scratch/statistics/hypothesis_tests.py:86-120`) replaces `scipy.stats.wilcoxon` with an explicit integer-doubled subset-sum dynamic program for $n \le 50$ and tie-corrected normal tail for $n > 50$, while `student_t_two_sided_pvalue` evaluates $I_{\text{df}/(\text{df}+t^2)}(\text{df}/2, 1/2)$ via a Lentz continued-fraction incomplete beta function (`_beta_fraction`).

---

## 4. Classical cGAN, Spectral Normalization & Manual Backpropagation

### Side-by-Side: Spectral Normalization & Discriminator Forward

```python
# ACTUAL ORIGINAL IMPLEMENTATION: src/cgan/models.py:289-290
lin = nn.Linear(curr_dim, h_dim)
layers.append(spectral_norm(lin) if use_spectral_norm else lin)
```

```python
# ACTUAL CURRENT IMPLEMENTATION: from_scratch/models/layers.py:95-112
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
# ACTUAL CURRENT BACKPROP: from_scratch/training/gradient_utils.py:29-34
def spectral_norm_backward(weight, u, v, sigma, effective_weight_gradient):
    w, u, v, g = map(np.asarray, (weight, u, v, effective_weight_gradient))
    return g / sigma - (np.sum(g * w) / (sigma * sigma)) * np.outer(u, v)
```

### Illustrative Pure-Python Alternative (Not Used in Production)
```python
# ILLUSTRATIVE ONLY: pure-Python matrix-vector product for power iteration
def matvec_pure(M, vec):
    return [sum(M[r][c] * vec[c] for c in range(len(vec))) for r in range(len(M))]
```

---

## 5. Hybrid QGAN Forward Pass & Quantum Parameter-Shift Gradients

### Side-by-Side: PennyLane QNode vs. Explicit Circuit + Parameter-Shift VJP

```python
# ACTUAL ORIGINAL IMPLEMENTATION: src/qgan/quantum_generator_v4.py:83-122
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
# ACTUAL CURRENT IMPLEMENTATION: from_scratch/models/quantum_circuit.py:26-43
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
# ACTUAL CURRENT GRADIENT: from_scratch/training/quantum_gradients.py:15-25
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

## 6. Adam Optimization & Ridge Regression

- **`AdamOptimizer` (`from_scratch/training/optimizers.py:30-49`):** Manually maintains biased first/second moments $m_t, v_t$, computes $\text{step\_size} = \text{lr}/(1-\beta_1^t)$ and $\text{denom} = \sqrt{v_t}/\sqrt{1-\beta_2^t} + \epsilon$, matching `torch.optim.Adam` to `0.0` across 6 updates (`tol 2e-14`).
- **Ridge Regression (`from_scratch/defensive/baselines.py:20-29`):** Instead of calling `sklearn.linear_model.Ridge` or `np.linalg.solve`, minimizes $\frac{1}{2m}\|Xw+b-y\|_2^2 + \frac{\lambda}{2}\|w\|_2^2$ via explicit full-batch gradient descent (`grad = (xb.T @ residual) / m; grad[:-1] += l2 * w[:-1]`).

---

## 7. Pedagogical Summary for Faculty Defense

- **Why keep NumPy?** NumPy provides contiguous IEEE-754 float32/float64/complex128 array buffers and BLAS `@` without hiding any domain algorithm (no quantum simulator, no autograd, no neural layers, no statistical distribution solvers).
- **What is Pure Python?** Special functions (`special.py`), distributions (`distributions.py`), Wilson intervals (`confidence.py`), defensive assessment (`defensive_assessment/`), and finite-key TLGR equations (`finite_key_education/`) run strictly in pure Python + `math`.
- **How are Frontend & Original Code Kept Safe?** Streamlit (`frontend/`) only invokes `from_scratch/` adapters and reads frozen artifacts with SHA-256/SHA-1 verification; original `src/`, `checkpoints/`, and `results/` remain untouched.


**Percentiles:** `from_scratch/statistics/quantiles.py:10` sorts the finite sample with Python `sorted()`, locates h=(n-1)q, and linearly interpolates between the lower and upper order statistics. The original calls used NumPy's default linear method for signed errors and bootstrap confidence endpoints. Eight tests compare it with `np.quantile`; that reference call is confined to tests.
