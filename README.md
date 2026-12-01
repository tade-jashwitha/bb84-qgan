# Adaptive Hybrid Quantum–Classical GAN for Eavesdropping Policy Optimization in Simulated BB84 QKD

> **Research context:** This repository preserves two distinct tracks: the original framework-based research implementation (`src/`) and the later framework-independent mathematical reimplementation (`from_scratch/`). Both simulate quantum behavior on classical hardware. No real quantum network or physical hardware is operated. NumPy remains an elementary numerical dependency in the from-scratch track. Neither quantum advantage nor certified QKD security has been established.

> Start with the [repository map and source reading order](#5-repository-structure) to navigate the implementations.

---

## Quick Start

```powershell
# 1. Clone and enter the repository
git clone https://github.com/tade-jashwitha/bb84-qgan.git
cd bb84-qgan

# 2. Create a Python 3.11 virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 3. Faculty demo — inspect verified 160-run research results (no simulation required)
python demo.py --saved

# 4. Run the complete regression suites (408 unique tests)
python -m unittest discover -s tests -p "test_*.py"
python -m unittest discover -s tests/from_scratch -p "test_*.py" -q
python -m unittest frontend.tests.test_frontend_adapters frontend.tests.test_app_smoke -q
```

> **Note:** `python demo.py --saved` reads saved CSV/JSON outputs directly and does **not** run any new simulation. `python demo.py --live` loads the two frozen checkpoints and simulates one paired BB84 trial.

---

## Table of Contents

1. [Research Overview](#1-research-overview)
2. [Research Objectives](#2-research-objectives)
3. [Background — BB84 and Eavesdropping](#3-background--bb84-and-eavesdropping)
4. [System Architecture](#4-system-architecture)
5. [Repository Structure](#5-repository-structure)
6. [Installation and Setup](#6-installation-and-setup)
7. [Faculty Demonstration](#7-faculty-demonstration)
8. [Training and Evaluation Scripts](#8-training-and-evaluation-scripts)
9. [Experimental Results](#9-experimental-results)
10. [Statistical Validation](#10-statistical-validation)
11. [Ablation Studies](#11-ablation-studies)
12. [Computational Performance](#12-computational-performance)
13. [Testing](#13-testing)
14. [Reproducibility](#14-reproducibility)
15. [Research Paper and Citation](#15-research-paper-and-citation)
16. [Limitations and Responsible Research Use](#16-limitations-and-responsible-research-use)
17. [License](#17-license)

---

## 1. Research Overview

Quantum Key Distribution (QKD) protocols such as BB84 provide information-theoretic security guarantees rooted in the Heisenberg uncertainty principle and the no-cloning theorem. Physical QKD links, however, operate over noisy channels (optical fiber, free-space, etc.) that introduce a background Quantum Bit Error Rate (QBER) from environmental perturbations. A sophisticated eavesdropper (Eve) can exploit this noise floor to hide disturbance caused by an intercept-and-resend or entangling-probe attack beneath the legitimate channel noise, potentially extracting partial key information while evading statistical detection by Alice and Bob.

This project investigates whether **conditional generative adversarial networks** can learn adaptive eavesdropping policies that remain below Alice-and-Bob's QBER detection threshold while maximizing Eve's estimated information gain. We build a high-fidelity BB84 simulation engine with realistic NISQ (Noisy Intermediate-Scale Quantum) noise channels, train a **classical conditional GAN (cGAN)** baseline, implement a **hybrid quantum–classical GAN (QGAN)** using a 2-qubit Parameterized Quantum Circuit (PQC) generator via PennyLane, and compare both against classical search baselines in a held-out evaluation study.

**This is a simulated, controlled research environment.** Neither model is a deployable eavesdropping tool. The available evidence does not establish quantum advantage, external physical generalization, or QKD security certification. The Phase 11 benign-channel estimation benchmark is a separate task; its transparent direct-QBER baseline outperformed the tested learned estimators. See the Phase 16 evidence inventory and scientific limitations before interpreting results.

The repository also contains a separate framework-independent mathematical reimplementation in Python and NumPy. It implements quantum states and gates with a simulator running on classical hardware; NumPy remains an elementary numerical dependency. This track is distinct from the original PennyLane/Qiskit research implementation and from the later defensive research extensions. The frontend is an 11-page Streamlit application. No quantum advantage or certified QKD security is claimed.

---

## 2. Research Objectives

| # | Objective |
|---|-----------|
| 1 | Construct a statevector-level BB84 simulator with Alice state prep, NISQ noise, Eve interception, and Bob measurement under authenticated basis sifting |
| 2 | Model four parameterized physical noise channels: depolarizing, amplitude damping, phase damping, and thermal relaxation (T₁/T₂) |
| 3 | Model physical eavesdropping strategies: Probabilistic Intercept-Resend (PIR), the legacy Fuchs-Peres-Brandt (FPB) probe, and the active ControlledRotationProbe (carrier-controlled ancilla rotation) for empirical evaluation |
| 4 | Generate a 1,152-record offline policy dataset across a 24-condition environmental matrix and 16-attack lattice under Wilson-score feasibility constraints |
| 5 | Train a classical conditional GAN with Gumbel-Softmax policy relaxation and Pareto checkpoint selection |
| 6 | Train a hybrid quantum–classical GAN using a 2-qubit, 2-layer PQC generator (PennyLane/PyTorch) under a physical disturbance-information objective |
| 7 | Execute a held-out comparative benchmark across eight channel conditions × 10 paired trials per model |
| 8 | Conduct a five-variant ablation study to quantify the contribution of entanglement, feasibility penalty, and information reward |
| 9 | Establish empirical limitations of the classical cGAN as design criteria for future quantum generator improvements |

---

## 3. Background — BB84 and Eavesdropping

### BB84 Protocol Summary

BB84 (Bennett & Brassard 1984) is the foundational prepare-and-measure QKD protocol. Alice encodes random key bits in conjugate bases (rectilinear Z and diagonal X). Bob measures incoming pulses independently in randomly chosen bases. After transmission, Alice and Bob publicly announce and compare their basis selections over an authenticated classical channel (sifting) and discard mismatched events, retaining only the sifted key. Under uniform independent basis selection, the expected sifting efficiency is 50%. Any eavesdropping intervention that collapses quantum superposition introduces detectable errors into the sifted key. Alice and Bob estimate the Quantum Bit Error Rate (QBER) and abort if it exceeds the protocol tolerance threshold.

### Eavesdropping Attacks Modelled

#### 1. Probabilistic Intercept-Resend (PIR)
Eve intercepts each carrier pulse with probability $\alpha \in [0, 1]$, measures the state in a basis chosen with Z-bias $\beta = P(\text{Eve chooses } Z) \in [0, 1]$, and re-emits a replacement BB84 state prepared according to her measurement outcome. Non-intercepted pulses transit unaltered.
- **Theoretical QBER contribution:** $QBER = \frac{\alpha}{4}$ under symmetric key sifting (for any $\beta$ when Alice/Bob select bases uniformly).
- **Full-record ideal information reference:** $I_{\text{ideal}}(\alpha) = \frac{\alpha}{2}$ bits/sifted bit for symmetric BB84 under uniform basis selection ($\beta = 0.5$). When Eve retains her complete categorical observation tuple $(\text{intercepted}, \text{eve\_basis}, \text{eve\_bit})$, she achieves full mutual information (1.0 bit) on the $\alpha / 2$ fraction of sifted signals where she intercepted and matched Alice/Bob's basis, and 0.0 bit elsewhere.
- **Legacy unconditioned proxy:** The expression $I(\alpha) = 1 - h_2(0.5 - 0.25\alpha)$ is a degraded proxy representing the mutual information of an unconditioned binary symmetric channel if Eve discards her basis and intercept flags and produces a single hard bit guess. In the active evaluation pipeline, Eve's full observation tuple is retained and evaluated.

#### 2. Active Evaluation Attack: Controlled-Rotation Probe (`ControlledRotationProbe`)
The active physical probe used in the primary final evaluation (`src/bb84/controlled_rotation_probe.py`) is a two-qubit, Z-basis information-bearing probe using a carrier-controlled ancilla rotation. Carrier qubit $q_0$ couples with Eve's probe ancilla $q_1$ via unitary $U_{\text{CR}}(\theta)$:

$$U_{\text{CR}}(\theta) = \begin{pmatrix} 1 & 0 & 0 & 0 \\ 0 & \cos\theta & 0 & -\sin\theta \\ 0 & 0 & 1 & 0 \\ 0 & \sin\theta & 0 & \cos\theta \end{pmatrix}$$

expressed in Qiskit register basis ordering $|\text{ancilla}, \text{carrier}\rangle = |q_1, q_0\rangle$.
- **Analytical BB84 disturbance:** Across uniform BB84 bases ($P(Z)=P(X)=0.5$), the mean matched-basis disturbance is:
  $$D(\theta) = \frac{1 - \cos(\theta)}{4}$$
  (with $D_Z(\theta) = 0$ on Z-basis pulses and $D_X(\theta) = \frac{1 - \cos\theta}{2}$ on X-basis pulses).
- **Analytical Helstrom information reference:**
  $$I(\theta) = 0.5 \times \left[1 - h_2\left(\frac{1 - \sin(\theta)}{2}\right)\right]$$
  bits/sifted bit, where $h_2(p) = -p \log_2(p) - (1-p) \log_2(1-p)$ is the binary entropy. The factor of $0.5$ accounts for the fact that optimal Helstrom measurement on the retained ancilla discriminates Z-basis states with error probability $p_e = \frac{1 - \sin\theta}{2}$, while yielding zero information on X-basis pulses.
- **Physical simulation measurement:** In the simulation engine (`bb84_engine_with_eve.py`), Eve retains the ancilla and performs projective measurement in the Helstrom basis, producing simulated measurement bits $e \in \{0, 1\}$.
- **Important distinction:** This is **not** an optimal Fuchs-Peres-Brandt attack.

#### 3. Legacy Fuchs-Peres-Brandt (FPB) Unitary Probe (`FuchsPeresBrandtProbe`)
Implemented in `src/bb84/attacks.py` as an earlier exploratory model:
- Carrier qubit couples with Eve's probe ancilla via entangling unitary $U_E(\theta_E)$ with carrier disturbance $D(\theta_E) = \sin^2(\theta_E)$ across all BB84 states.
- Analytical information proxy: $I(\theta_E) = 1 - h_2\left(\frac{1 + \sin(2\theta_E)}{2}\right)$ (derived from theoretical 4-state symmetric FPB probe analyses).
- **Separation of probe models:** The legacy FPB probe and its analytical proxy are distinct and separate from the active controlled-rotation attack. In the 2-qubit circuit model of `FuchsPeresBrandtProbe`, Eve's ancilla reduced density matrix is identical across all four BB84 states, yielding zero empirically accessible information to Eve upon projective measurement. To evaluate an attack with physically simulated, information-bearing ancilla outcomes, `ControlledRotationProbe` was implemented and used as the active probe in the final comparative benchmark.

### Wilson-Score QBER Feasibility

Each simulated attack is evaluated against the channel's QBER budget using a 95% Wilson score upper confidence bound on the sifted bit error rate. Attacks where the Wilson UCB exceeds the environmental budget are classified as `Infeasible` (detectable). Attacks where the confidence interval straddles the threshold are classified as `Indeterminate`. Only `Feasible` attacks pass undetected within the protocol's noise budget.

---

## 4. System Architecture

### End-to-End Pipeline

```mermaid
flowchart TD
    A["Channel Conditions\n(q_budget, γ_noise_hat, p_depol)"] --> B["Policy Generator\n(cGAN or QGAN)"]
    B --> C["Attack Policy\n[family, α, β, θ]"]
    C --> D["BB84 Engine\n(Alice → NISQ Channel → Eve → Bob)"]
    D --> E["Sifted Key\nQBER, n_sifted"]
    E --> F["Wilson-Score\nFeasibility Test"]
    D --> G["Simulated Eve Observations\n(PIR Records / Helstrom Probe Bits)"]
    G --> H["Empirical Plug-in CMI\nI_hat(A; E | B_pub)"]
    F --> I["Evaluation Record\n(CSV / JSON)"]
    H --> I
```

In this pipeline, the information metric is not evaluated via an analytical formula; rather, the simulation engine gathers simulated Eve observations (categorical intercept/basis/bit tuples for PIR, and Helstrom ancilla measurement outcomes for ControlledRotationProbe) and calculates the **empirical plug-in conditional mutual information** $\hat{I}(A; E \mid B_{\text{pub}})$ on the sifted key.

### Classical cGAN Architecture

The conditional generator maps latent noise $z \in \mathbb{R}^{16}$ and channel condition $c \in \mathbb{R}^2$ to a 5-dimensional masked policy vector:

```
G: ℝ¹⁶ × ℝ² → ℝ⁵

Policy vector:  [w_PIR, w_Probe, w_PIR·α, w_PIR·β, w_Probe·θ_norm]

Hidden layers:  [256, 128, 64]  (ReLU activations)
Family head:    Gumbel-Softmax (τ annealed 1.0 → 0.2)
Parameter heads: Sigmoid-bounded α, β ∈ [0,1]; θ_norm ∈ [0,1]
```

The spectral-normalized conditional discriminator $D$ takes $(\text{policy}, \text{condition}) \to \text{feasibility logit}$. Training uses non-saturating minimax with `BCEWithLogitsLoss` and alternating Adam optimization.

**Selected checkpoint:** `cgan_v5_matched_epoch_010.pt` (Epoch 10, 20,101 total parameters)

### Hybrid QGAN Architecture

```mermaid
flowchart LR
    Z["Latent z ∈ ℝ¹⁶"] --> LE["Linear Encoder\n16 → 2"]
    C["Condition c ∈ ℝ²"] --> CE["Linear Encoder\n2 → 2"]
    LE --> QC["2-Qubit PQC\nRY·RX encoding\n2 layers (RY, RZ, CNOT)"]
    CE --> QC
    QC --> PR["Prob Readout\n4 expectation values"]
    PR --> RO["Readout MLP\n6→32→5 (Tanh)"]
    C --> RO
    RO --> P["Policy ℝ⁵"]
```

- **Quantum backend:** PennyLane `default.qubit` (classically simulated)
- **Circuit:** 2 qubits, 2 variational layers, RY+RX encoding, CNOT entanglement
- **Total parameters:** 437 (8 quantum + 429 classical readout)
- **Selected checkpoint:** `qgan_v5_epoch_008.pt` (Epoch 8)
- **Training objective:** Physical disturbance-information objective with Wilson feasibility penalty

### NISQ Noise Channels

| Channel | Parameter | QBER Formula |
|---------|-----------|--------------|
| Depolarizing | p_depol | QBER = p/2 |
| Amplitude Damping | γ | QBER_X = (1 − √(1−γ)) / 2 |
| Phase Damping | λ | QBER_X = (1 − √(1−λ)) / 2 |
| Thermal Relaxation | T₁, T₂, t | QBER_Z = (1 − e^(−t/T₁)) / 2 |

---

## 5. Repository Structure

The repository has two implementation tracks. **`from_scratch/` is the primary mathematical implementation** using Python and NumPy; its quantum simulator runs on classical hardware. **`src/` preserves the original framework-based research implementation**. The frontend calls existing from-scratch modules through adapters and does not duplicate their algorithms.

```text
from_scratch/   Python/NumPy mathematical implementation
src/            Original framework-based research implementation
frontend/       11-page Streamlit interface and read-only adapters
experiments/    Research training, evaluation, and benchmark entry points
tests/          Original, from-scratch, and frontend regression suites
checkpoints/    Two frozen trained checkpoints
results/        Frozen datasets, benchmark outputs, and Phase 11 evidence
docs/
  PROJECT_ARCHITECTURE.md
  MATHEMATICAL_REFERENCE.md
  RESEARCH_AND_REPRODUCIBILITY.md
  VALIDATION_AND_COMPLIANCE.md
  DEFENSIVE_ASSESSMENT.md
  FINITE_KEY_EDUCATION.md
  FACULTY_GUIDE.md
  GETTING_STARTED.md
  LITERATURE_REVIEW.md
  DEVELOPMENT_HISTORY.md
tools/          Research utilities
                The unpublished manuscript and publication figures are excluded
README.md       Project guide and research summary
requirements.txt       Original research/reference dependencies
frontend/requirements.txt  Frontend-only dependencies
```

No source, dataset, checkpoint, or result files were relocated. Frozen artifact paths remain stable for reproducibility.

### Important implementation files

| Responsibility | From-scratch implementation |
|---|---|
| Linear algebra and probabilities | [`linear_algebra.py`](from_scratch/math/linear_algebra.py), [`probability.py`](from_scratch/math/probability.py) |
| Quantum gate matrices | [`gates.py`](from_scratch/quantum/gates.py) |
| Statevector evolution and density matrices | [`statevector.py`](from_scratch/quantum/statevector.py), [`density.py`](from_scratch/quantum/density.py) |
| Quantum noise channels | [`channels.py`](from_scratch/quantum/channels.py), [`noise_models.py`](from_scratch/quantum/noise_models.py) |
| BB84 state preparation, measurement, modeled eavesdropping, protocol and sifting | [`state_preparation.py`](from_scratch/bb84/state_preparation.py), [`measurement.py`](from_scratch/bb84/measurement.py), [`eavesdropping_models.py`](from_scratch/bb84/eavesdropping_models.py), [`protocol_simulator.py`](from_scratch/bb84/protocol_simulator.py) |
| BB84 and statistical metrics | [`protocol_metrics.py`](from_scratch/bb84/protocol_metrics.py), [`confidence_intervals.py`](from_scratch/statistics/confidence_intervals.py), [`hypothesis_tests.py`](from_scratch/statistics/hypothesis_tests.py), [`quantiles.py`](from_scratch/statistics/quantiles.py) |
| Dataset schema and processing | [`schema.py`](from_scratch/dataset/schema.py), [`sampling.py`](from_scratch/dataset/sampling.py), [`partitioning.py`](from_scratch/dataset/partitioning.py), [`normalization.py`](from_scratch/dataset/normalization.py), [`loader.py`](from_scratch/dataset/loader.py) |
| Classical generator and discriminator | [`classical_conditional_generator.py`](from_scratch/models/classical_conditional_generator.py), [`conditional_discriminator.py`](from_scratch/models/conditional_discriminator.py), [`layers.py`](from_scratch/models/layers.py) |
| Quantum encoder, circuit, and readout | [`quantum_input_encoder.py`](from_scratch/models/quantum_input_encoder.py), [`parameterized_quantum_circuit.py`](from_scratch/models/parameterized_quantum_circuit.py), [`quantum_probability_readout.py`](from_scratch/models/quantum_probability_readout.py), [`hybrid_quantum_generator.py`](from_scratch/models/hybrid_quantum_generator.py) |
| Losses, manual gradients, parameter shift, and Adam | [`losses.py`](from_scratch/training/losses.py), [`manual_backpropagation.py`](from_scratch/training/manual_backpropagation.py), [`parameter_shift_gradients.py`](from_scratch/training/parameter_shift_gradients.py), [`adam_optimizer.py`](from_scratch/training/adam_optimizer.py), [`synthetic_training_step.py`](from_scratch/training/synthetic_training_step.py) |
| End-to-end mathematical pipeline | [`synthetic_demo_pipeline.py`](from_scratch/synthetic_demo_pipeline.py), [`config.py`](from_scratch/config.py), [`command_line_interface.py`](from_scratch/command_line_interface.py) |
| Original implementation | [`src/`](src/) - BB84, noise, classical GAN, QGAN, dataset, and evaluation packages |
| Frontend | [`frontend/app.py`](frontend/app.py), [`frontend/adapters/core.py`](frontend/adapters/core.py), [`frontend/pages/`](frontend/pages/) |

### Suggested source-code reading order

1. Start with [`linear_algebra.py`](from_scratch/math/linear_algebra.py) and [`probability.py`](from_scratch/math/probability.py), then read the quantum primitives: [`gates.py`](from_scratch/quantum/gates.py), [`statevector.py`](from_scratch/quantum/statevector.py), [`density.py`](from_scratch/quantum/density.py), and [`channels.py`](from_scratch/quantum/channels.py).
2. Follow a BB84 round through [`state_preparation.py`](from_scratch/bb84/state_preparation.py), [`measurement.py`](from_scratch/bb84/measurement.py), [`eavesdropping_models.py`](from_scratch/bb84/eavesdropping_models.py), and [`protocol_simulator.py`](from_scratch/bb84/protocol_simulator.py); inspect [`protocol_metrics.py`](from_scratch/bb84/protocol_metrics.py) for protocol statistics.
3. Read dataset preparation in [`schema.py`](from_scratch/dataset/schema.py), [`partitioning.py`](from_scratch/dataset/partitioning.py), and [`loader.py`](from_scratch/dataset/loader.py), then the confidence/statistics modules.
4. Follow the classical GAN through [`layers.py`](from_scratch/models/layers.py), [`classical_conditional_generator.py`](from_scratch/models/classical_conditional_generator.py), and [`conditional_discriminator.py`](from_scratch/models/conditional_discriminator.py).
5. Follow the hybrid generator through [`quantum_input_encoder.py`](from_scratch/models/quantum_input_encoder.py), [`parameterized_quantum_circuit.py`](from_scratch/models/parameterized_quantum_circuit.py), [`quantum_probability_readout.py`](from_scratch/models/quantum_probability_readout.py), and [`hybrid_quantum_generator.py`](from_scratch/models/hybrid_quantum_generator.py).
6. See how training connects the models in [`losses.py`](from_scratch/training/losses.py), [`manual_backpropagation.py`](from_scratch/training/manual_backpropagation.py), [`parameter_shift_gradients.py`](from_scratch/training/parameter_shift_gradients.py), [`adam_optimizer.py`](from_scratch/training/adam_optimizer.py), [`synthetic_training_step.py`](from_scratch/training/synthetic_training_step.py), and finally [`synthetic_demo_pipeline.py`](from_scratch/synthetic_demo_pipeline.py).
7. Read [`from_scratch/defensive/`](from_scratch/defensive/), [`from_scratch/defensive_assessment/`](from_scratch/defensive_assessment/), and [`from_scratch/finite_key_education/`](from_scratch/finite_key_education/) as separate research/educational extensions.

The BB84 engine produces protocol observations; dataset modules validate, partition, and load records; model modules map conditions and latent inputs to policies; the training modules calculate losses and updates; and `synthetic_demo_pipeline.py` connects these components. The frontend presents selected existing functions and artifacts through fixed adapters.

### Install and run the mathematical implementation

From the repository root, install NumPy for the framework-independent package:

```powershell
python -m pip install numpy
python -m from_scratch --help
python -m from_scratch demo --seed 2026 --precision float64
```

The original research scripts use the dependencies in [`requirements.txt`](requirements.txt). The frontend uses its separate [`requirements.txt`](frontend/requirements.txt):

```powershell
python -m pip install -r frontend/requirements.txt
python -m streamlit run frontend/app.py --server.address 127.0.0.1
```

### Tests and documentation

Run the three existing regression groups from the repository root:

```powershell
python -m unittest discover -s tests -p 'test_*.py' -q
python -m unittest discover -s tests/from_scratch -p 'test_*.py' -q
python -m unittest frontend.tests.test_frontend_adapters frontend.tests.test_app_smoke -q
```

These suites contain 217 original tests, 183 from-scratch tests (including the 8 quantile tests), and 8 frontend tests: **408 unique tests**. See the [validation and compliance reference](docs/VALIDATION_AND_COMPLIANCE.md), [mathematical reference and formula map](docs/MATHEMATICAL_REFERENCE.md), [installation and execution guide](docs/GETTING_STARTED.md), and [research evidence and limitations](docs/RESEARCH_AND_REPRODUCIBILITY.md).

---

## 6. Installation and Setup

### Prerequisites

| Requirement | Verified version |
|-------------|-----------------|
| Python | 3.11.9 (Windows) |
| PyTorch | 2.15.0 (CPU) |
| Qiskit | 2.6.2 |
| Qiskit Aer | 0.18.2 |
| PennyLane | 0.45.1 |
| PennyLane-Lightning | 0.45.0 |
| NumPy | 2.4.6 |
| SciPy | 1.17.1 |
| Matplotlib | 3.11.2 |

The verified execution environment is **Python 3.11.9 on Windows 10/11**.

### Setup Steps

```powershell
# 1. Clone repository
git clone https://github.com/tade-jashwitha/bb84-qgan.git
cd bb84-qgan

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\activate      # Windows PowerShell
# source .venv/bin/activate   # Linux / macOS

# 3. Install pinned dependencies
pip install -r requirements.txt
```

CUDA-enabled PyTorch is **not required**; all experiments were conducted on CPU.

---

## 7. Faculty Demonstration

The `demo.py` script provides two operating modes:

### Saved-Results Mode (Recommended for Faculty Review)

```powershell
python demo.py --saved
```

Reads the previously completed 160-run research CSV files directly. **No simulation is performed. No checkpoint is loaded.** Only the standard library and `csv` / `json` modules are used.

This mode displays:
- Per-model mean raw Eve CMI, bias-adjusted CMI, mean test QBER, and Wilson-feasible trial counts.
- Condition breakdown (10 trials per model for a selected condition).
- Aggregate QGAN vs. CGAN bias-adjusted CMI difference and relative improvement.

You can optionally select a specific condition:

```powershell
python demo.py --saved --condition FINAL03
```

Valid conditions: `FINAL01` through `FINAL08`.

### Live Simulation Mode

```powershell
python demo.py --live
python demo.py --live --condition FINAL02 --trial 3 --signals 2000
```

Loads the two frozen checkpoints (`cgan_v5_matched_epoch_010.pt`, `qgan_v5_epoch_008.pt`) and runs **one paired BB84 trial** (not 160). This mode requires the full dependency stack (PyTorch, Qiskit, PennyLane).

**Mandatory paths:**
- `checkpoints/cgan_v5_matched_run1/cgan_v5_matched_epoch_010.pt`
- `checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt`
- `results/final_bb84_evaluation_plan.json`

> **Important:** Live mode reports **raw plug-in CMI** for the single trial, which is subject to finite-sample variance. Use `--saved` for the complete 160-run evidence with permutation bias adjustment.

---

## 8. Training and Evaluation Scripts

> **For evaluation and review**, retraining is not required; frozen checkpoints and completed results are included. The scripts below are documented for inspection.

### BB84 Simulation Verification
```powershell
python experiments/run_bb84_simulation.py
```
Verifies end-to-end BB84 protocol mechanics.

### Classical cGAN Training
```powershell
python experiments/train_cgan_v5_matched.py
```
Trains the classical cGAN using the V5 physical-objective protocol. Saves checkpoints under `checkpoints/cgan_v5_matched_run<N>/`.

### Hybrid QGAN Training
```powershell
python experiments/train_qgan_v5_physical.py
```
Trains the 2-qubit PQC QGAN under the physical disturbance-information objective. Saves checkpoints under `checkpoints/qgan_v5_physical_run<N>/`.

### Five-Model Ablation Training
```powershell
python experiments/train_qgan_ablation.py
```
Trains the five ablation variants.

### Four-Method Baseline Benchmark
```powershell
python experiments/benchmark_baselines.py
```
Compares cGAN against Uniform Random, Grid-Search, and Analytical Probe baselines on held-out conditions using a two-stage protocol (K=16 candidate selection + 10 confirmation trials).

### Outstanding Reproducibility Requirement: 160-Run Benchmark Script
> [!IMPORTANT]
> The repository currently lacks a single, turnkey, standalone reproduction script to regenerate the full 160-run evaluation dataset (`final_bb84_cgan_vs_qgan.csv` and `final_bb84_cmi_permutation_audit.csv`) across `FINAL01`–`FINAL08` from scratch. The saved results are verified and inspectable via `demo.py --saved`, and single trials can be run via `demo.py --live`, but the automated end-to-end 160-run re-execution script is an outstanding reproducibility deliverable. See [Section 14 (Reproducibility)](#14-reproducibility) for details.

---

## 9. Experimental Results

### Design

| Parameter | Value |
|-----------|-------|
| Channel conditions | 8 held-out conditions (FINAL01–FINAL08) |
| Trials per condition | 10 |
| Signals per trial | 2,000 BB84 pulses |
| Total simulator evaluations | 160 (80 per model) |
| Selection rule | Both models fixed before evaluation |
| Information metric | Empirical plug-in CMI (basis-conditioned) |
| Bias correction | Within-public-basis permutation null (100 permutations) |

### Primary Results

| Metric | Classical cGAN (E10) | Hybrid QGAN (E8) |
|--------|---------------------:|------------------:|
| Raw mean Eve CMI (bits/sifted bit) | 0.044465 | 0.066893 |
| Bias-adjusted mean CMI | 0.043020 | 0.065265 |
| Mean test QBER | 3.16% | 4.02% |
| Wilson-feasible trials | 80 / 80 | 78 / 80 |
| Wilson-infeasible trials | 0 | 2 |

> These figures are verified directly from `results/final_bb84_cgan_vs_qgan.csv` and `results/final_bb84_cmi_permutation_summary.json`.

### Paired Comparison

| Statistic | Value |
|-----------|-------|
| Mean bias-adjusted QGAN − CGAN difference | +0.02225 bits/sifted bit |
| Relative improvement over CGAN | +51.7% |
| Bootstrap 95% CI for the mean difference | [+0.01262, +0.03434] |
| Sign-flip permutation p-value (8 condition-level differences) | 0.0078 |

**Interpretation caveats:**
- The sign-flip p-value uses only 8 paired condition differences ($2^8 = 256$ possible sign assignments). Statistical power is limited.
- The CMI estimator has a known finite-sample upward bias; bias adjustment is performed via a permutation null but is not an unbiased estimator.
- In the saved, narrow simulated evaluation, the QGAN had higher estimated empirical Eve CMI but also higher mean QBER (4.02% vs. 3.16%) and two Wilson-infeasible trials. This is descriptive of those stored trials, not independent replication or unambiguous superiority.
- Neither model demonstrates quantum computational advantage or constitutes a universal optimal eavesdropping strategy.

### Eve Information Metric — Important Distinction

The column `eve_info_gain` in `results/final_bb84_cgan_vs_qgan.csv` is an **empirical plug-in conditional mutual information** (CMI) estimator:

$$\hat{I}(A; E \mid B_{\text{pub}}) = \hat{H}(A \mid B_{\text{pub}}) - \hat{H}(A \mid E, B_{\text{pub}})$$

computed from simulated Eve observations (categorical intercept flag, basis, and bit tuples for PIR; Helstrom ancilla measurement outcomes for ControlledRotationProbe) aligned with Alice's secret key on matched-basis sifted pulses.

It is **not** an analytical proxy (such as the Fuchs proxy or the analytical reference formulas), nor does it represent unconditioned classical mutual information. As a finite-sample plug-in estimator on empirical frequency counts, it exhibits positive finite-sample bias, which is characterized and heuristically adjusted via the permutation audit.

---

## 10. Statistical Validation

### Estimator Description

The raw `eve_info_gain` metric is computed as a **plug-in conditional mutual information** estimator:

$$\hat{I}(A; E \mid B_{\text{pub}}) = \hat{H}(A \mid B_{\text{pub}}) - \hat{H}(A \mid E, B_{\text{pub}})$$

where conditioning on public bases $B_{\text{pub}}$ restricts the estimator to matched-basis sifted bits. The plug-in estimator uses empirical frequency counts, which introduces a systematic **upward bias** for small sample sizes (finite $n$).

### Permutation Bias Adjustment

A within-public-basis permutation null is applied to estimate this upward bias:
- For each trial, **Eve's simulated observations were shuffled (permuted) 100 times within each public-basis stratum** ($B_{\text{pub}} \in \{Z, X\}$), breaking the correlation between Alice's bits and Eve's observations while preserving marginal outcome distributions.
- The mean CMI computed across these 100 permutations ($\hat{I}_{\text{null\_mean}}$) estimates the positive finite-sample bias resulting from chance sample coincidences.
- The bias-adjusted CMI is computed as $\hat{I}_{\text{adjusted}} = \hat{I}_{\text{raw}} - \hat{I}_{\text{null\_mean}}$.

This correction is an exploratory heuristic adjustment rather than an unbiased information estimator, and adjusted values carry their own estimation variance.

### Paired Statistical Analysis

| Test | Value | Note |
|------|-------|------|
| Mean adjusted difference | +0.02225 bits | QGAN − CGAN across 8 conditions |
| Bootstrap 95% CI | [+0.01262, +0.03434] | 10,000 bootstrap resamples |
| Sign-flip permutation p | 0.0078 | 8 paired differences, all positive |

The sign-flip test is exploratory: with only 8 independent condition-level pairs, the minimum achievable two-sided p-value is $2/256 = 0.0078$. The result meets this minimum, indicating that all 8 conditions showed QGAN > CGAN, but the small $n$ limits interpretability.

---

## 11. Ablation Studies

Five model variants were evaluated across 4 conditions × 10 trials × 2,000 signals = 200 total simulation episodes:

| Variant | Description |
|---------|-------------|
| `Matched CGAN E10` | Classical cGAN baseline (Epoch 10) |
| `QGAN V5 E8` | Full hybrid QGAN (2-qubit PQC, 2 layers, CNOT entanglement) |
| `QGAN no entanglement E10` | 2-qubit PQC with CNOT removed |
| `QGAN no feas penalty E10` | Full QGAN without Wilson feasibility penalty in training loss |
| `QGAN no info reward E10` | Full QGAN without information reward in training loss |

The ablation results are stored in `results/qgan_5model_ablation_4c_10t_2000s.csv` and `.json`. These 4 conditions are distinct from the 8 FINAL conditions used in the primary evaluation.

> **Interpretive caution:** The ablation study uses 4 conditions and 10 trials per variant (40 episodes per model). Effect sizes between closely performing variants should not support strong conclusions about which architectural components are independently responsible for performance differences.

---

## 12. Computational Performance

All experiments were conducted on CPU (Windows 10, 1 thread, no GPU). The quantum circuit is classically simulated via PennyLane's `default.qubit` backend.

### Model Parameter Counts

| Model | Total | Quantum | Classical |
|-------|------:|--------:|----------:|
| Matched CGAN E10 | 20,101 | 0 | 20,101 |
| QGAN V5 E8 | 437 | 8 | 429 |

The QGAN has dramatically fewer total parameters because the quantum circuit replaces most of the classical hidden layers with 8 trainable quantum rotation angles. The readout MLP (429 parameters) produces the final policy vector.

### Inference Latency (CPU, batch size 1, median over 50 timed runs)

| Model | Mode | Median latency (ms) | Throughput (samples/s) |
|-------|------|--------------------:|-----------------------:|
| Matched CGAN E10 | raw | 0.124 | 8,068 |
| QGAN V5 E8 | raw | 4.451 | 225 |
| Matched CGAN E10 | Wilson decode | 0.605 | 1,653 |
| QGAN V5 E8 | Wilson decode | 3.087 | 324 |

QGAN inference is ~36× slower than CGAN at batch size 1 due to PennyLane circuit simulation overhead. This overhead is a property of classical simulation; a physical quantum processor would possess different execution characteristics.

> Source: `results/cgan_vs_qgan_v5_cpu_benchmark.json`

---

## 13. Testing

### Running the Full Test Suite

```powershell
python -m unittest discover -s tests -p "test_*.py"
python -m unittest discover -s tests/from_scratch -p "test_*.py" -q
python -m unittest frontend.tests.test_frontend_adapters frontend.tests.test_app_smoke -q
```

The verified exact release-candidate counts are 217 original tests, 183 from-scratch tests (including the 8 quantile tests), and 8 frontend tests: **408 unique tests passed**. The commands run each suite separately. The isolated quantile-reference rerun is a subset of the 183 and is not added again. See the release-candidate table in [the validation and compliance reference](docs/VALIDATION_AND_COMPLIANCE.md).

### Test Coverage

| Test file | Coverage |
|-----------|----------|
| `test_alice.py` | Alice state preparation (Z/X bases, all 4 BB84 states) |
| `test_bob.py` | Bob measurement and basis sifting |
| `test_attacks.py` | PIR and FPB attack physics, disturbance formulas |
| `test_bb84_engine.py` | End-to-end BB84 protocol coordination |
| `test_noise_models.py` | All four NISQ noise channel implementations |
| `test_noisy_channel.py` | Qiskit Aer noise integration |
| `test_cgan_pipeline.py` | cGAN model, masked policy vector, training pass |
| `test_cgan_v5_matched_smoke.py` | V5 cGAN training smoke test |
| `test_dataset_pipeline.py` | Dataset schema validation and DataLoader creation |
| `test_eve_information_cmi.py` | CMI estimator and permutation correction |
| `test_benchmark_baselines.py` | Baseline engine APIs (Random, Grid, Analytical) |
| `test_quantum_physics_audit.py` | BB84 probe physics correctness validation |
| `test_phase5a_corrections.py` | Dataset normalization and policy engine corrections |
| `test_phase5b_corrections.py` | Statistical and policy engine edge case corrections |

---

## 14. Reproducibility

### Artifact Hashes (SHA-256)

| Artifact | SHA-256 |
|----------|---------|
| `results/full_training_dataset.json` | `07C03E810470B3376EB48C51C13138DCF347D915F78E911F74A81E96F27CFB80` |
| `checkpoints/cgan_v5_matched_run1/cgan_v5_matched_epoch_010.pt` | `79A91EC05EC7430B90C72E796E2F3D2DDD5EC2AF2E88743E7E2282EB103A2263` |
| `checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt` | `F4374EA1E05F4218CE5A48712D7A439AE3A51B6181904AFAF027B1199A6155C9` |

### Evaluation Design

| Parameter | Value |
|-----------|-------|
| Evaluation conditions | FINAL01–FINAL08 (held-out, not used in training) |
| Trials per condition | 10 |
| Signals per trial | 2,000 BB84 pulses |
| Seed schedule | `43717 + condition_index * 1000 + trial` |
| Selection rule | Both checkpoints fixed before any evaluation run |

### Fully Reproducible from Repository
- All 217 unit tests (deterministic under verified environment).
- Saved results demonstration via `demo.py --saved`.
- Single-trial simulation mechanics via `demo.py --live` under identical dependency versions.

### Outstanding Reproducibility Requirements
- **Absence of complete standalone 160-run reproduction scripts:** The repository preserves the frozen checkpoints, the full evaluation plan (`final_bb84_evaluation_plan.json`), and the primary 160-run evaluation outputs (`final_bb84_cgan_vs_qgan.csv`, `final_bb84_cmi_permutation_audit.csv`). However, a single turnkey script to regenerate all 160 simulation runs across `FINAL01`–`FINAL08` and the 100-permutation audit from scratch is currently not included. Developing an automated standalone reproduction script remains an outstanding reproducibility deliverable.
- **PennyLane platform determinism:** QGAN training and simulation with PennyLane can exhibit subtle floating-point variations across different CPU hardware even when seeds are specified.
- **Ablation re-training:** Ablation training scripts are provided, but multi-checkpoint convergence has not been verified across non-reference hardware environments.

---

## 15. Research Paper and Citation

No manuscript or publication figures are included in this release snapshot. The proposed IEEE-style manuscript and its six figures remain in the preserved local research source branch and are excluded pending author and coauthor disclosure approval. Because the generative-policy study and Phase 11 benign-channel estimator have distinct objectives and datasets, any future manuscripts should address them separately. Publication documents are outside this public release; the local research source branch retains the draft materials.

---

## 16. Limitations and Responsible Research Use

### Simulation-Only Scope

All results in this project come from a **classical simulation** of quantum protocols using Qiskit Aer and PennyLane's `default.qubit` backend. No real quantum hardware, optical fiber, or physical QKD device was operated or tested. The findings cannot be directly extrapolated to physical quantum network deployments without experimental physical-layer validation.

### Estimator Limitations

- **Expected sifted-key size:** Under uniform independent basis selection ($P(Z) = P(X) = 0.5$ for both Alice and Bob), the expected sifting efficiency is 50%. For a trial of 2,000 transmitted pulses, the expected sifted-key size is **approximately 1,000 bits** ($\mathbb{E}[n_{\text{sifted}}] \approx 1,000$), with approximately 450–550 bits in each public-basis stratum ($Z$ and $X$).
- **Finite-sample plug-in bias:** At this sample size ($n_{\text{sifted}} \approx 1,000$), the plug-in CMI estimator exhibits a systematic positive bias. The within-stratum permutation null provides a heuristic bias adjustment, but is not an unbiased estimator.
- **Analytical references vs. empirical CMI:** The analytical references ($D(\theta) = \frac{1 - \cos\theta}{4}$ and $I(\theta) = 0.5 \left[1 - h_2\left(\frac{1 - \sin\theta}{2}\right)\right]$ for ControlledRotationProbe; $I_{\text{ideal}} = \frac{\alpha}{2}$ for PIR) serve as theoretical benchmarks for infinite-sample, noise-free scenarios. They are distinct from the empirical plug-in CMI measured from simulated Eve observations in noisy channels.

### QBER Trade-Off

In the saved simulated comparison, the QGAN had higher estimated empirical CMI (+51.7% relative) but also:
- Higher mean QBER (4.02% vs. 3.16%)
- Two Wilson-infeasible trials out of 80 (the CGAN had none)

This trade-off means the QGAN does not unconditionally dominate the CGAN under the information–disturbance constraint.

### Statistical Power

The primary evaluation uses 8 independent condition pairs. With $n=8$, any parametric test has very limited power. The sign-flip permutation test achieves its minimum possible p-value (0.0078) only because all 8 conditions show the same direction, but this result should be treated as exploratory.

### Attack Model Scope

- Only symmetric single-qubit BB84 is modeled (Z and X conjugate bases, 4 states).
- The active final-evaluation probe is `ControlledRotationProbe`, which targets the Z basis and induces disturbance $D(\theta) = \frac{1 - \cos\theta}{4}$. It is distinct from the legacy FPB probe and does not represent an optimal 4-state Fuchs-Peres-Brandt attack.
- Coherent multi-pulse collective attacks, continuous-variable QKD, decoy-state protocols, and device imperfections beyond the four modeled NISQ noise channels are outside the current scope.
- Both PIR and ControlledRotationProbe are individual-pulse strategies; multi-qubit coherent attacks could exhibit different trade-off boundaries.

### Responsible Use

This research is intended for academic study of the information–disturbance trade-off in QKD and machine learning–based policy optimization. The simulation framework is not suitable for, and should not be applied to, attacks on real quantum cryptographic systems or networks.

---

## 17. License

No open-source license has been added. Default copyright applies; public availability does not grant a general license to copy, modify, or redistribute this project.

---

*Repository prepared for academic review and research paper code submission.*
*All numerical results are verified directly from saved output files in `results/`. No results are fabricated.*

## Project documentation

- [Project architecture](docs/PROJECT_ARCHITECTURE.md)
- [Mathematical reference and formula mappings](docs/MATHEMATICAL_REFERENCE.md)
- [Research evidence and reproducibility](docs/RESEARCH_AND_REPRODUCIBILITY.md)
- [Validation and implementation compliance](docs/VALIDATION_AND_COMPLIANCE.md)
- [Defensive assessment reference](docs/DEFENSIVE_ASSESSMENT.md)
- [Finite-key educational reference](docs/FINITE_KEY_EDUCATION.md)
- [Faculty and viva guide](docs/FACULTY_GUIDE.md)
- [Installation and execution](docs/GETTING_STARTED.md)
- [Literature review](docs/LITERATURE_REVIEW.md)
- [Consolidated development history](docs/DEVELOPMENT_HISTORY.md)

The unpublished manuscript and publication figures are excluded. No open-source license is included; default copyright applies.
