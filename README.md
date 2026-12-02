# BB84-QGAN: Research, Mathematical Reimplementation, and Defensive Assessment

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![NumPy 2.4.6](https://img.shields.io/badge/NumPy-2.4.6-013243?logo=numpy&logoColor=white)
![Streamlit 1.50+](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)
![Simulation only](https://img.shields.io/badge/Quantum%20execution-classical%20simulation-4B6B88)

This repository contains three related but distinct bodies of work: an original framework-based research implementation, a framework-independent mathematical reimplementation in Python and NumPy, and later defensive and educational extensions. The project studies conditional generative models in a simulated BB84 quantum key distribution (QKD) setting. It also records the limits of those experiments and includes a separate benchmark for estimating a benign channel’s expected quantum bit error rate (QBER).

All quantum states and circuits run on classical hardware. The repository does not connect to a quantum device or network. It does not establish QKD security, a deployable attack, or quantum advantage.

## Contents

1. [Project overview](#1-project-overview)
2. [Architecture and data flow](#2-architecture-and-data-flow)
3. [Project workflow](#3-project-workflow)
4. [Mathematical foundations](#4-mathematical-foundations)
5. [Classical and hybrid generators](#5-classical-and-hybrid-generators)
6. [Repository map and source reading order](#6-repository-map-and-source-reading-order)
7. [Installation and execution](#7-installation-and-execution)
8. [Verified research results](#8-verified-research-results)
9. [Validation and reproducibility](#9-validation-and-reproducibility)
10. [Documentation](#10-documentation)
11. [Scientific limitations](#11-scientific-limitations)
12. [Citation and license](#12-citation-and-license)

## 1. Project overview

BB84 is a prepare-and-measure QKD protocol. Alice encodes bits in one of two bases, Bob measures in independently selected bases, and they retain only positions where their bases match. Disturbance in the retained bits is summarized by QBER. In a real protocol, security depends on substantially more than QBER alone, including protocol assumptions, authenticated communication, error correction, privacy amplification, and a security proof.

The original research implementation explored whether conditional generative adversarial networks could generate channel-conditioned eavesdropping policies in a simulated BB84 environment. A classical conditional GAN (cGAN) serves as a baseline; a hybrid quantum-classical GAN (QGAN) replaces part of the classical generator computation with a small parameterized circuit. This comparison tests a research hypothesis about representation and policy generation. It is not evidence of quantum advantage.

The later from-scratch implementation makes the documented operations inspectable: gates, state evolution, channels, statistics, neural operations, derivatives, and optimization are expressed with Python and NumPy. It supports mathematical demonstrations and reference-parity checks. It does not reproduce the full historical training trajectory.

The defensive extensions address separate questions. The Phase 11 benchmark compares estimators for a simulator-known benign-channel expected QBER. A descriptive assessment module summarizes supplied communication counts. An educational finite-key module evaluates one conditional theorem expression for synthetic inputs. These extensions are separate from GAN training and do not certify a QKD session.

## 2. Architecture and data flow

### Research and extension flow

The figure below is a source-checked Mermaid diagram. It describes the separation between historical GAN research, from-scratch mathematics, and the later defensive and educational extensions.

```mermaid
flowchart LR
    C[Channel conditions] --> G{Generator}
    Z[Latent vector] --> G
    G --> P[Five-value policy]
    P --> D[Conditional discriminator: reference vs generated samples]
    P --> B[BB84 research simulator]
    B --> Q[QBER and sifted-bit statistics]
    B --> E[Simulated Eve observations]
    Q --> W[Wilson feasibility analysis]
    E --> I[Empirical conditional mutual information]
    W --> R[Historical evaluation records]
    I --> R

    F[Python and NumPy mathematical modules] --> M[Parity checks and synthetic demonstrations]
    M -. separate from historical training .-> G

    DS[Phase 11 synthetic benign-channel dataset] --> DB[Direct, ridge, and NumPy MLP baselines]
    DB --> DR[Defensive benchmark report]
    O[Supplied observation counts] --> A[Descriptive assessment]
    T[Synthetic theorem inputs] --> K[Conditional finite-key arithmetic]

    classDef core fill:#ffffff,stroke:#2866a6,color:#12253a,stroke-width:1.5px;
    class C,Z,G,P,D,B,Q,E,W,I,R,F,M,DS,DB,DR,O,A,T,K core;
```

The discriminator returns a raw logit. A sigmoid may be used to interpret it as a score, but that score is not an operational quantum attack detector. The defensive dataset, observation assessment, and finite-key example do not feed the GAN training path.

### Exact two-qubit circuit in the from-scratch hybrid generator

The circuit uses separate 16-to-2 latent and 2-to-2 condition encoders. They produce four input-encoding angles: two RY angles from the latent input and two RX angles from the condition. The two variational layers store eight angles total (four per layer), and each layer ends with a CNOT. This gives 14 gate operations: four input rotations, eight variational rotations, and two CNOTs. The outputs are four Born probabilities.

```mermaid
flowchart TB
    z[Latent z: 16 values] --> ZE[Latent encoder: 16 to 2]
    c[Condition c: 2 values] --> CS[Condition normalization]
    CS --> CE[Condition encoder: 2 to 2]
    ZE --> ZA[Two latent rotation angles]
    CE --> CA[Two condition rotation angles]
    ZA --> G1[1. RY z0 on q0]
    CA --> G2[2. RX c0 on q0]
    G1 --> G2 --> G3[3. RY z1 on q1] --> G4[4. RX c1 on q1]
    G4 --> G5[5. RY w0,0,0 on q0] --> G6[6. RZ w0,0,1 on q0]
    G6 --> G7[7. RY w0,1,0 on q1] --> G8[8. RZ w0,1,1 on q1]
    G8 --> G9[9. CNOT q0 to q1]
    G9 --> G10[10. RY w1,0,0 on q0] --> G11[11. RZ w1,0,1 on q0]
    G11 --> G12[12. RY w1,1,0 on q1] --> G13[13. RZ w1,1,1 on q1]
    G13 --> G14[14. CNOT q0 to q1]
    G14 --> P[Four probabilities p00, p01, p10, p11]
    P --> R[Classical probability readout: 6 to 32 to 5]
    CS --> R
    R --> Y[Five-value policy]
    classDef quantum fill:#ffffff,stroke:#2866a6,color:#12253a,stroke-width:1.5px;
    class z,c,CS,ZE,CE,ZA,CA,G1,G2,G3,G4,G5,G6,G7,G8,G9,G10,G11,G12,G13,G14,P,R,Y quantum;
```

For each variational layer, the implementation applies RY and RZ to q0, then RY and RZ to q1, followed by CNOT from q0 to q1. The displayed weights are indexed by layer, source wire, and rotation. The circuit is a classical statevector simulation, not quantum hardware execution. The CNOT-free variant is an ablation and is not the circuit shown above.

## 3. Project workflow

### Connected research workflow

1. **Quantum mathematics:** define states, gates, measurements, density matrices, and channels.
2. **BB84 state preparation:** encode Alice’s bit in the selected Z or X basis.
3. **Channel and noise simulation:** pass the state through the configured simulated channel.
4. **Measurement and sifting:** measure Bob’s state and retain matched-basis events.
5. **QBER and uncertainty:** compute bit errors and the documented Wilson interval or feasibility classification.
6. **Dataset preparation:** validate records, preserve condition-level partitions, normalize features, and form batches.
7. **Classical generator:** map latent and condition vectors through the cGAN’s NumPy forward architecture.
8. **Quantum input encoding:** independently map latent and normalized condition inputs to circuit angles.
9. **Parameterized circuit:** evaluate the two-qubit, two-layer circuit with 14 operations.
10. **Quantum readout:** pass the four output probabilities and two condition values through a classical readout.
11. **Hybrid generator:** map the readout to the same five-value policy representation used for comparison.
12. **Conditional discriminator:** distinguish reference and generated policy samples during GAN training; its output is a logit.
13. **Training mathematics:** use the recorded objectives, manual derivatives, parameter-shift rule, clipping, and Adam implementation where applicable.
14. **Research evaluation:** evaluate saved model checkpoints with the historical simulated BB84 protocol and report QBER, feasibility, and empirical Eve-information measures.
15. **Defensive benchmark:** separately compare direct observed QBER, ridge regression, and a small NumPy MLP on synthetic benign-channel records.
16. **Finite-key education:** separately evaluate a caller-supplied synthetic input under one conditional theorem allocation; it never certifies a key.
17. **Frontend:** browse the research evidence, mathematical demonstrations, and limitations using the read-only Streamlit interface.

This is the conceptual workflow across the repository. Not every stage is executed by the from-scratch package: its GAN update is a controlled synthetic step, not a full research-training replay. The Phase 11 benchmark and Phase 13/14 educational modules are separate paths.

### Recommended source-reading order

This order is for learning the code; it is not a runtime data-flow description.

1. Start with quantum gates, statevector and density operations, then channels: [gates](from_scratch/quantum/gates.py), [statevector](from_scratch/quantum/statevector.py), [density matrices](from_scratch/quantum/density.py), and [Kraus channels](from_scratch/quantum/channels.py).
2. Follow one BB84 round: [state preparation](from_scratch/bb84/state_preparation.py), [measurement and sifting](from_scratch/bb84/measurement.py), [protocol simulator](from_scratch/bb84/protocol_simulator.py), and [protocol metrics](from_scratch/bb84/protocol_metrics.py).
3. Read [dataset schema](from_scratch/dataset/schema.py), [normalization](from_scratch/dataset/normalization.py), and [batch iterator](from_scratch/dataset/batch_iterator.py), then the [statistics modules](from_scratch/statistics/).
4. Compare the [classical generator](from_scratch/models/classical_conditional_generator.py) and [conditional discriminator](from_scratch/models/conditional_discriminator.py) with the [quantum input encoder](from_scratch/models/quantum_input_encoder.py), [parameterized circuit](from_scratch/models/parameterized_quantum_circuit.py), [probability readout](from_scratch/models/quantum_probability_readout.py), and [hybrid generator](from_scratch/models/hybrid_quantum_generator.py).
5. Trace the training mathematics through [losses](from_scratch/training/losses.py), [manual backpropagation](from_scratch/training/manual_backpropagation.py), [parameter-shift gradients](from_scratch/training/parameter_shift_gradients.py), [gradient utilities](from_scratch/training/gradient_utilities.py), [Adam](from_scratch/training/adam_optimizer.py), and the [synthetic training step](from_scratch/training/synthetic_training_step.py).
6. Run the [command-line interface](from_scratch/command_line_interface.py) and [synthetic demo pipeline](from_scratch/synthetic_demo_pipeline.py); then read the defensive, finite-key, and validation references.

## 4. Mathematical foundations

These equations summarize the implemented conventions. The [mathematical reference](docs/MATHEMATICAL_REFERENCE.md) gives the full derivations and formula-to-code map.

### Quantum state, gates, and measurement

A normalized qubit is represented by

$$
|\psi\rangle = a|0\rangle+b|1\rangle,\qquad |a|^2+|b|^2=1.
$$

A gate is a unitary matrix U acting on a state, $|\psi'\rangle=U|\psi\rangle$. The Born probability of basis outcome j is

$$
p(j)=|\langle j|\psi\rangle|^2.
$$

A pure-state density matrix is $\rho=|\psi\rangle\langle\psi|$; a mixture is $\rho=\sum_i p_i\rho_i$. The implemented Kraus channel is

$$
\mathcal{E}(\rho)=\sum_i K_i\rho K_i^\dagger,\qquad \sum_i K_i^\dagger K_i=I,
$$

where the second relation is the trace-preserving completeness condition.

### QBER and Wilson interval

For k disagreements among n compared sifted bits, $\hat q=k/n$ when n is positive. The two-sided Wilson interval at normal quantile z is

$$
\left[\frac{\hat q+z^2/(2n)}{1+z^2/n}-\frac{z}{1+z^2/n}\sqrt{\frac{\hat q(1-\hat q)}{n}+\frac{z^2}{4n^2}},\quad
\frac{\hat q+z^2/(2n)}{1+z^2/n}+\frac{z}{1+z^2/n}\sqrt{\frac{\hat q(1-\hat q)}{n}+\frac{z^2}{4n^2}}\right].
$$

The implemented interval is clipped to [0,1]. It describes sampling uncertainty under a binomial model; it is not a composable QKD security bound.

### Neural and training operations

A linear layer computes $y=xW^T+b$. Layer normalization uses the per-sample feature mean and population variance:

$$
\operatorname{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+10^{-5}}}+\beta.
$$

The from-scratch modules implement ReLU/LeakyReLU, sigmoid, tanh, softmax, Gumbel-Softmax, and stable binary cross-entropy with logits. For logit x and target y, the elementwise loss is

$$
\ell(x,y)=\max(x,0)-xy+\log(1+e^{-|x|}).
$$

Manual backpropagation computes vector-Jacobian products for the supported classical models. For each independent supported Pauli rotation occurrence, parameter-shift differentiation uses

$$
\frac{\partial f}{\partial\theta}=\frac{f(\theta+\pi/2)-f(\theta-\pi/2)}{2}.
$$

This rule is implemented for the documented V4 circuit, where each stored rotation parameter occurs once; it is not claimed for arbitrary circuits or repeated parameter occurrences.

The NumPy Adam optimizer tracks first and second moments and applies bias correction. Its update follows the implementation’s epsilon placement:

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
$$

$$
\theta_{t+1}=\theta_t-\frac{\eta}{1-\beta_1^t}\,\frac{m_t}{\sqrt{v_t}/\sqrt{1-\beta_2^t}+\epsilon}.
$$

### Implemented V5 generator objective

The historical V5 GAN objective is more specific than a generic GAN loss. The discriminator minimizes real/fake binary cross-entropy with logits. The generator objective combines adversarial loss, policy matching, a feasibility penalty, and the selected-family information term:

$$
L_G=L_{adv}+0.1L_{MSE}+2P_{feas}-2I.
$$

For the PIR family, the implemented estimates are $d_{PIR}=\alpha/4$ and $I_{PIR}=\alpha/2$. For the probe family, with $p_e=(1-\sin\theta)/2$, the implementation uses $d_{probe}=(1-\cos\theta)/4$ and $I_{probe}=[1-h_2(p_e)]/2$. It combines channel QBER q and disturbance d as $q_{pred}=q+d-2qd$, and uses

$$
P_{feas}=\operatorname{mean}\left[\left(\frac{\max(q_{pred}-q_{target},0)}{0.05}\right)^2\right].
$$

The family selection and straight-through gradient convention, entropy clamp, and gradient scaling are documented in the [mathematical reference](docs/MATHEMATICAL_REFERENCE.md). These formulas describe the recorded implementation; they do not establish physical security.

## 5. Classical and hybrid generators

| Property | Classical conditional generator | Hybrid quantum-classical generator |
|---|---|---|
| Latent input | 16 values | 16 values |
| Condition input | 2 values | 2 values |
| Policy output | 5 values | 5 values |
| Main path | 18 → 128 → 128, with three output heads totaling 5 values | Separate encoders → 2-qubit PQC → classical readout |
| Circuit | None | 2 qubits, 2 variational layers, 14 gate operations |
| Trainable parameters | 20,101 | 437: 8 circuit and 429 classical |

The hybrid generator has approximately **97.83% fewer trainable parameters** than the cGAN generator in the recorded checkpoint comparison: $(20{,}101-437)/20{,}101$. This is parameter efficiency only. It does not show superior performance, computational efficiency, generalization, or quantum advantage. The saved CPU benchmark reports higher latency for the simulated QGAN than for the cGAN; see [the recorded benchmark](results/cgan_vs_qgan_v5_cpu_benchmark.json).

The conditional discriminator concatenates the five-value policy and two-value condition, then applies a spectral-normalized 7 → 128 → 64 → 1 network with LeakyReLU and dropout between hidden layers. Its final output is a raw logit. It distinguishes reference and generated samples in the GAN objective; it is not an operational QKD monitor or attack detector.

## 6. Repository map and source reading order

```text
.
├── src/                    Original framework-based research implementation
├── from_scratch/           Python/NumPy mathematical implementation
│   ├── bb84/               State preparation, measurement, simulation, metrics
│   ├── dataset/            Schemas, normalization, partitions, batching
│   ├── defensive/          Phase 11 synthetic benchmark
│   ├── defensive_assessment/ Descriptive assessment of supplied counts
│   ├── finite_key_education/ Conditional educational theorem arithmetic
│   ├── math/               Linear algebra and probability routines
│   ├── models/             Classical and hybrid quantum generators
│   ├── quantum/            Gates, statevectors, density matrices, channels
│   ├── statistics/         Quantiles, intervals, distributions, tests
│   └── training/           Losses, derivatives, parameter shift, Adam
├── frontend/               Streamlit research and education interface
├── experiments/            Original research experiment entry points
├── tests/                  Original, from-scratch, and frontend tests
├── checkpoints/            Two available frozen trained checkpoints
├── results/                Frozen datasets, metrics, and research records
├── docs/                   Consolidated technical and research references
├── demo.py                 Saved-result and optional paired-trial demo
├── requirements.txt        Original research/reference environment
└── README.md
```

Important source files:

| Area | Source files |
|---|---|
| BB84 | [State preparation](from_scratch/bb84/state_preparation.py), [measurement](from_scratch/bb84/measurement.py), [protocol simulator](from_scratch/bb84/protocol_simulator.py), [metrics](from_scratch/bb84/protocol_metrics.py) |
| Quantum mathematics | [Gates](from_scratch/quantum/gates.py), [statevector](from_scratch/quantum/statevector.py), [density matrices](from_scratch/quantum/density.py), [channels](from_scratch/quantum/channels.py) |
| Statistics and datasets | [Manual quantiles](from_scratch/statistics/quantiles.py), [confidence intervals](from_scratch/statistics/confidence_intervals.py), [normal distribution](from_scratch/statistics/normal_distribution.py), [special functions](from_scratch/statistics/special_functions.py), [schema](from_scratch/dataset/schema.py), [normalization](from_scratch/dataset/normalization.py), [batching](from_scratch/dataset/batch_iterator.py) |
| Generative models | [Classical generator](from_scratch/models/classical_conditional_generator.py), [quantum input encoder](from_scratch/models/quantum_input_encoder.py), [parameterized circuit](from_scratch/models/parameterized_quantum_circuit.py), [probability readout](from_scratch/models/quantum_probability_readout.py), [hybrid generator](from_scratch/models/hybrid_quantum_generator.py), [discriminator](from_scratch/models/conditional_discriminator.py), [layers](from_scratch/models/layers.py), [activations](from_scratch/models/activations.py), [Gumbel-Softmax](from_scratch/models/gumbel.py) |
| Training mathematics | [Losses](from_scratch/training/losses.py), [manual backpropagation](from_scratch/training/manual_backpropagation.py), [parameter shift](from_scratch/training/parameter_shift_gradients.py), [gradient utilities](from_scratch/training/gradient_utilities.py), [Adam](from_scratch/training/adam_optimizer.py), [synthetic training step](from_scratch/training/synthetic_training_step.py) |
| Integration | [CLI](from_scratch/command_line_interface.py), [synthetic pipeline](from_scratch/synthetic_demo_pipeline.py), [Streamlit app](frontend/app.py) |

The repository has **no tracked architecture image**. The Mermaid diagrams above are rendered by GitHub and are described from the implemented circuit and module flow. A supplied, approved blue-and-white figure can be added in a later README-only update.

## 7. Installation and execution

The from-scratch mathematical demonstrations need Python and NumPy. The original research workflows use the pinned framework stack in requirements.txt. The Streamlit interface has a separate frontend requirements file. Use separate virtual environments to avoid mixing those dependency sets. Python 3.11 was the recorded validation environment; the NumPy-only path is suitable for supported Python platforms, but the full framework test stack has not been independently verified on every operating system.

### NumPy mathematical implementation

Windows PowerShell:

~~~powershell
py -3.11 -m venv .venv-core
.\.venv-core\Scripts\Activate.ps1
python -m pip install numpy==2.4.6
python -m from_scratch --help
python -m from_scratch demo
~~~

Linux or macOS:

~~~sh
python3.11 -m venv .venv-core
source .venv-core/bin/activate
python -m pip install numpy==2.4.6
python -m from_scratch --help
python -m from_scratch demo
~~~

### Original framework-based research implementation

Use a separate Python 3.11 environment and install the pinned requirements from the repository root:

~~~powershell
py -3.11 -m venv .venv-research
.\.venv-research\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

On Linux or macOS, replace the activation command with source .venv-research/bin/activate. Framework wheel availability and accelerator support depend on the operating system and hardware. This validation does not claim cross-platform training reproduction.

### Frontend

Install NumPy and the frontend-specific packages in a separate environment, then run Streamlit from the repository root:

~~~powershell
py -3.11 -m venv .venv-frontend
.\.venv-frontend\Scripts\Activate.ps1
python -m pip install numpy==2.4.6
python -m pip install -r frontend/requirements.txt
python -m streamlit run frontend/app.py --server.address 127.0.0.1
~~~

On Linux or macOS, activate with source .venv-frontend/bin/activate. The app binds to loopback and reads fixed repository artifacts through read-only adapters.

### Available mathematical commands

Run these from the repository root:

~~~sh
python -m from_scratch --help
python -m from_scratch demo
python -m from_scratch quantum-demo
python -m from_scratch classical-demo
python -m from_scratch training-demo
python -m from_scratch verify
~~~

These commands run mathematical examples, deterministic checks, or disposable synthetic updates. They do not retrain the historical models or modify research checkpoints. To inspect stored original research results, use python demo.py --saved. The optional python demo.py --live command loads available checkpoints for one paired simulated BB84 trial.

### Regression suites

Use a dedicated regression environment so test dependencies do not alter the NumPy-only or original research environments. From the repository root:

~~~sh
python -m venv .venv-test
# Windows PowerShell: .\.venv-test\Scripts\Activate.ps1
# Linux/macOS: source .venv-test/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r frontend/requirements.txt
python -m unittest discover -s tests -p 'test_*.py' -q
python -m unittest discover -s tests/from_scratch -p 'test_*.py' -q
python -m unittest frontend.tests.test_frontend_adapters frontend.tests.test_app_smoke -q
~~~

The first command covers the 217 original tests; the second covers 183 from-scratch tests, including the eight quantile tests; the last covers eight frontend tests. The unique total is 408. The quantile tests are included once in the 183-test suite.

## 8. Verified research results

The values below are from the checked-in research records and consolidated research reference. Original trained-checkpoint results, synthetic mathematical demonstrations, and the later defensive benchmark are distinct evidence types.

### Historical trained-checkpoint comparison

| Saved model | Mean empirical Eve-information | Mean QBER | Feasible simulator trials |
|---|---:|---:|---:|
| cGAN E10 | 0.0444647 | 0.031588 | 80/80 |
| QGAN V5 E8 | 0.0668932 | 0.040189 | 78/80 |

This saved comparison covers eight conditions and ten trials per condition. These are empirical simulator outputs under the stored protocol, not cryptographic guarantees. The run is small and is not a fully controlled quantum-versus-classical advantage study. The QGAN has a higher reported empirical information value and also a higher QBER with fewer feasible trials; do not reduce this result to a claim of superiority.

### Phase 11 defensive estimator benchmark

The prediction target is the simulator-known expected mean QBER for benign channels. MAE is in probability units.

| Estimator | Test MAE | Held-out-condition MAE |
|---|---:|---:|
| Direct observed QBER | **0.00605** | **0.00550** |
| Ridge regression | 0.00704 | 0.00604 |
| NumPy MLP, three-seed mean | 0.04297 | 0.03676 |
| Training-mean constant | 0.08156 | 0.07453 |

The direct statistic outperformed the tested learned estimators on these fixed simulator partitions. The held-out configurations remain within the simulator’s designed parameter support. They are not external-device or site validation. Wilson intervals covered the simulator expectation for 52/54 test records and 35/36 held-out-condition records; those empirical coverage counts have small denominators and do not make the intervals security bounds.

### Mathematical and reproducibility evidence

The from-scratch implementation passed its documented operation-level, checkpoint-forward, gradient, parameter-shift, and optimizer reference checks in the supported domains. This supports source-specific mathematical parity on the tested fixtures; it does not establish full historical training reproduction. The frozen records include the checkpoints, datasets, and results verified in the validation section below.

## 9. Validation and reproducibility

These are the results of the validated published release immediately before this README-only update:

| Check | Result |
|---|---:|
| Original regression suite | 217/217 passed |
| From-scratch regression suite, including 8 quantile tests | 183/183 passed |
| Frontend regression suite | 8/8 passed |
| Unique regression tests | **408/408 passed** |
| Mathematical and synthetic demonstrations | 9/9 passed |
| Frozen artifact hashes | 15/15 matched |
| Checkpoint compatibility | Passed for the available mapped checkpoint and reference tests |
| Phase 11 dataset digest and baseline-results integrity | Passed |
| Frontend startup and health endpoint | Passed; HTTP 200 |
| Syntax compilation and dependency-boundary checks | Passed |
| Documentation relative links | Passed |

The 408 count is unique: the eight quantile tests are part of the 183 from-scratch tests. A separate quantile rerun is not added a second time. Validation was performed in a clean export of the published tree.

#### Windows line endings and frozen dataset bytes

Windows Git checkout settings can convert the Phase 11 JSONL working copy to CRLF. Its frozen SHA-256 is defined over the original repository blob bytes. In the validated clean export, the dataset bytes were restored from that Git blob for the integrity and frontend checks. The Git object itself matched the frozen expected digest; no dataset or result file was changed. Avoid saving or reformatting the frozen JSONL when checking its byte-level digest.

For provenance, the Phase 11 dataset SHA-256 is bc87d99433362ae83d2ad8494725b02562ae8be81596f63e465cf67e1aef23b7. The baseline-results Git blob matches the recorded starting object in the validation reference.

## 10. Documentation

| Topic | Reference |
|---|---|
| Project architecture | [PROJECT_ARCHITECTURE.md](docs/PROJECT_ARCHITECTURE.md) |
| Mathematical derivations and formula-to-code map | [MATHEMATICAL_REFERENCE.md](docs/MATHEMATICAL_REFERENCE.md) |
| Research evidence and reproducibility | [RESEARCH_AND_REPRODUCIBILITY.md](docs/RESEARCH_AND_REPRODUCIBILITY.md) |
| Validation and compliance | [VALIDATION_AND_COMPLIANCE.md](docs/VALIDATION_AND_COMPLIANCE.md) |
| Defensive assessment | [DEFENSIVE_ASSESSMENT.md](docs/DEFENSIVE_ASSESSMENT.md) |
| Educational finite-key evaluator | [FINITE_KEY_EDUCATION.md](docs/FINITE_KEY_EDUCATION.md) |
| Faculty guide | [FACULTY_GUIDE.md](docs/FACULTY_GUIDE.md) |
| Installation and execution | [GETTING_STARTED.md](docs/GETTING_STARTED.md) |
| Literature review | [LITERATURE_REVIEW.md](docs/LITERATURE_REVIEW.md) |
| Development history | [DEVELOPMENT_HISTORY.md](docs/DEVELOPMENT_HISTORY.md) |

Suggested sequence: Getting Started → Project Architecture → Mathematical Reference → Research and Reproducibility → Validation and Compliance → Defensive Assessment → Finite-Key Education → Faculty Guide. Read the Literature Review for context and Development History for phase-by-phase provenance.

## 11. Scientific limitations

- The quantum circuits are simulated on classical hardware; no physical quantum device was used.
- No experimentally demonstrated quantum advantage, superior generalization from quantum computation, or fair/tuned classical-model victory is claimed.
- The NumPy implementation covers the documented operations and domains. It is not a general quantum-computing or statistics library.
- Mathematical parity on fixed fixtures does not reproduce the complete historical training trajectory or independently reproduce all research results.
- The Phase 11 benchmark uses one synthetic simulator and designed channel support. QBER summarizes observed disagreement; it does not identify its cause or prove whether an adversary is present.
- Wilson intervals are descriptive sampling intervals, not composable QKD security bounds.
- The finite-key evaluator is conditional educational arithmetic. It does not verify theorem assumptions, generate a key, or certify QKD security.
- Physical-device validation, external-site testing, independent scientific review, and publication acceptance remain outside the completed validation.

## 12. Citation and license

No project license is included. All rights remain with the copyright holders; no open-source redistribution license is granted by this repository. Do not infer permission to reuse datasets, checkpoints, or research content beyond the permissions stated by their owners.

Use the repository URL when citing the software: https://github.com/tade-jashwitha/bb84-qgan. Consult the Literature Review and the references in the technical documentation for the cited research sources. This README does not claim a published manuscript.
