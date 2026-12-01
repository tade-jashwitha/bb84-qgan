# Faculty viva: questions and short answers

### Why implement the algorithms from scratch?

To make the project's equations, forward passes, gradients and update rules explicit for review, then compare them against the original framework implementation on controlled inputs. The original remains a reference.

### What does BB84 mean?

It is the four-state quantum key distribution protocol associated with Bennett and Brassard in 1984. Alice encodes bits in either the computational Z basis or the Hadamard-rotated X basis; Bob chooses a basis and later both keep positions where their basis choices match.

### How are the four signal states prepared?

`|0>` and `|1>` represent Z-basis bits. `H|0>=(|0>+|1>)/sqrt(2)=|+>` and `H|1>=(|0>-|1>)/sqrt(2)=|->` represent X-basis bits. The source implementation creates these statevectors explicitly.

### How does quantum measurement work here?

For state `psi`, computational-basis outcome `j` has probability `|psi_j|²`. The project sums and validates these probabilities, samples via an injected NumPy RNG, and projects/renormalizes the state after a measurement where needed.

### What does quantum noise represent?

Noise is a probabilistic quantum channel mapping a density matrix to a new density matrix. This project implements identity, depolarizing, amplitude damping, phase damping, thermal relaxation and generalized amplitude damping with explicit Kraus operators.

### Why use density matrices?

They represent mixed states and subsystems after discarding information, such as a local subsystem entangled with another system. Pure vectors alone cannot represent those reduced mixed states. Density matrices also support the implemented Kraus channel map.

### What do Kraus operators do?

They define a completely positive trace-preserving map `E(rho)=sum_i K_i rho K_i†`; trace preservation requires `sum_i K_i†K_i=I`. The implementation checks that condition and applies each matrix product explicitly.

### How is QBER calculated?

After basis reconciliation and sifting, it is the number of unequal Alice/Bob bits divided by the number of sifted test bits. The project also stores per-basis counts and uses the original abort convention.

### Why is the Wilson confidence interval used?

It expresses sampling uncertainty around a binomial error rate, including small samples and boundary estimates more reliably than the simple normal/Wald interval. The project keeps the original confidence and feasibility definitions.

### Why is a GAN used?

In this project the conditional generator maps observable conditions to a policy-shaped output, and the discriminator supplies an adversarial real/fake logit. This describes the implemented methodology; mathematical validation alone does not establish that GAN training improves research performance.

### What is the difference between the cGAN and QGAN here?

The cGAN transforms latent and condition vectors through classical dense layers. The hybrid QGAN maps them through classical encoders, a two-qubit parameterized statevector circuit and analytic probabilities, then a classical readout. Both produce the same masked policy format.

### Why does the quantum generator have two qubits?

The existing V4 source architecture fixes `n_qubits=2`, and the checkpoint/readout shape and wire sequence are built for exactly two. The from-scratch implementation preserves that design; it does not claim a new optimality rationale.

### What do the classical encoders do?

They map the 16-dimensional latent input and 2-dimensional scaled condition separately to two angles each using Linear layers and `pi*tanh`. The conditions are centered/scaled with stored buffers and clipped to `[-4,4]` first.

### What does the quantum circuit do?

It initializes `|00>`, applies one RY/RX data-encoding pair to each wire, then two trainable layers of RY/RZ rotations per wire and a CNOT from source wire 0 to 1. The CNOT-free variant omits those two entanglers only.

### How are quantum probabilities calculated?

The simulator applies explicit rotation/CNOT matrices to the four complex amplitudes and then squares their magnitudes. It does not sample the QGAN circuit measurement.

### What does the discriminator calculate?

It concatenates five policy values with two conditions, applies three spectral-normalized Linear layers of widths 128, 64 and 1, with LeakyReLU and dropout between hidden layers, and returns an un-sigmoided logit.

### Why spectral normalization?

In this model it parametrizes each discriminator Linear weight as `W/sigma` using power-iteration vectors. This states the actual source operation; no undocumented design rationale is assumed. Its state updates and VJP are tested against the Torch parametrization.

### How does backpropagation work?

The code propagates cotangents explicitly: Linear uses `dX=G W`, `dW=G^T X`, `db=sum(G)`; activation, LayerNorm, dropout, policy masks and spectral normalization each have corresponding VJPs. These are composed in reverse layer order.

### Why use parameter shift for the quantum circuit?

Each supported trainable gate is a Pauli rotation with a single occurrence in this circuit. Its probability derivative follows `[f(phi+pi/2)-f(phi-pi/2)]/2`. Classical chain rules then propagate from probability cotangents through readout/encoders. This statement is limited to the supported circuit structure.

### How does Adam work?

It maintains first and second gradient moments, applies bias correction, then updates each named parameter with the source epsilon and weight-decay convention. The manual update is checked against Torch on six fixed updates.

### Why is NumPy still used in a from-scratch implementation?

NumPy provides arrays, elementary math, matrix products, reductions and random-number generation. The project implements the higher-level quantum channels, protocol, statistics, layers, objectives, derivatives and optimizer itself rather than calling predefined framework algorithms.

### How was mathematical correctness checked?

With unit identities, analytic boundary cases, finite differences on smooth functions, Qiskit/Aer/PennyLane/PyTorch parity on fixed inputs, deterministic checkpoint forward comparisons, seeded stochastic tests with prespecified statistical criteria, full test suites and frozen-artifact hashes.

### Why preserve the original results?

The request was to address implementation transparency without changing methodology or existing evidence. Original datasets, checkpoints, results and the paper therefore remain read-only while the parallel NumPy implementation is reviewed.

### Were the original models retrained?

No. Only disposable synthetic models are initialized for demonstrations and controlled gradient/update tests.

### What limitations remain?

The absent QGAN V4 warm-start and selection checkpoint, missing trained no-entanglement checkpoint, and unmapped Torch optimizer states prevent full training-lineage reproduction. The project establishes neither a full historical training trajectory nor independent reproduction of the paper's research performance.
