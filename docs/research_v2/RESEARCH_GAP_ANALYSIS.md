# BB84-QGAN research gap analysis

## Research problem in the repository

The README frames the project as learning conditional policies for a simulated BB84 information-disturbance experiment. It motivates BB84 because the protocol turns certain interventions into measurable disturbance, and motivates a conditional GAN because the policy is conditioned on channel observations and a QBER budget. The hybrid QGAN replaces the classical generator with classical encoders, a small parameterized circuit, and a classical readout.

That is a research setup for simulation-based policy generation. It is not a deployed QKD security monitor, a proof of secrecy, or a quantum-computing speedup. The existing generator's information objective is about simulated Eve information; a larger value is not better security for Alice and Bob.

## What the repository demonstrates

| Area | Evidence in the checked repository | What it does not demonstrate |
|---|---|---|
| BB84 and channel mathematics | A source-specific simulator with ideal statevector/density operations, several channel maps, basis sifting, QBER, and selected Eve models | Physical-device behavior, all attack classes, or implementation security |
| Conditional GANs | A cGAN and a hybrid two-qubit QGAN produce the same source-shaped policy interface | That a GAN is necessary versus regression, search, or a rule-based method |
| QGAN forward and training mathematics | Two-qubit analytic probabilities, VJPs, parameter shift, and reference parity on stated fixtures | Hardware execution, asymptotic advantage, or superiority over a strong matched classical model |
| Stored model comparison | Eight channel conditions, ten trials per condition, 2,000 pulses per trial, and empirical outcomes from two frozen checkpoints | Generalization to new sites, devices, noise families, training seeds, or arbitrary protocols |
| Feasibility statistics | Wilson intervals and feasibility labels used under the repository's selected QBER-budget convention | A composable finite-key security statement or a distilled secret key |
| Reproducibility | Versioned datasets, seed fields, checkpoint hashes, reports, and frozen-artifact integrity | Complete optimizer-state migration or reconstruction of the full historical run |

## Research motivations: interpretation

BB84 is relevant because it gives a well-defined quantum communication protocol whose observable disturbance can be studied. A GAN is a proposed conditional policy generator; its presence is a modeling choice, not a result. A hybrid quantum-classical model is another candidate parameterization. It is scientifically meaningful to compare these choices only under a defined task, independent data, comparable optimization budgets, and uncertainty that reflects both training and evaluation variability.

The current problem is adversarial-policy research inside a controlled simulator. The proposed defensive module is a separate research question: can Alice and Bob detect reliability changes from their own observations, with calibrated uncertainty and conservative actions? The monitor must not use the existing attack-generating policy as its decision engine.

## Highest-priority gaps

1. **Evidence gap:** the current small two-qubit simulator is classically tractable. No quantum-hardware execution or quantum advantage is established.
2. **Comparison gap:** one cGAN and one QGAN checkpoint are compared, with a large parameter-count difference and a simulator runtime penalty. The stored CPU benchmark reports QGAN/cGAN latency ratios from about 5.1 to 448.7 depending on batch and mode. This does not control training compute, search budget, or repeated training seeds.
3. **Data gap:** the dataset is designed from a narrow simulated grid. It is not an independent sample of real channels or deployments.
4. **Security gap:** a Wilson upper bound against a configured budget is a statistical feasibility convention, not phase-error estimation under a composable proof.
5. **Lineage gap:** the QGAN warm-start named by its checkpoint metadata and the separate selection-manifest checkpoint are absent; optimizer state equivalence and a resumed trajectory are unverified.
6. **Document gap:** no manuscript file or bibliographic database is available in this checkout. The README describes a manuscript in preparation, so claims cannot be assessed against a submitted paper.

## Questions worth pursuing

- On independent channel observations, do simple statistical alarms already provide the required sensitivity and false-alarm control?
- Does a classical model improve on those predeclared statistical baselines after calibration and distribution-shift testing?
- Can a selected published finite-key theorem be applied to the exact protocol and data fields after accounting for its assumptions, sample size, and reconciliation leakage?
- Only if a meaningful defensive task remains after those steps: does a hybrid model improve a predeclared metric at a matched evaluation and compute budget, with no claim beyond that task?

## Verified facts versus proposals

Verified repository facts are summarized in REPRODUCIBILITY_AUDIT.md and DATASET_QUALITY_AUDIT.md. The defensive module, independent dataset, finite-key integration, benchmark gates, and interface described elsewhere in this directory are proposals. None has been implemented or experimentally evaluated.