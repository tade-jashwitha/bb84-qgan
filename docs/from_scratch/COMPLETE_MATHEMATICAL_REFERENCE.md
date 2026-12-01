# Complete mathematical reference and component status

This describes the implementation that is in the repository. “Verified” means the named mathematical path has unit/reference tests; it does not mean the entire physical experiment was rerun. Function names link through the source and [formula map](FORMULA_TO_CODE_MAPPING.md). The exhaustive module/class/function inventory is [PRODUCTION_API_INVENTORY.md](PRODUCTION_API_INVENTORY.md).

## Quantum mathematics

| Required item | Status and evidence |
|---|---|
| I, X, Y, Z, H, RX, RY, RZ and CNOT matrices | **Implemented and verified.** Constructors/constants are in `quantum/gates.py`; unitary action, randomized sequences and reference comparisons are tested in `test_gates.py`, `test_statevector.py`, `test_reference_parity.py`. |
| State initialization and evolution | **Implemented and verified.** Little-endian wire indices, paired amplitude update, one-/two-qubit gates, and normalized states; tests include basis, Bell, gate sequences and Qiskit parity. |
| Born probabilities and measurement/collapse | **Implemented and verified.** Probability normalization and injected-RNG categorical measurement are tested, including empirical distribution checks. RNG strings are not expected to match Qiskit. |
| Pure/mixed density construction and unitary evolution | **Implemented and verified.** Direct outer products and `U rho U†`; density tests cover trace, Hermiticity, positivity, probabilities and Bell states. |
| Partial trace | **Implemented and verified** for tested supported systems, including product/Bell states and Qiskit reduced-state parity. |
| Hermiticity and trace | **Implemented and verified** by elementwise matrix checks and trace sums. |
| Positivity | **Implemented with a dimension limit.** Closed-form 2×2 principal-minor checks and permutation-determinant principal-minor checks are available through dimension 4. Dimension above 4 is explicitly rejected; no eigensolver fallback exists. |

## Quantum noise

| Required item | Status and evidence |
|---|---|
| Identity, depolarizing, amplitude-damping, phase-damping maps | **Implemented and verified** at boundaries and against Qiskit/Aer density maps. |
| Thermal relaxation and generalized amplitude damping | **Implemented and verified with stated model assumptions.** Kraus construction separates energy relaxation from residual phase decay; tests cover T2/T1 regimes, equilibrium populations, zero-time and Aer SuperOp parity. |
| Kraus completeness and channel application | **Implemented and verified.** Checks `sum K†K=I`; applies `sum K rho K†` including local wires and composed/sequential channels. |
| Combined channel evolution | **Implemented and verified.** Original order is depolarizing, then amplitude damping, then phase damping. The original approximate compound QBER field formulas are preserved rather than replaced by a new physical model. |

## BB84 protocol

| Required item | Status and evidence |
|---|---|
| Alice preparation and Bob basis measurement | **Implemented and verified.** Z states and H-rotated X states, Born sampling and supplied-RNG paths are exercised against Qiskit fixtures. |
| Existing Eve models | **Implemented and verified for the source models:** probabilistic intercept/resend, Fuchs–Peres–Brandt probe/joint-density model, and controlled rotation. This is not a claim about arbitrary attack strategies. |
| Noise placement | **Implemented and verified** for transit, before Eve, and after-Eve placement supported by the source engine; deterministic and sampled placement checks exist. |
| Reconciliation, sifting, QBER, information | **Implemented and verified.** Fixed-input cases match exactly; conditional mutual information uses the source's empirical definition. |
| Abort behavior | **Implemented and verified** at empty-key and budget boundaries with the source's test-QBER/threshold convention. |

## Statistics and dataset processing

| Required item | Status and evidence |
|---|---|
| Normal CDF/quantile; Student-t CDF/quantile; incomplete beta | **Implemented and verified** against SciPy fixtures at documented float64 errors. The quantile routines use source-specific bounded iterative methods, not a general statistical package. |
| Wilson interval and feasibility/abort definitions | **Implemented and verified.** Center, endpoints and margins reproduce every frozen record; feasibility labels agree exactly on both available datasets. |
| Paired t/CI/effect summary and Wilcoxon signed-rank | **Implemented and verified for the current scalar paired benchmark contract.** Tie/zero and exact/asymptotic rules match source behavior. Not a replacement for all of SciPy. |
| Dataset schema/features/normalization | **Implemented and verified.** Schema 1.0.0 only; canonical condition `(budget, estimated noise)` and five-element policy mapping; fixed normalization and training-only fitting are tested. |
| Partitions/weighted sampling/batches | **Implemented and verified.** Existing partition labels are preserved; tests cover leakage, sampling weights, fixed batch parity and 100,000-draw frequency criteria. |

## Neural networks and training mathematics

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

## Software integration

| Required item | Status and evidence |
|---|---|
| Configuration and named random streams | **Implemented and verified** with strict dataclasses, JSON round-trip tests and separate `SeedSequence` child streams. Calls that omit RNG/seed use NumPy's nondeterministic default and must not be treated as reproducible runs. |
| JSON+NPZ checkpoint integrity and model state | **Implemented and verified** for the new NumPy format: hash/manifest/dtype/shape checks, numeric arrays only, `allow_pickle=False`, model/buffer/Adam round-trip, no-overwrite, tamper rejection. It does not deserialize Torch files. |
| CLI, reproducible examples, NumPy-only execution | **Implemented and verified** for the documented demo/verify commands in an isolated Python+NumPy environment. Framework validation runs separately in tests. |

## Overall boundary

The source-specific mathematical path is complete for the stated project. Positivity above dimension 4, arbitrary high-qubit simulation, arbitrary statistical APIs, arbitrary attack optimization, historical full-run reconstruction, and independent reproduction of research performance are outside this implementation. A pass here establishes tested mathematical/forward/update equivalence under each documented fixture, not new research findings.
