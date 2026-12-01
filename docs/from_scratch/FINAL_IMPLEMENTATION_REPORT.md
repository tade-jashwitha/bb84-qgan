# Final implementation report

## Result

The project implements the existing BB84-QGAN mathematics and supported training steps in Python and NumPy, retaining the original Torch/Qiskit/PennyLane/SciPy code as a reference. It preserves the original data schema, architecture, parameter conventions, QBER/statistical definitions, and available checkpoint inference mapping. It does not claim to recreate the complete research training run or reproduce the paper's scientific conclusions independently.

## Architecture at a glance

- **BB84:** Alice encodes Z/X states; Bob measures in his basis; the engine applies the existing interaction model and configured channel, reconciles bases, computes sifted errors/QBER and conditional information.
- **Classical generator:** `z(16)` plus condition `c(2)` passes through two 128-wide Linear–LayerNorm–LeakyReLU–Dropout blocks. Three heads produce two family scores, two PIR parameters, and a normalized probe angle; masks create a five-value canonical policy.
- **Quantum generator:** Separate `16→2` and `2→2` classical encoders drive a two-qubit statevector circuit. Two variational layers each apply four trainable rotations and a directed CNOT. Four analytic probabilities plus two scaled conditions feed `6→32 tanh→5` readout. Default state has 437 trainable parameters.
- **Discriminator:** Seven input values (five policy plus two conditions) pass through spectral-normalized `7→128→64→1` Linear layers, with LeakyReLU/dropout after the first two, producing a raw logit.
- **Manual training:** Explicit VJPs, source-compatible hard/straight-through family gating, analytic parameter-shift at each circuit rotation, global clipping, and named Adam updates support controlled synthetic V5 steps.

The complete dimensions and executable flow are derived from source in [FINAL_SYSTEM_ARCHITECTURE.md](FINAL_SYSTEM_ARCHITECTURE.md). Equations/functions/tests are in [FORMULA_TO_CODE_MAPPING.md](FORMULA_TO_CODE_MAPPING.md).

## Dependency claim

Production package import and supported execution require Python 3.11+ and NumPy. Optional framework packages are used by reference tests and the read-only legacy checkpoint descriptor tool only. The exact final environments and import checks are reported in [VALIDATION_RESULTS.md](VALIDATION_RESULTS.md).

## Preservation and limitation

No existing model was retrained; frozen research result, dataset, checkpoint, and paper files remain unmodified. The missing QGAN warm-start and selection checkpoint, unavailable no-entanglement trained checkpoint, and unresolved historical optimizer-state mapping prevent complete training-lineage reconstruction. See [LIMITATIONS_AND_REPRODUCIBILITY.md](LIMITATIONS_AND_REPRODUCIBILITY.md).

## Faculty review

Start with [USER_GUIDE.md](USER_GUIDE.md), then run the ordered [demonstration guide](FACULTY_DEMONSTRATION_GUIDE.md). The central summary, numerical evidence, and viva answers are in [PHASE_9_REPORT.md](PHASE_9_REPORT.md), [VALIDATION_RESULTS.md](VALIDATION_RESULTS.md), and [FACULTY_VIVA_QUESTIONS.md](FACULTY_VIVA_QUESTIONS.md).
