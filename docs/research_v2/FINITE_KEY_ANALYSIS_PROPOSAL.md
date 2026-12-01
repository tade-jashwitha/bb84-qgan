# Proposal: finite-key security analysis

## Why this is separate from the current Wilson label

The repository estimates empirical QBER and compares a Wilson interval with a configured budget. That is useful for its simulated feasibility convention. It does not implement a composable security proof, estimate a proof-specific phase-error bound, account for information disclosed in error correction, apply privacy amplification, or report a secret-key length. Low QBER alone does not establish unconditional security.

A future implementation must use an established published proof for a precisely specified BB84 protocol. Tomamichel, Lim, Gisin, and Renner (2012) is a candidate finite-key starting point; the exact theorem, constants, sampling model, and parameter allocation must be selected and verified by a quantum-cryptography researcher. This proposal does not derive or invent a proof.

## Protocol and assumptions to select first

Document the exact protocol before coding:
- ideal single-photon prepare-and-measure BB84 or a specified weak-coherent-pulse/decoy-state variant;
- basis-choice probabilities, which basis supplies key and which samples parameter estimation;
- authenticated classical communication and the authentication resource;
- trusted/untrusted source and detector model, source-state characterization, loss and detection-event handling;
- randomness assumptions, finite sample allocation, and allowed attack model (including the proof's treatment of coherent attacks);
- all smoothing, correctness, secrecy, and parameter-estimation failure parameters and how they compose.

The current source is an idealized qubit simulator with selected noise and single-pulse models. It does not model optical loss, decoy states, detector behavior, or a complete implementation security model. Its results therefore cannot be promoted directly into a deployed-device key-rate claim.

## Required observations and calculation stages

1. Preserve raw counts by basis and protocol stage: emitted rounds, detections, matched bases, test sample, key-generating sample, and bit errors. Counts must reconcile and be tied to a fixed session.
2. Apply the selected theorem's finite-sample random-sampling bound to estimate the relevant phase-error quantity from the parameter-estimation data. Do not substitute the observed bit QBER for phase error without a proof.
3. Compute a lower bound on extractable key length using the exact selected theorem, subtracting the measured error-correction leakage and its correctness verification cost, and including the theorem's finite-size and privacy-amplification terms.
4. Allocate the total composable security parameter among the theorem's secrecy, correctness, estimation, and smoothing terms exactly as specified by that proof.
5. Abort if protocol checks fail, if the bound is nonpositive, or if required assumptions/data are absent. Report “not assessed” rather than inventing a rate for unsupported configurations.
6. If key distillation is eventually implemented, verify the error-correction transcript and privacy-amplification hash procedure independently and account for every public message.

The exact key-length expression is theorem- and protocol-specific. The implementation should cite the theorem and parameter mapping in code/docs rather than transplant a generic formula.

## Applicability to current data

The JSON records contain test/key sizes, error counts, basis-resolved observations, a QBER estimate, and Wilson-derived feasibility fields. This may support a toy idealized finite-key calculation only after the protocol's sample-selection rules and basis mapping are verified. The records do not represent detection losses or a complete public error-correction transcript, and do not document an implemented privacy-amplification step. Existing empirical QBER and information values are not secret-key rates.

## Acceptance requirements for a later phase

Use a published security theorem with an independent review; include theorem assumptions and all epsilon parameters in a machine-readable configuration; cross-check a set of cases against a trusted independent implementation or published examples; test zero errors, small samples, boundary aborts, and nonpositive key bounds; and retain conservative failure behavior. Do not issue a security badge when assumptions fail. A finite-key number should never be inferred from the ML anomaly score.