# Proposal: defensive BB84 communication assessment

## Goal and boundary

The proposed module would help Alice and Bob assess communication reliability from their own authorized calibration and protocol observations. Its output is a cautious operational status with uncertainty, not an attribution of cause. It must not generate eavesdropping policies, optimize interference, configure an attack, or claim that the absence of an alarm proves security.

Keep this module independent of the existing cGAN/QGAN attack-policy research. A future dashboard must label the current research models as simulation-only research artifacts and must not place their outputs on a protective or key-release path.

## Inputs and outputs

A versioned, typed input record should contain:
- protocol and channel-model identifiers, calibration window, basis sampling policy, and sample counts;
- observed detections, sifted counts, errors by relevant basis, missing/invalid event counts, and timestamps;
- calibration estimates with their uncertainty and the exact instrument/session provenance;
- explicit protocol assumptions and the applicable finite-key profile, if one is selected.

A result should contain:
- QBER estimates and confidence intervals with sample counts and confidence level;
- trend or change-point flags over a declared monitoring window;
- data-quality and out-of-distribution indicators;
- a status such as **normal under configured assumptions**, **review**, **abort/inconclusive**, or **not assessable**;
- explanation, threshold source, model/version, and a reproducibility identifier.

Do not output “secure” from a QBER threshold alone. Distinguish reliability anomaly detection from the separately proven key-security statement.

## Proposed decision flow

1. Validate the observation schema, calibration age, missingness, and sample sufficiency.
2. Compute transparent per-basis rates and uncertainty using a selected statistical procedure. Preserve counts; do not report an interval without its denominator.
3. Compare the result to a predeclared baseline and protocol threshold. Treat a confidence interval that overlaps a threshold as inconclusive or review, not as a positive security result.
4. For streams, monitor for changes with a predeclared control-chart or change-point rule and control the false-alarm rate over repeated looks.
5. If a finite-key module is configured and its assumptions are satisfied, present its composable bound separately. Otherwise show “no finite-key assessment.”
6. Abstain when data quality, calibration, sample size, or model support is inadequate. A human operator owns any operational decision.

The current Wilson classifier can be a descriptive baseline, but it is not itself a proof-specific phase-error or secret-key calculation.

## Baselines and evaluation

Start with a threshold rule, binomial confidence bounds, and simple temporal statistics. Only then evaluate a classical calibrated classifier such as logistic regression, a decision tree, or a random forest. Use grouped train/validation/test splits by session, device, and channel configuration, and reserve an external test source if available.

Report sensitivity at a fixed false-alarm rate, false alarms per monitoring duration, precision/recall at a declared prevalence, Brier score and reliability plots, abstention coverage, detection delay, and performance under calibration drift. For continuous estimation, report bias, MAE/RMSE, and interval coverage. Include all seeds, data splits, training/tuning budget, and wall-clock cost. No classifier should be called a security proof.

An optional quantum model is a later benchmark question only. It should be considered after a realistic task and independent data exist, and only with tuned classical baselines, matched data access, clear compute/measurement accounting, and a circuit-free or classically simulable ablation.

## Threat model and safety constraints

The monitoring input is limited to authorized protocol telemetry and calibration. Treat model output as an advisory statistical indication, not attack identification. The module has no interface for generating or applying channel interventions. The assessment must state which noise models and assumptions it covers and must default to inconclusive outside that support.