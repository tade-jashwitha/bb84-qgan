# Scientific claims and limitations

## Supported statements

- The repository contains a tested, source-specific Python/NumPy implementation of the documented mathematical operations and seeded demos.
- Available mapped checkpoint forward values and controlled numerical/gradient/optimizer fixtures match their references within the recorded dtypes/tolerances.
- The frozen original simulated comparison and Phase 11 synthetic defensive benchmark have the values in the evidence inventory.
- For the Phase 11 task, observed QBER outperformed the tested learned estimators on test and held-out-condition groups.

## Claims explicitly not established

- No quantum advantage, improved generalization from quantum computation, or advantage over a fair/tuned classical model is established.
- No formal QKD security certification, composable key, privacy amplification, reconciliation, authentication protocol, or security theorem applicability is established.
- No independent hardware/site validation or external distribution-shift robustness is established.
- Full historical research training trajectory, missing QGAN selection checkpoint, or trained CNOT-free checkpoint is not independently reconstructed/available.
- No independent expert review or publication acceptance is claimed.

## Essential caveats

All project datasets and primary experiments are simulated. Historical datasets have overlap limitations and must not be pooled as independent replications. The two-qubit QGAN is classically simulated. Phase 11 held-out configurations stay in the generator's designed parameter support; the benchmark has one duplicated observed feature vector though no cross-partition feature ties. Wilson intervals are ordinary binomial confidence intervals, not composable QKD security bounds. The Phase 14 TLGR evaluator is synthetic-only, conditionally educational and always uncertified; the selected theorem's protocol premises are not verified. The original complete training trajectory has not been independently reconstructed. The trained CNOT-free checkpoint is unavailable.

## Language rules for reports and demonstrations

Say “empirical simulator result,” “synthetic demonstration,” “observed QBER,” or “conditional theorem arithmetic” as appropriate. Do not call a feasibility label a secure-key result, a Wilson interval a finite-key bound, or a benchmark score quantum advantage. Explain that NumPy is used as an elementary numerical dependency and that manually implemented means refers to the project's algorithmic operations, not absence of numerical libraries.
