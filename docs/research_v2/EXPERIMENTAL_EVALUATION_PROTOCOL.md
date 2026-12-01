# Phase 11 predeclared experimental evaluation protocol

## Primary endpoint

Predict the simulated benign channel's expected mean QBER \(q_*\) from the observed count/rate/interval features. Primary metric: mean absolute error (MAE) on independent scenario groups. Secondary metrics: RMSE, signed bias (prediction minus truth), scenario-group bootstrap 95% percentile interval for MAE, and empirical coverage/mean width of the observed 95% Wilson interval, overall and by transmitted-signal count. Coverage is assessed against the known simulator target. It is not formal security coverage.

## Partitions and tuning

Partitions are assigned by deterministic scenario group before any simulation result is generated: 12/3/3 groups per channel family for train/validation/test and 2 held-out channel-condition groups per family. All three simulation seeds for a scenario stay in its partition. All models receive the same observed features. Standardization uses training means and standard deviations only (zero-variance scales become 1). The constant prior uses the training target mean. Ridge settings are fixed in advance. MLP epochs are selected by validation MAE from the fixed grid for each of three fixed initialization seeds. Test and held-out-condition metrics are computed once after this selection. Held-out groups are disjoint configurations within the selected design support, not an external or stronger-noise test.

## Replication and uncertainty

Three independent simulation seeds per channel configuration capture finite-sampling variability. Three predetermined MLP seeds capture initialization/optimization variability. MAE uncertainty is summarized by resampling whole scenario groups (1,000 bootstrap draws; seed 73), not individual replicate records. MLP seed-level test results are all retained; no single best test result is selected. This is a simulator-based uncertainty summary, not uncertainty over real devices or sites.

## Compute and failed results

The generator reports elapsed CPU wall time; baseline fitting and inference costs are recorded. Parameter counts are analytical. Results and hashes are saved before documentation. The dataset, manifest, metrics and plots are retained even if a learner fails or underperforms. The historical attack-policy datasets, models, and paper are not read or modified. No quantum benchmarking is part of this phase.

## Decision rule

Direct empirical \(\hat q\) is sufficient for operational characterization if the learned models do not improve held-out group MAE and interval calibration in a stable way. Any apparent reduction in point error is bounded by the chosen simulator, grid, sample-size range, and repeated seeds. No result establishes channel attribution, adversary presence/absence, cryptographic security, or quantum advantage.
