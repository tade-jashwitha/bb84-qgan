# Phase 11 classical defensive baseline results

## Fixed task and protocol

The prediction target is the known Kraus-map expected mean QBER for benign channels. Each model receives the same 16 observed count/rate/interval features. There are 216 training, 54 validation, 54 untouched test, and 36 held-out-condition records. Test data did not select hyperparameters. Metrics use scenario-group bootstrap intervals (1,000 resamples, fixed seed 73). The three MLP initialization seeds are retained individually.

## In-range independent test groups

| Baseline | Parameters | MAE | RMSE | Bias | Group-bootstrap 95% interval for MAE |
|---|---:|---:|---:|---:|---:|
| Training constant prior | 0 | 0.08156 | 0.10606 | -0.06096 | [0.05510, 0.11391] |
| Direct observed QBER \(k/n\) | 0 | **0.00605** | **0.00999** | 0.00069 | [0.00364, 0.00861] |
| Ridge linear regression | 17 | 0.00704 | 0.01070 | -0.00061 | [0.00514, 0.00910] |
| Small MLP, mean across 3 seeds | 145 | 0.04297 | 0.06953 | -0.00514 | Seed-level values below |

The MLP test MAEs for seeds 11, 29, and 47 are 0.04916, 0.04815, and 0.03161. Each selected 900 epochs on validation. The direct observed estimate is the strongest point-estimation baseline; neither learned model improves it on the fixed test groups.

## Held-out channel-condition groups

The held-out set is a set of disjoint channel configurations within the same designed parameter support, not an external-site or stronger-noise extrapolation.

| Baseline | MAE | RMSE | Bias | Group-bootstrap 95% interval for MAE |
|---|---:|---:|---:|---:|
| Training constant prior | 0.07453 | 0.10847 | -0.02038 | [0.03775, 0.12649] |
| Direct observed QBER | **0.00550** | 0.00895 | 0.00236 | [0.00253, 0.00850] |
| Ridge linear regression | 0.00604 | 0.00896 | 0.00221 | [0.00382, 0.00840] |
| Small MLP, mean across 3 seeds | 0.03676 | 0.07124 | -0.00374 | Seed-level values below |

MLP held-out-condition MAEs for seeds 11, 29, and 47 are 0.04914, 0.03658, and 0.02456. This run does not justify adding a learned model to the statistical estimator.

## Uncertainty and costs

The direct observed-QBER Wilson interval covered the known simulator expectation in 52/54 test records (96.3%) and 35/36 held-out-condition records (97.2%). By signal count, test coverage was 13/14 (92.9%) at 512, 18/19 (94.7%) at 2,048, and 21/21 (100%) at 4,096. Held-out coverage was 11/11, 16/16, and 8/9 for those sizes. Mean interval widths decreased with sample size (test: 0.06063, 0.03337, 0.02635; held-out: 0.04806, 0.02479, 0.01516). These small denominators make the empirical coverage imprecise; intervals remain descriptive and are not security bounds.

The test-minus-training MAE generalization gaps are 0.04180 for the constant prior, 0.00003 for observed QBER, 0.00102 for ridge, and 0.02756 for the mean MLP result. Signed-error quantiles are retained in the baseline results JSON.

The direct and constant rules have zero trainable parameters; ridge has 17 and the MLP has 145. The final dataset simulation took about 9.5 CPU minutes in the recorded Windows/Python 3.11.9/NumPy 2.4.6 environment. Baseline fitting took 1.84 CPU seconds in the measured run; MLP training across the three selected seeds took 1.02 seconds. Per-partition inference timings are recorded in the JSON results. These timings are local measurements and should not be generalized to another system.

## Interpretation

Observed finite-sample QBER with its denominator and Wilson interval is adequate for this narrow simulator-defined expected-QBER estimation task. Learned baselines do not improve the direct statistic. No model identifies the physical source of error, establishes that an adversary is present or absent, or provides formal QKD security. The experiment concerns one simulator and a designed grid; external validation remains open.

Figures generated from the evaluated records:

- [Test MAE by baseline](../../results/defensive_v1/test_mae.png)
- [Wilson interval coverage by sample size](../../results/defensive_v1/interval_coverage.png)
