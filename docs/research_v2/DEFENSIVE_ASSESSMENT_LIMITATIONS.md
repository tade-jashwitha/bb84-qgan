# Phase 13 defensive assessment limitations

- The package reports observed disturbance and descriptive binomial uncertainty. It does not establish why errors occurred or identify an adversary.
- A configured reliability limit is application-specific. There is no default, and it is not a QKD security threshold.
- The 30-bit minimum is a transparent descriptive classification floor, not a proof sample-size condition. Small samples return insufficient; intervals overlapping the limit return inconclusive.
- Wilson intervals assume a descriptive binomial model and do not cover arbitrary adaptive protocol behavior. They are not composable security bounds.
- Basis-specific bit errors and their difference do not bound phase errors.
- No finite-key secret length is computed. Phase 12 TLGR remains conditional planning work; required assumptions are not established for the current simulator.
- The schema does not model source/detector imperfections, losses, calibration, reconciliation leakage, authentication, privacy amplification, a complete session transcript, or side channels.
- Provenance and mode are user declarations, not authenticated facts; instrument calibration is not checked.
- Phase 11 compatibility uses one synthetic simulator and fixed parameter support. It demonstrates formula consistency here, not deployment performance, external generalization, or guaranteed coverage.
- Illustrative limits 0.05 and 0.10 are not universal thresholds and were not chosen from test performance.
- No learned predictor substitutes for proof inputs. No GAN or QGAN is imported or used.
- Expert QKD/cryptography and application-domain review is required before operational use. This is a research assessment component, not a production key-release control.
