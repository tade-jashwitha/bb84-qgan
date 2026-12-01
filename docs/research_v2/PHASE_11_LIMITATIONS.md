# Phase 11 limitations

- All observations are synthetic and come from one BB84/quantum-engine implementation; there is no physical QKD device, independent simulator, external site, or field calibration.
- The designed channel grid is not a probability model for deployment. Held-out groups are disjoint channel configurations within the selected parameter support, not a stronger-noise extrapolation or external validation set.
- The target is a channel-map expected bit error rate, not phase-error estimation, secret-key length, threat attribution, or a security decision.
- Wilson intervals assume binomial sampling for this descriptive use. They do not account for all protocol adaptivity and are not composable finite-key bounds.
- Basis sampling and sifting are simulated ideally. Loss, detector/source flaws, dark counts, drift, error-correction leakage, authentication, and privacy amplification are absent.
- Repeated identical sufficient-statistic feature vectors can occur naturally across independent runs. Their frequency and cross-partition count are reported; distinct seeds and group assignments are preserved.
- Three simulation seeds per scenario and three MLP initializations are modest. The MLP has a small fixed tuning grid and is not evidence of a broad model search.
- The target expectation is known analytically from the simulator. Consequently this benchmark evaluates recovery of a simulator quantity; a physical deployment target would itself require calibration and uncertainty.
- Existing legacy datasets have overlapping sample IDs and remain frozen and excluded. Phase 11 cannot repair or retrospectively make those data independent.
- No adversary policy or attack model is generated, optimized, classified, or evaluated. The results make no claim that observed ordinary-channel statistics prove an adversary's presence or absence.
