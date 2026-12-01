# Phase 13 defensive assessment mathematics

All estimates use observed counts directly. There is no learned predictor.

## Overall observed QBER

For k = observed_error_count among n = compared_bits:

$$
\\widehat q = k/n, \\qquad 0\\le k\\le n,\\; n>0.
$$

This is the empirical bit-error proportion. When n=0 no estimate exists and output is null. When k=0 and n>0, the estimate is zero but uncertainty is nonzero. Code mapping: engine.assess_observation, metrics.observed_qber; denominator validation: schema.parse_observation.

## Sifting efficiency

$$
\\eta_{\\rm sift}=N_{\\rm sift}/N_{\\rm tx},\\qquad
N_{\\rm tx}\\ge1,\\;0\\le N_{\\rm sift}\\le N_{\\rm tx}.
$$

This is the observed fraction of transmitted signals retained after sifting, not a detector-efficiency estimate. Code mapping: engine.assess_observation, metrics.sifting_efficiency.

## Wilson score interval

For confidence C in {0.90, 0.95, 0.99, 0.999}, the project-owned wilson_interval(k,n,C) computes:

$$
\\widetilde q=\\frac{\\widehat q+z^2/(2n)}{1+z^2/n},\\qquad
\\delta=\\frac{z}{1+z^2/n}
\\sqrt{\\frac{\\widehat q(1-\\widehat q)}{n}+\\frac{z^2}{4n^2}},
\\qquad
[L,U]=[\\max(0,\\widetilde q-\\delta),\\min(1,\\widetilde q+\\delta)].
$$

Here z=Phi^(-1)((1+C)/2) is the standard-normal critical value computed by project-owned distribution routines; n>0 and 0<=k<=n. The interval remains in [0,1] and non-degenerate at zero or all errors. Width is U-L. This is a descriptive binomial interval, not a confidence bound against arbitrary adversarial behavior and not a composable QKD security bound. Code mapping: from_scratch.statistics.confidence.wilson_interval; this verified function is reused without duplicating its algorithm.

The additional descriptive plug-in standard error is:

$$
\\widehat{SE}=\\sqrt{\\widehat q(1-\\widehat q)/n}.
$$

It is context only and does not determine classification.

## Basis-specific statistics and contrast

For basis b in {X,Z}, with k_b errors among n_b compared bits:

$$
\\widehat q_b=k_b/n_b,\\quad n_b>0.
$$

Each rate has its own Wilson interval. A rate is null when that basis has zero observations. If both basis counts are positive:

$$
\\widehat\\Delta=\\widehat q_Z-\\widehat q_X,\\qquad
I_\\Delta=[L_Z-U_X,\\;U_Z-L_X].
$$

For the contrast, each component Wilson interval uses confidence 1-(1-C)/2. By Bonferroni, the combined interval has coverage at least C under the component interval model. This is a conservative descriptive contrast, not a phase-error estimate. Basis counts and errors must exactly reconcile with overall totals. Code mapping: engine._basis_report and schema.parse_observation.

## Classification rule

Let [L,U] be the Wilson interval, B the explicitly configured application limit, and m the descriptive minimum count (default 30):

1. If n<m, status is insufficient_observations.
2. Otherwise, if B is absent, status is inconclusive.
3. If U<=B, status is within_configured_limit.
4. If L>B, status is elevated_observed_disturbance.
5. Otherwise the interval overlaps B and status is inconclusive.

B is finite in [0,1]; there is no default. Equality at U is within limit; equality at L remains inconclusive. Classification assesses compatibility with an application limit only. Invalid input is rejected before classification. Code mapping: engine.assess_observation.

## Security interpretation

No phase-error bound, smooth min-entropy, reconciliation leakage, authentication budget, privacy amplification, or finite-key formula is included. Wilson intervals are not composable security bounds. The Phase 12 TLGR theorem remains a conditional planning target and is not implemented. No secure final secret-key length is established.
