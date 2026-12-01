# Phase 4: Statistics and Dataset Mathematics

This phase adds framework-independent confidence and benchmark statistics plus a read-only JSON/data path. It consumes Phase 1–3 APIs and does not generate or alter research records.

## Statistical procedures

The standard normal CDF is \(\Phi(x)=\tfrac12\operatorname{erfc}(-x/\sqrt2)\). The inverse uses the Acklam piecewise rational approximation for the lower tail and central region, symmetry \(\Phi^{-1}(p)=-\Phi^{-1}(1-p)\), and up to three Newton steps

\[
x_{j+1}=x_j-\frac{\Phi(x_j)-p}{\phi(x_j)},\quad
\phi(x)=e^{-x^2/2}/\sqrt{2\pi}.
\]

Refinement stops when the step is at most (2\times10^{-15}), or is rejected if the tail PDF makes it numerically unstable; the rational result remains the fallback. Two-sided confidence critical values are obtained from the tail probability \(\alpha/2=(1-c)/2\), avoiding the loss from forming a nearly-one CDF argument. This replaces the source's SciPy `erfinv` call for non-precomputed confidence levels. The exact source critical constants at 90%, 95%, and 99% are reproduced to numerical precision by the inverse calculation.

Wilson score intervals preserve the source formula. For (\hat p=k/n\) and the two-sided normal critical value (z\),

\[
C=\frac{\hat p+z^2/(2n)}{1+z^2/n},\quad
M=\frac{z}{1+z^2/n}\sqrt{\frac{\hat p(1-\hat p)}n+\frac{z^2}{4n^2}},\quad
[L,U]=[\max(0,C-M),\min(1,C+M)].
\]

The exact boundary rules (L=0) for (k=0) and (U=1) for (k=n) remain. Empty binomial samples remain invalid (the generator rejects fewer than one test bit). Feasibility remains **Feasible** iff (U\le Q_{budget}), **Infeasible** iff (L>Q_{budget}), and otherwise **Indeterminate**. Protocol abort remains a separate strict sample rule: abort iff (QBER_{test}>Q_{budget}).

`evaluate_binomial_qber(k, n, q_budget, confidence)` composes these unchanged operations for a measured test sample: it reports the empirical rate (k/n), Wilson bounds and classification, plus the independent strict abort flag. It rejects `n < 1` and invalid error counts rather than defining a value for an empty test sample. `empirical_outcome_stats` separately summarizes observed pass/abort counts with the same Wilson construction; it rejects empty outcome sequences.

For paired comparisons, the mean and sample standard deviation of differences use (\bar d=n^{-1}\sum d_i) and (s_d=\sqrt{\sum(d_i-\bar d)^2/(n-1)}); (t=\bar d/(s_d/\sqrt n)). The two-sided Student-t tail is calculated as

\[
p=I_{\nu/(\nu+t^2)}(\nu/2,1/2),\qquad \nu=n-1,
\]

where the regularized incomplete beta (I_x(a,b)) uses a modified Lentz continued fraction (tolerance (3\times10^{-14}), at most 300 iterations). Student-t quantiles use a bracketed bisection (relative/absolute tolerance (2\times10^{-13}), at most 160 iterations). The confidence interval and effect size preserve the source calculations. Wilcoxon uses `zero_method="wilcox"`: zero differences are removed; nonzero absolute ties receive average ranks. For at most 50 nonzero pairs the exact sign-permutation distribution is accumulated by integer subset-sum dynamic programming on doubled midranks. Above 50, the benchmark's tie-corrected normal approximation is used without continuity correction. The source benchmark's zero-variance shortcut (t=0, p=1, CI at the mean, Wilcoxon statistic null) is retained.

## Dataset schema and transformations

The reader accepts schema version `1.0.0`, preserving the container metadata and dictionaries for every record. Each record contains identifiers and attack family/parameters, `condition`, `raw_observation`, `derived_evaluation`, and `metadata`. Optional condition calibration values retain source defaults; condition `partition` may be absent/null. The source container defaults missing `records`, `hardware_info`, and `summary_statistics` to empty values; this reader retains the empty records and metadata defaults, then checks that declared and actual record counts agree. Required record measurements and provenance are validated; malformed or non-finite values, invalid labels, duplicate sample IDs, inconsistent totals, and invalid partition tags are rejected with a path-specific validation error.

Features preserve reference order and float32 model inputs:

* Condition input (c=[Q_{budget},\gamma_{noise\_hat}]\in\mathbb R^2); ground-truth (p_{depol}) and (q_{env}) are not inputs.
* Policy target (a=[w_{PIR},w_{Probe},w_{PIR}\alpha,w_{PIR}\beta,w_{Probe}\theta_{norm}]\in\mathbb R^5), with (\theta_{norm}=\operatorname{clip}((4/\pi)\theta_E,0,1)\).
* Info gain is retained as a float32 `(N,1)` signal and sample weight is (w_i=\exp(I_{AE,i}/\tau_I)\), where the source floor is \(\tau_I\ge10^{-4}\). Stable log shifting is used only when direct weights overflow/underflow; the normalized sampling probabilities are unchanged.

Condition modes are raw/identity, z-score, and min-max. Z-score uses ((c-\mu)/\sigma); min-max uses ((c-min)/(max-min)). Standard deviation is population (`ddof=0`). The source epsilon floor (10^{-6}) is applied to standard deviations and min-max ranges. No input clipping is performed. The default serialized/checkpoint values remain the fixed C01–C16 training constants. Explicit fitting uses only records with partition `train`; it never reads validation or test rows.

The partition loader does not resplit. It preserves the JSON partition field at condition level and verifies no sample or condition group crosses train, validation, and test. The dataset view keeps only the requested partition, filters to the stored `Feasible` label by default, and excludes Null records by default for partitioned training/validation/test views. An unpartitioned view defaults to include Null. Training weighted sampling uses replacement and exactly `len(train)` draws, matching the source sampler; validation and test batches remain sequential. Batch iteration keeps the final incomplete batch by default and exposes fixed indices for parity checks.

## Frozen dataset inventory and sensitivity

The files `full_training_dataset.json` and `full_training_dataset_v2.json` were read without writing. Their actual counts and partition group sizes are recorded in [PHASE_4_REPORT.md](PHASE_4_REPORT.md). The fixed C01–C16 defaults intentionally remain separate from fitting on v2's expanded 40-condition training partition; the latter produces new train-only statistics when explicitly requested.

The Phase 3 QBER gap is an aggregate stochastic difference between independent sample paths. Reapplying it as a fixed offset to each existing frozen test rate is a sensitivity scenario, not an estimated number of actual label changes. On identical ((k,n,Q_{budget})) inputs, the manual and reference Wilson intervals and all frozen feasibility labels match exactly; only an actual change in observed sample error counts can move a record across a confidence threshold.
