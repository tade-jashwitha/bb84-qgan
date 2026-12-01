# Defensive Assessment

This consolidated reference replaces multiple development-era documents. Original local copies are preserved in the organization worktree but are not included as separate public files.


## Phase 13 defensive assessment API and CLI

### Python API

    from from_scratch.defensive_assessment import parse_observation, assess_observation

    record = {
        "schema_version": "1.0",
        "transmitted_count": 500,
        "sifted_count": 250,
        "compared_bits": 200,
        "observed_error_count": 2,
        "confidence_level": 0.95,
        "reliability_limit": 0.05,
        "provenance": "synthetic example",
        "mode": "simulation",
        "basis_counts": {
            "X": {"compared_bits": 100, "error_count": 1},
            "Z": {"compared_bits": 100, "error_count": 1}
        }
    }
    report = assess_observation(parse_observation(record))

The library default minimum_compared_bits=30 is descriptive only and may be overridden. The reliability limit is never inferred or defaulted. ObservationValidationError reports schema, type, range, and reconciliation errors.

### Version 1.0 input fields

| Field | Type/domain | Required | Meaning |
|---|---|---:|---|
| schema_version | string exactly 1.0 | yes | Input contract version |
| transmitted_count | integer, at least 1 | yes | Signals sent |
| sifted_count | integer from 0 to transmitted | yes | Signals retained after basis sifting |
| compared_bits | integer from 0 to sifted | yes | Bits actually compared for errors |
| observed_error_count | integer from 0 to compared | yes | Errors among compared bits |
| confidence_level | one of 0.90, 0.95, 0.99, 0.999 | yes | Wilson interval confidence |
| provenance | non-empty string | yes | User-supplied source description |
| mode | simulation or observation | yes | Data-origin declaration; not independently verified |
| reliability_limit | finite number in [0,1] or null | no | Application-specific comparison; no default |
| basis_counts | exactly X and Z, with compared_bits and error_count | no | Basis summaries; both totals must match overall counts |

Unknown fields are rejected. Future observation quantities require an explicit schema change. Zero compared_bits is permitted; QBER and interval are null and status is insufficient. Positive observations with zero errors yield QBER zero and a nonzero Wilson upper endpoint.

### Report field meanings

- observation: validated input values; count fields are counts and rates are unitless proportions.
- metrics.observed_qber: errors divided by compared bits, with numerator and denominator.
- metrics.sifting_efficiency: sifted signals divided by transmitted signals.
- metrics.wilson_interval: endpoints, width, confidence, and method.
- metrics.descriptive_standard_error: binomial plug-in standard error, context only.
- metrics.basis_specific: rates/intervals and optional Z-minus-X contrast.
- sample_sufficiency: count and descriptive floor.
- classification: within_configured_limit, inconclusive, elevated_observed_disturbance, or insufficient_observations.
- missing_or_unsupported_inputs: absent optional fields and relevant uncollected information.
- security_limitations: machine-readable security boundary and review flags.
- provenance: origin mode, source string, and selected direct estimator.

Invalid inputs do not produce an assessment. The CLI prints a validation error to stderr and exits with code 2.

### CLI commands

From the research worktree root:

    python -m from_scratch.defensive_assessment demo
    python -m from_scratch.defensive_assessment demo --output demo_report.json
    python -m from_scratch.defensive_assessment assess path\\to\\observations.json
    python -m from_scratch.defensive_assessment assess path\\to\\observations.json --minimum-compared-bits 50

demo emits fixed synthetic within-limit, inconclusive, and insufficient examples. assess accepts one JSON object or a non-empty array. --output writes deterministic sorted JSON locally; otherwise output goes to stdout. There is no live communication, network, device, attack, or model-training functionality.

### Example interpretation

The example input produces QBER 0.01 and sifting efficiency 0.5; rates and interval are calculated dynamically. The report states finite-key certification=false and secure final key length established=false. It does not emit a security score or probability of security.


## Phase 13 defensive assessment architecture

### Scope

The isolated package at from_scratch/defensive_assessment summarizes observed communication counts and descriptive sampling uncertainty. It reuses the project-owned Wilson implementation and imports no GAN, attack engine, quantum framework, SciPy, or scikit-learn.

    local JSON record
          |
          v
    strict versioned schema ---- invalid --> validation error, no report
          |
          v
    direct observed statistics + project Wilson interval
          |
          +--> optional basis summaries and Z-minus-X descriptive interval
          |
          v
    configured limit + interval + sample-count rule
          |
          v
    deterministic JSON assessment report

The assessment has no network or live-device interface. Its CLI operates on fixed synthetic examples or a user-supplied local JSON record. It does not select, configure, optimize, or run attacks, and outputs are not optimization targets.

### Module responsibilities

- schema.py: schema version, typed immutable records, strict count/probability/provenance/mode validation, optional basis-total consistency, JSON parsing.
- engine.py: direct QBER, sifting efficiency, Wilson intervals, precision fields, basis-specific rates and contrast, descriptive status, explicit proof boundary.
- cli.py and __main__.py: local-only demo and file assessment, validation errors to stderr, stable JSON output.
- experiments/evaluate_phase13_assessment.py: read-only compatibility evaluation against Phase 11 data, writing only a new Phase 13 result.

### Data flow and fail-closed behavior

Transmitted, sifted, compared, and error counts remain separate. Zero compared bits yields null QBER/interval and insufficient_observations; it is never rewritten as a zero-error estimate. Missing required fields, unsupported fields, invalid values, and inconsistent totals produce a validation error and no report. Missing optional basis counts or reliability limit are explicitly surfaced.

The 30-compared-bit floor is a descriptive convention. Callers can change it explicitly. It does not mean 30 bits are sufficient for parameter estimation or security. The reliability limit has no default: without a user-configured value, an otherwise sufficient record is inconclusive.

### Stability and extension contract

Schema version 1.0 is strict. Future fields or semantics require a documented version change. Reports have their own assessment version. Frontends should follow DEFENSIVE_ASSESSMENT_API.md and preserve nulls, counts, units, and limitations rather than infer omitted data.


## Phase 13 defensive assessment limitations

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


## Phase 13 defensive assessment mathematics

All estimates use observed counts directly. There is no learned predictor.

### Overall observed QBER

For k = observed_error_count among n = compared_bits:

$$
\\widehat q = k/n, \\qquad 0\\le k\\le n,\\; n>0.
$$

This is the empirical bit-error proportion. When n=0 no estimate exists and output is null. When k=0 and n>0, the estimate is zero but uncertainty is nonzero. Code mapping: engine.assess_observation, metrics.observed_qber; denominator validation: schema.parse_observation.

### Sifting efficiency

$$
\\eta_{\\rm sift}=N_{\\rm sift}/N_{\\rm tx},\\qquad
N_{\\rm tx}\\ge1,\\;0\\le N_{\\rm sift}\\le N_{\\rm tx}.
$$

This is the observed fraction of transmitted signals retained after sifting, not a detector-efficiency estimate. Code mapping: engine.assess_observation, metrics.sifting_efficiency.

### Wilson score interval

For confidence C in {0.90, 0.95, 0.99, 0.999}, the project-owned wilson_interval(k,n,C) computes:

$$
\\widetilde q=\\frac{\\widehat q+z^2/(2n)}{1+z^2/n},\\qquad
\\delta=\\frac{z}{1+z^2/n}
\\sqrt{\\frac{\\widehat q(1-\\widehat q)}{n}+\\frac{z^2}{4n^2}},
\\qquad
[L,U]=[\\max(0,\\widetilde q-\\delta),\\min(1,\\widetilde q+\\delta)].
$$

Here z=Phi^(-1)((1+C)/2) is the standard-normal critical value computed by project-owned distribution routines; n>0 and 0<=k<=n. The interval remains in [0,1] and non-degenerate at zero or all errors. Width is U-L. This is a descriptive binomial interval, not a confidence bound against arbitrary adversarial behavior and not a composable QKD security bound. Code mapping: from_scratch.statistics.confidence_intervals.wilson_interval; this verified function is reused without duplicating its algorithm.

The additional descriptive plug-in standard error is:

$$
\\widehat{SE}=\\sqrt{\\widehat q(1-\\widehat q)/n}.
$$

It is context only and does not determine classification.

### Basis-specific statistics and contrast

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

### Classification rule

Let [L,U] be the Wilson interval, B the explicitly configured application limit, and m the descriptive minimum count (default 30):

1. If n<m, status is insufficient_observations.
2. Otherwise, if B is absent, status is inconclusive.
3. If U<=B, status is within_configured_limit.
4. If L>B, status is elevated_observed_disturbance.
5. Otherwise the interval overlaps B and status is inconclusive.

B is finite in [0,1]; there is no default. Equality at U is within limit; equality at L remains inconclusive. Classification assesses compatibility with an application limit only. Invalid input is rejected before classification. Code mapping: engine.assess_observation.

### Security interpretation

No phase-error bound, smooth min-entropy, reconciliation leakage, authentication budget, privacy amplification, or finite-key formula is included. Wilson intervals are not composable security bounds. The Phase 12 TLGR theorem remains a conditional planning target and is not implemented. No secure final secret-key length is established.


## Phase 11 defensive baseline architectures

### Task

Estimate the exact simulated mean QBER \(q_*\) of a benign channel using only the observed 16-dimensional count/rate/interval vector. The channel parameters, category and \(q_*\) are evaluation labels. The task does not classify threats or infer whether an adversary exists.

### Minimum comparisons

1. **Constant prior:** training-set mean \(\bar q_*\); zero trainable parameters.
2. **Observed-statistic baseline:** use \(\hat q=k/n\) directly; zero trainable parameters. Its nominal statistical assumption is independent Bernoulli sifted errors with a stationary channel. This transparent estimator is the primary reference.
3. **Ridge linear regression:** 16 features plus intercept, trained with full-batch MSE gradient descent. The objective is \(L=(2m)^{-1}\|Xw+b-y\|_2^2+(\lambda/2)\|w\|_2^2\); gradient \(X^T(Xw+b-y)/m+\lambda w\), with no penalty on the intercept. Features are standardized using training-only mean and standard deviation. \(\lambda=0.001\), learning rate 0.03, 1,200 updates.
4. **Small MLP:** 16→8 ReLU→1 linear output (145 trainable parameters). MSE backpropagation, explicit Adam updates (\(\beta_1=.9,\beta_2=.999,\epsilon=10^{-8}\)), learning rate .006. Width and learning rate are fixed. Epoch count is selected from {150, 400, 900} by validation MAE separately for three predetermined initialization seeds (11, 29, 47). No framework optimizer is used.

The direct baseline and regression models share identical observed features; hidden channel truth is never passed to a model. Predictions are clipped to [0,1] only for evaluation. Training/validation/test use the same fixed records and group split for every model. There is no model tuning on the test partition.

### Parameter and cost accounting

The constant and direct baselines have 0 trainable parameters. Ridge has 17 coefficients. The MLP has \(16\times8+8+8\times1+1=145\) parameters. Wall-clock times are recorded by the runner for generation, fitting and inference on the execution CPU; they are environment-specific, not portable performance claims.

### Interpretation

For the MLP, Z₁ = XW₁ + b₁, H = max(0, Z₁), and ŷ = HW₂ + b₂. The loss is L = m⁻¹ Σᵢ(ŷᵢ − yᵢ)². With output error δ₂ = 2(ŷ − y)/m, the gradients are ∇W₂ = Hᵀδ₂, ∇b₂ = Σᵢδ₂, δ₁ = (δ₂W₂ᵀ) ⊙ 1[Z₁ > 0], ∇W₁ = Xᵀδ₁, and ∇b₁ = Σᵢδ₁. For each parameter gradient gₜ, Adam uses mₜ = .9mₜ₋₁ + .1gₜ, vₜ = .999vₜ₋₁ + .001gₜ², bias-corrected m̂ₜ = mₜ/(1 − .9ᵗ), v̂ₜ = vₜ/(1 − .999ᵗ), and update θₜ = θₜ₋₁ − .006m̂ₜ/(√v̂ₜ + 10⁻⁸). These operations are implemented directly with NumPy.

The confidence interval around observed QBER is a sample-uncertainty description, not a prediction guarantee and not a QKD proof. The simulated channel map gives a known target; real channels may drift or violate the stationary Bernoulli assumption. A model that predicts \(q_*\) cannot attribute its cause. Category labels are deliberately not learned because the same observed QBER can arise from different ordinary channels and QBER alone does not identify mechanism.


## Phase 11 defensive synthetic dataset specification

### Purpose and boundary

Dataset `bb84-defensive-channel-v1` (schema version **1.0.0**) supports a narrow defensive task: estimate the expected mean QBER of an ordinary, benign channel from Alice/Bob's finite observed BB84 counts. All records are simulated with the repository's verified NumPy quantum channel and BB84 engine. No attack model, policy label, intervention, or attack-optimization target is used. This is a synthetic methods benchmark, not a deployment data set.

The scalar target is the exact channel-map expectation

\[
q_* = (q_Z+q_X)/2,
\]

where each basis error probability is calculated by applying the configured Kraus map to the two BB84 states in that basis and averaging their error probabilities with unbiased encoded bits. This target is hidden ground truth. The observed estimate is \(\hat q=k/n\), where \(k\) errors are counted among \(n\) sifted bits. The descriptive Wilson interval is

\[
\frac{\hat q+z^2/(2n)\ \pm\ z\sqrt{\hat q(1-\hat q)/n+z^2/(4n^2)}}{1+z^2/n},\quad z=1.9599639845,
\]

clipped to [0,1]. It describes binomial sampling uncertainty under this simulator and is not a finite-key or composable-security bound.

### Record schema

Each JSONL record has exactly these fields:

| Field | Meaning | Learner use |
|---|---|---|
| `record_id` | SHA-256-derived unique identifier | Excluded |
| `scenario_group_id` | Deterministic channel-configuration group | Excluded; split unit |
| `dataset_version` | `1.0.0` | Excluded |
| `partition` | `train`, `validation`, `test`, or `heldout_distribution` | Split control only |
| `distribution` | In-range or held-out channel-condition designation | Evaluation only |
| `simulation_seed`, `replicate` | Independent run provenance | Excluded |
| `observed` | Transmitted/sifted/error counts, overall and basis-specific rates, Wilson limits | **Permitted features** |
| `ground_truth.channel_category` | Ideal, depolarizing, amplitude damping, phase damping, thermal relaxation, or combined ordinary noise | Evaluation only |
| `ground_truth.noise_parameters` | Hidden Kraus channel parameters | Evaluation only; never features |
| `ground_truth.ground_truth_expected_qber` | \(q_*\) prediction target | Target only |
| `provenance` | Generator, version, named stream and root-seed metadata | Excluded |

The ordered 16 permitted features are `transmitted_count`, `sifted_count`, `error_count`, `observed_qber`, then for Z and X separately the sifted/error counts, observed QBER, and Wilson lower/upper limits, followed by the overall Wilson lower/upper limits. No scenario IDs, category, channel parameter, target, seed, or partition are model inputs. Counts are retained so the denominator remains auditable. A basis rate is null only when its denominator is zero; the configured minimum sample size prevents that in the generated benchmark.

### Scenario coverage and split

The configuration uses 20 deterministic groups per category across six categories (ideal plus five ordinary noise families). Parameters are sampled on a fixed design grid, not from a real-world prior. The first 12 groups per family are training groups; next 3 are validation; next 3 test; final 2 are stronger-noise held-out groups. Each group is simulated with three independent root seeds and a sample size chosen from 512, 2,048, and 4,096 transmitted signals. This yields 120 groups and 360 intended records. The in-range test evaluates unseen configurations within the same simulator/family support; the held-out set evaluates modest noise-strength shift. It does not represent an external simulator, site, device, or unseen channel family.

The deterministic partition rule is applied before model fitting. No scenario group crosses partitions. The final two parameter configurations per family are kept for a held-out channel-condition evaluation; they are disjoint configurations within the designed parameter support, not a claimed stronger-noise extrapolation or external validation source. Observational feature-vector ties are separately counted: different independent finite runs can naturally yield identical sufficient-statistic vectors, particularly at zero or low error rates. They are not cloned records; record IDs and simulation seeds remain unique. The tie count and any cross-partition tie count are disclosed.

### Reproduction

From the research worktree root, run:

```powershell
python experiments/run_phase11_defensive.py --pilot
python experiments/run_phase11_defensive.py
python experiments/run_phase11_defensive.py --verify-reproducibility
```

The pilot uses one seed and 128 signals for all 120 groups to check code-path and schema behavior. The final command uses the frozen configuration in `from_scratch/defensive/dataset.py`; it writes only to `results/defensive_v1/`. The verification command regenerates the full configuration in memory and compares its canonical JSONL SHA-256 with the saved manifest without overwriting the data. `manifest.json` records dataset, configuration, and source SHA-256 values, software versions, record count, sample sizes, root seeds, and split rule. JSONL serialization is key-sorted and deterministic. Independently verify the saved file with `Get-FileHash -Algorithm SHA256 results/defensive_v1/defensive_dataset_v1.jsonl`.

The NumPy engine samples protocol bits, bases, and outcomes with independent spawned streams; each scenario/replicate has a distinct deterministic seed. The model normalization statistics are fit on the training partition only. The original research datasets, checkpoints, and results are not inputs or outputs of this generator.

### Interpretation limits

The channel category is hidden metadata, not a prediction target in Phase 11. QBER is a scalar summary and cannot identify a unique physical cause. Low QBER, a narrow interval, or a successful estimate does not prove that no adversary is present or that a QKD key is secure. The BB84 simulator omits realistic source/detector behavior, loss, calibration drift, finite-key proof terms, and physical-device data.


## Frontend integration contract — defensive assessment v1

This contract is for a later frontend only; Phase 13 does not build one.

### Invocation

Call Python parse_observation(mapping), then assess_observation(observation, minimum_compared_bits=...). Alternatively invoke the offline CLI and parse its JSON. Do not bypass validation or infer missing counts. The report contains its assessment version.

### Required presentation behavior

- Show raw error numerator and compared-bit denominator beside QBER. Preserve null when no bits were compared.
- Show Wilson endpoints, width, and confidence; label these descriptive intervals.
- Show sifting_efficiency as sifted/transmitted, not detector efficiency.
- Present status exactly from the documented enum. Do not translate inconclusive or insufficient into “safe”.
- Show the user-configured application limit and explain it is not universal or security-derived.
- Present basis contrasts only as descriptive bit-error statistics, never as phase-error estimates or threat attribution.
- Display provenance mode/string, missing optionals, not-collected inputs, and every security_limitations flag.
- Never display a security score, probability of security, adversary label, or certified key length.

### Prohibited use

Do not connect output to key release, attack optimization/configuration, GAN training, adaptive policy reward, or automatic intervention. No real device or network interface is provided. Do not discard the security disclaimer when exporting or aggregating.

### Null handling

The frontend may visualize Wilson lower/upper against classification.reliability_limit. If the limit is missing, show no threshold line and preserve inconclusive status. If basis counts are missing, omit basis chart. A null remains unavailable; never replace it with zero.
