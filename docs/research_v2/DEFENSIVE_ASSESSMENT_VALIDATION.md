# Phase 13 validation and Phase 11 compatibility evaluation

## Frozen input integrity

Before implementation, all 15 original Phase 1 frozen checkpoint/result artifacts matched the SHA-256 values recorded in docs/from_scratch/PHASE_1_REPORT.md (15/15). The Phase 11 JSONL hash matched results/defensive_v1/manifest.json: bc87d99433362ae83d2ad8494725b02562ae8be81596f63e465cf67e1aef23b7. Dataset and Phase 11 results were read only.

## Compatibility method

experiments/evaluate_phase13_assessment.py maps Phase 11 transmitted, sifted, total-error, and per-basis counts into the Phase 13 schema. It does not read hidden channel category, noise parameters, expected-QBER target, model predictions, or training partitions for fitting or tuning. This checks descriptive compatibility only.

The script checks direct-ratio equality and Wilson endpoint consistency. It reports counts and interval widths by transmitted-signal group (512, 2,048, 4,096), partition counts, runtime, and classification frequency at two illustrative values fixed before the pass (0.05 and 0.10). These are sensitivity descriptions, not universal QKD limits; they were not chosen to optimize test results.

## Results

- Valid assessments: **360/360**; invalid: **0**.
- Direct QBER equals error_count/sifted_count on every record; maximum absolute difference: **0**.
- Wilson endpoints agree with stored Phase 11 intervals on every record; maximum absolute difference: **0** (tolerance 1e-12).
- Mean Wilson widths: **0.05487** at transmitted count 512 (118 records), **0.02571** at 2,048 (109), and **0.01774** at 4,096 (133). Intervals narrow with sample size in these data.
- At illustrative limit 0.05: 157 within, 60 inconclusive, 143 elevated, 0 insufficient.
- At illustrative limit 0.10: 230 within, 65 inconclusive, 65 elevated, 0 insufficient.
- The recorded pass took **0.0695 s** total, about **0.000193 s per record**, on this environment; these local timings are not portable.
- Arithmetic uses IEEE-754 double precision Python floats. Direct ratios and Wilson endpoints showed zero discrepancy here; this is compatibility evidence, not a formal numerical proof.

The inconclusive counts show expected overlap between uncertainty intervals and the example limits; they are not tuned performance targets.

Machine-readable output: results/defensive_assessment_v1/compatibility.json. Reproduce with:

    python experiments/evaluate_phase13_assessment.py

## Focused tests

python -m unittest tests.from_scratch.test_phase13_defensive_assessment -v: **19 passed, 0 failed**. Coverage includes input fields and counts, confidence, zero observations/errors, all errors, metrics, interval-boundary decisions, overlap, basis counts/contrasts, missing optionals, deterministic JSON, CLI behavior, security metadata, and forbidden-dependency imports.

Original, preserved from-scratch, and Phase 11 suite results are recorded in PHASE_13_REPORT.md. Focused Phase 11 tests are reported separately.
