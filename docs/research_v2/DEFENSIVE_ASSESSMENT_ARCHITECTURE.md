# Phase 13 defensive assessment architecture

## Scope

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

## Module responsibilities

- schema.py: schema version, typed immutable records, strict count/probability/provenance/mode validation, optional basis-total consistency, JSON parsing.
- engine.py: direct QBER, sifting efficiency, Wilson intervals, precision fields, basis-specific rates and contrast, descriptive status, explicit proof boundary.
- cli.py and __main__.py: local-only demo and file assessment, validation errors to stderr, stable JSON output.
- experiments/evaluate_phase13_assessment.py: read-only compatibility evaluation against Phase 11 data, writing only a new Phase 13 result.

## Data flow and fail-closed behavior

Transmitted, sifted, compared, and error counts remain separate. Zero compared bits yields null QBER/interval and insufficient_observations; it is never rewritten as a zero-error estimate. Missing required fields, unsupported fields, invalid values, and inconsistent totals produce a validation error and no report. Missing optional basis counts or reliability limit are explicitly surfaced.

The 30-compared-bit floor is a descriptive convention. Callers can change it explicitly. It does not mean 30 bits are sufficient for parameter estimation or security. The reliability limit has no default: without a user-configured value, an otherwise sufficient record is inconclusive.

## Stability and extension contract

Schema version 1.0 is strict. Future fields or semantics require a documented version change. Reports have their own assessment version. Frontends should follow DEFENSIVE_ASSESSMENT_API.md and preserve nulls, counts, units, and limitations rather than infer omitted data.
