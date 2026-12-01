# Phase 13 defensive assessment API and CLI

## Python API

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

## Version 1.0 input fields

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

## Report field meanings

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

## CLI commands

From the research worktree root:

    python -m from_scratch.defensive_assessment demo
    python -m from_scratch.defensive_assessment demo --output demo_report.json
    python -m from_scratch.defensive_assessment assess path\\to\\observations.json
    python -m from_scratch.defensive_assessment assess path\\to\\observations.json --minimum-compared-bits 50

demo emits fixed synthetic within-limit, inconclusive, and insufficient examples. assess accepts one JSON object or a non-empty array. --output writes deterministic sorted JSON locally; otherwise output goes to stdout. There is no live communication, network, device, attack, or model-training functionality.

## Example interpretation

The example input produces QBER 0.01 and sifting efficiency 0.5; rates and interval are calculated dynamically. The report states finite-key certification=false and secure final key length established=false. It does not emit a security score or probability of security.
