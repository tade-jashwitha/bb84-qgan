"""Direct-statistic estimates and uncertainty-aware descriptive classification."""
from __future__ import annotations

from typing import Any

from from_scratch.statistics.confidence_intervals import wilson_interval
from .schema import Observation


ASSESSMENT_VERSION = "1.0"
DEFAULT_MINIMUM_COMPARED_BITS = 30

SECURITY_LIMITATIONS = {
    "is_finite_key_security_certification": False,
    "theorem_assumptions_established_for_current_simulator": False,
    "wilson_intervals_are_composable_security_bounds": False,
    "establishes_secure_final_secret_key_length": False,
    "expert_review_required": True,
    "statement": (
        "This descriptive statistical assessment does not identify an adversary, "
        "certify a secret key, or establish unconditional QKD security."
    ),
}


def _basis_report(observation: Observation) -> dict[str, Any] | None:
    if observation.basis_counts is None:
        return None
    z = observation.basis_counts["Z"]
    x = observation.basis_counts["X"]
    result: dict[str, Any] = {}
    for name, counts in (("Z", z), ("X", x)):
        if counts.compared_bits:
            rate = counts.error_count / counts.compared_bits
            interval = wilson_interval(
                counts.error_count, counts.compared_bits, observation.confidence_level
            )
            result[name] = {
                "compared_bits": counts.compared_bits,
                "error_count": counts.error_count,
                "observed_error_rate": rate,
                "wilson_interval": [interval.lcb, interval.ucb],
                "wilson_interval_width": interval.ucb - interval.lcb,
            }
        else:
            result[name] = {
                "compared_bits": 0,
                "error_count": 0,
                "observed_error_rate": None,
                "wilson_interval": None,
                "wilson_interval_width": None,
            }

    if z.compared_bits and x.compared_bits:
        z_rate = z.error_count / z.compared_bits
        x_rate = x.error_count / x.compared_bits
        # Bonferroni-adjusted Wilson intervals provide at least the requested
        # marginal coverage for this descriptive difference interval.
        component_confidence = 1.0 - (1.0 - observation.confidence_level) / 2.0
        z_ci = wilson_interval(z.error_count, z.compared_bits, component_confidence)
        x_ci = wilson_interval(x.error_count, x.compared_bits, component_confidence)
        result["z_minus_x_difference"] = {
            "observed_difference": z_rate - x_rate,
            "confidence_interval": [
                z_ci.lcb - x_ci.ucb,
                z_ci.ucb - x_ci.lcb,
            ],
            "confidence_level_at_least": observation.confidence_level,
            "method": "Bonferroni combination of Wilson intervals",
            "interpretation": (
                "Descriptive difference only; not a phase-error bound and not "
                "evidence of adversary presence."
            ),
        }
    else:
        result["z_minus_x_difference"] = {
            "observed_difference": None,
            "confidence_interval": None,
            "confidence_level_at_least": None,
            "method": None,
            "interpretation": "Unavailable because at least one basis has no observations.",
        }
    return result


def assess_observation(
    observation: Observation,
    *,
    minimum_compared_bits: int = DEFAULT_MINIMUM_COMPARED_BITS,
) -> dict[str, Any]:
    """Return a deterministic JSON-compatible descriptive assessment.

    The 30-bit default is a documented minimum-count convention for avoiding
    classification from tiny samples; it is not a security or reliability limit.
    """
    if isinstance(minimum_compared_bits, bool) or not isinstance(
        minimum_compared_bits, int
    ) or minimum_compared_bits < 1:
        raise ValueError("minimum_compared_bits must be a positive integer")

    n = observation.compared_bits
    k = observation.observed_error_count
    if n:
        qber = k / n
        interval = wilson_interval(k, n, observation.confidence_level)
        ci = [interval.lcb, interval.ucb]
        width = interval.ucb - interval.lcb
        standard_error = (qber * (1.0 - qber) / n) ** 0.5
    else:
        qber = ci = width = standard_error = None

    efficiency = observation.sifted_count / observation.transmitted_count
    sufficient = n >= minimum_compared_bits
    limit = observation.reliability_limit
    if not sufficient:
        status = "insufficient_observations"
        explanation = (
            f"{n} compared bits is below the descriptive minimum "
            f"of {minimum_compared_bits}; do not classify reliability from this sample."
        )
    elif limit is None:
        status = "inconclusive"
        explanation = (
            "No application-specific reliability limit was supplied, so the interval "
            "is reported without a threshold classification."
        )
    elif ci[1] <= limit:
        status = "within_configured_limit"
        explanation = (
            "The upper endpoint of the descriptive Wilson interval is at or below "
            "the configured application-specific limit."
        )
    elif ci[0] > limit:
        status = "elevated_observed_disturbance"
        explanation = (
            "The lower endpoint of the descriptive Wilson interval is above the "
            "configured application-specific limit."
        )
    else:
        status = "inconclusive"
        explanation = (
            "The Wilson interval overlaps the configured application-specific limit; "
            "the observations do not distinguish the two sides at this confidence level."
        )

    missing = []
    if observation.basis_counts is None:
        missing.append("basis_counts")
    if limit is None:
        missing.append("reliability_limit")
    return {
        "assessment_version": ASSESSMENT_VERSION,
        "observation": observation.to_dict(),
        "metrics": {
            "observed_qber": {
                "value": qber,
                "numerator_errors": k,
                "denominator_compared_bits": n,
                "definition": "observed_error_count / compared_bits",
            },
            "sifting_efficiency": {
                "value": efficiency,
                "numerator_sifted_bits": observation.sifted_count,
                "denominator_transmitted_signals": observation.transmitted_count,
                "definition": "sifted_count / transmitted_count",
            },
            "wilson_interval": {
                "lower": ci[0] if ci is not None else None,
                "upper": ci[1] if ci is not None else None,
                "width": width,
                "confidence_level": observation.confidence_level,
                "method": "project-owned Wilson score interval",
            },
            "descriptive_standard_error": {
                "value": standard_error,
                "definition": "sqrt(qber * (1 - qber) / compared_bits)",
                "warning": "Descriptive binomial plug-in standard error; not a security bound.",
            },
            "basis_specific": _basis_report(observation),
        },
        "sample_sufficiency": {
            "compared_bits": n,
            "minimum_compared_bits": minimum_compared_bits,
            "sufficient_for_configured_descriptive_rule": sufficient,
            "rule_interpretation": (
                "A descriptive classification floor only; not a QKD security sample-size rule."
            ),
        },
        "classification": {
            "status": status,
            "reliability_limit": limit,
            "confidence_level": observation.confidence_level,
            "explanation": explanation,
            "statistical_interpretation": (
                "Classification compares a Wilson uncertainty interval with a user-supplied "
                "application limit. It does not identify a cause or adversary."
            ),
        },
        "missing_or_unsupported_inputs": {
            "missing_optional_inputs": missing,
            "unsupported_inputs": [],
            "not_collected": [
                "source and detector calibration",
                "loss and detection-efficiency model",
                "error-correction transcript and leakage",
                "authentication transcript and failure budget",
                "privacy-amplification transcript",
                "composable finite-key proof inputs",
            ],
        },
        "security_limitations": dict(SECURITY_LIMITATIONS),
        "provenance": {
            "mode": observation.mode,
            "input_provenance": observation.provenance,
            "estimator": "direct observed QBER; no learned predictor",
        },
    }
