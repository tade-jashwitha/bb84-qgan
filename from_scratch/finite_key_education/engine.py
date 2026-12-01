"""Theorem-linked finite-key arithmetic with a permanent provisional boundary."""
from __future__ import annotations

import math
from typing import Any

from .schema import (
    ASSUMPTION_FIELDS,
    FiniteKeyInput,
    NUMERIC_FIELDS,
    THEOREM_ID,
)

THEOREM_CITATION = (
    "Tomamichel, Lim, Gisin & Renner (2012), Nature Communications 3, 634, "
    "Supplementary Note 1, Theorem 2, Eqs. (S3)-(S4), DOI 10.1038/ncomms1631."
)
EXPERT_REVIEW_STATUS = "not_performed"


def binary_entropy_truncated(x: float) -> float:
    """The exact TLGR convention: binary entropy for x<=1/2, otherwise 1."""
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError("entropy argument must be a finite real number")
    x = float(x)
    if x < 0.0:
        raise ValueError("entropy argument must be non-negative")
    if x > 0.5:
        return 1.0
    if x == 0.0:
        return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)


def _missing_numeric(values: dict[str, Any]) -> list[str]:
    return sorted(
        name
        for name in NUMERIC_FIELDS
        if name not in values or values[name] is None
    )


def _assumption_assessment(
    assertions: dict[str, bool | None],
) -> dict[str, Any]:
    supplied = {name: assertions[name] for name in ASSUMPTION_FIELDS if name in assertions}
    missing = [name for name in ASSUMPTION_FIELDS if name not in assertions]
    unasserted = [name for name, value in supplied.items() if value is None]
    failed = [name for name, value in supplied.items() if value is False]
    if failed:
        status = "unsupported"
    elif missing or unasserted:
        status = "insufficient_evidence"
    else:
        status = "provisional_unreviewed"
    return {
        "status": status,
        "assertions": supplied,
        "missing_assumptions": sorted(missing + unasserted),
        "unsupported_conditions": sorted(failed),
        "assertion_interpretation": (
            "These are user-supplied educational declarations. They do not verify "
            "physical devices or prove theorem applicability."
        ),
        "independent_expert_review": EXPERT_REVIEW_STATUS,
    }


def evaluate_finite_key(input_record: FiniteKeyInput) -> dict[str, Any]:
    if not isinstance(input_record, FiniteKeyInput):
        raise TypeError("input_record must be a FiniteKeyInput; Phase 13 results are not theorem inputs")
    values = dict(input_record.numerical_inputs)
    missing = _missing_numeric(values)
    assumptions = _assumption_assessment(dict(input_record.protocol_assumptions))
    result: dict[str, Any] = {
        "assessment_version": "1.0",
        "theorem": {
            "identifier": THEOREM_ID,
            "citation": THEOREM_CITATION,
            "equations": ["(S3)", "(S4)"],
            "review_status": "source_checked_provisional_no_independent_expert_review",
        },
        "numerical_evaluation": {
            "status": "insufficient_inputs" if missing else "not_evaluated",
            "missing_required_inputs": missing,
            "validated_inputs": values,
            "components": None,
            "allocation_scope": (
                "A single caller-supplied feasible (epsilon, epsilon_bar) allocation; "
                "the theorem's maximizing allocation is not searched."
            ),
        },
        "security_applicability": {
            "status": assumptions["status"],
            "certified": False,
            "expert_review_status": EXPERT_REVIEW_STATUS,
            "assumption_assessment": assumptions,
            "verified_mathematical_input_scope": (
                "Schema types, ranges, internal arithmetic, and the supplied sample "
                "error count can be checked; the origin and physical truth of supplied "
                "values cannot."
            ),
        },
        "protocol_abort": {
            "status": "not_assessed",
            "reason": "Required sample observations are missing."
            if "sample_error_count" in missing or "k_parameter_sample_bits" in missing
            else None,
        },
        "provenance": {
            "mode": input_record.mode,
            "description": input_record.provenance,
            "phase13_report_automatically_consumed": False,
            "learned_predictions_used": False,
        },
        "security_limitations": {
            "finite_key_security_certification": False,
            "real_key_acceptance_recommendation": False,
            "formal_security_guarantee_for_current_simulator": False,
            "wilson_interval_or_aggregate_qber_substituted": False,
            "authentication_budget_included_in_theorem_formula": False,
            "statement": (
                "A computed expression is an educational conditional theorem bound "
                "only. No security certification or real key-acceptance decision is made."
            ),
        },
    }
    if missing:
        return result

    n = values["n_raw_key_bits"]
    k = values["k_parameter_sample_bits"]
    errors = values["sample_error_count"]
    q = values["preparation_quality_q"]
    q_tol = values["q_tol"]
    epsilon = values["epsilon"]
    epsilon_bar = values["epsilon_bar"]
    epsilon_sec = values["epsilon_sec"]
    epsilon_cor = values["epsilon_cor"]
    leak_ec = values["leak_ec_bits"]

    if n + k > 2**53:
        raise ValueError("n+k exceeds the exactly represented integer range for float math")
    if errors > k:
        raise ValueError("sample_error_count cannot exceed k_parameter_sample_bits")
    if not 0.0 <= q <= 1.0:
        raise ValueError("preparation_quality_q must be in [0, 1]")
    if not 0.0 <= q_tol <= 1.0:
        raise ValueError("q_tol must be in [0, 1]")
    if leak_ec < 0.0:
        raise ValueError("leak_ec_bits must be non-negative")
    for name, value in (
        ("epsilon", epsilon),
        ("epsilon_bar", epsilon_bar),
        ("epsilon_sec", epsilon_sec),
        ("epsilon_cor", epsilon_cor),
    ):
        if not 0.0 < value < 1.0:
            raise ValueError(f"{name} must be strictly between 0 and 1")
    if 2.0 * epsilon + epsilon_bar > epsilon_sec:
        raise ValueError("epsilon allocation must satisfy 2*epsilon + epsilon_bar <= epsilon_sec")

    observed_lambda = errors / k
    result["protocol_abort"] = {
        "status": "aborted" if observed_lambda > q_tol else "parameter_test_passed",
        "sample_error_rate_lambda": observed_lambda,
        "q_tol": q_tol,
        "reason": (
            "The supplied Z-basis sample error rate exceeds q_tol."
            if observed_lambda > q_tol
            else None
        ),
        "interpretation": (
            "This checks only the supplied synthetic sample against the stated "
            "protocol threshold; it does not validate acquisition or device behavior."
        ),
    }
    result["numerical_evaluation"]["validated_inputs"] = values
    if observed_lambda > q_tol:
        result["numerical_evaluation"]["status"] = "protocol_abort_no_key"
        return result

    mu = math.sqrt(
        ((n + k) / (n * k))
        * ((k + 1.0) / k)
        * (-math.log(epsilon))
    )
    entropy_argument = q_tol + mu
    entropy_penalty = binary_entropy_truncated(entropy_argument)
    privacy_term = 2.0 + 2.0 * math.log2(epsilon_bar)
    correctness_term = math.log2(epsilon_cor) - 1.0
    raw_bound = (
        n * (q - entropy_penalty)
        + privacy_term
        - leak_ec
        + correctness_term
    )
    integer_bound = math.floor(raw_bound)
    positive_bound = integer_bound if integer_bound > 0 else None
    result["numerical_evaluation"] = {
        "status": (
            "evaluated_positive_conditional_bound"
            if positive_bound is not None
            else "evaluated_no_positive_bound"
        ),
        "missing_required_inputs": [],
        "validated_inputs": values,
        "components": {
            "n_raw_key_bits": n,
            "k_parameter_sample_bits": k,
            "sample_error_rate_lambda": observed_lambda,
            "q": q,
            "q_tol": q_tol,
            "epsilon": epsilon,
            "epsilon_bar": epsilon_bar,
            "epsilon_sec": epsilon_sec,
            "epsilon_cor": epsilon_cor,
            "leak_ec_bits": leak_ec,
            "mu_raw_sampling_correction": mu,
            "entropy_argument_q_tol_plus_mu": entropy_argument,
            "truncated_binary_entropy": entropy_penalty,
            "raw_real_key_length_bound_bits": raw_bound,
            "integer_floor_bound_bits": integer_bound,
            "positive_integer_conditional_upper_bound_bits": positive_bound,
            "bound_interpretation": (
                "Conditional maximum output length under the selected theorem, "
                "for this feasible epsilon allocation. This is not a generated key "
                "length or a certification."
            ),
            "formula_note": (
                "The privacy term is evaluated stably as 2+2*log2(epsilon_bar), "
                "algebraically equal to -2*log2(1/(2*epsilon_bar))."
            ),
        },
        "allocation_scope": (
            "One feasible allocation evaluated; no maximization over allocations and "
            "no optimization against dataset outcomes."
        ),
    }
    return result
