"""Strict educational input schema; assertions are never treated as proof."""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Mapping

SCHEMA_VERSION = "1.0"
THEOREM_ID = "TLGR-2012-Supplementary-Note-1-Theorem-2-Eqs-S3-S4"
MODE = "synthetic_educational"

NUMERIC_FIELDS = {
    "n_raw_key_bits",
    "k_parameter_sample_bits",
    "sample_error_count",
    "preparation_quality_q",
    "q_tol",
    "epsilon",
    "epsilon_bar",
    "epsilon_sec",
    "epsilon_cor",
    "leak_ec_bits",
}

ASSUMPTION_FIELDS = (
    "source_is_qubit_or_supported_entanglement_source",
    "preparation_quality_q_is_independently_characterized",
    "fresh_uniform_random_basis_choices_and_bits",
    "alice_and_bob_use_tlgr_asymmetric_basis_probabilities",
    "bob_detection_probability_is_basis_independent",
    "bob_x_measurements_are_postponable_until_after_parameter_estimation",
    "sifting_stops_after_at_least_n_x_and_k_z_detections",
    "n_x_key_bits_are_selected_randomly_from_x_matches",
    "all_k_z_sample_bits_are_compared_for_parameter_estimation",
    "reconciliation_public_leakage_is_bounded_by_leak_ec",
    "correctness_verification_uses_random_universal2_hash",
    "privacy_amplification_uses_random_universal2_hash",
    "classical_channel_is_authenticated",
    "authentication_failure_is_separately_composed",
    "general_attack_scope_and_device_model_are_acknowledged",
    "abort_occurs_if_sample_error_rate_exceeds_q_tol",
    "abort_occurs_if_counts_are_insufficient_or_verification_fails",
)


class FiniteKeyInputError(ValueError):
    """Invalid shape, unsupported field, or invalid supplied mathematical value."""


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise FiniteKeyInputError(f"{name} must be an integer >= {minimum}")
    return value


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FiniteKeyInputError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise FiniteKeyInputError(f"{name} must be a finite number")
    return result


@dataclass(frozen=True)
class FiniteKeyInput:
    schema_version: str
    theorem_id: str
    provenance: str
    mode: str
    numerical_inputs: Mapping[str, Any]
    protocol_assumptions: Mapping[str, bool | None]

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise FiniteKeyInputError(f"schema_version must be {SCHEMA_VERSION!r}")
        if self.theorem_id != THEOREM_ID:
            raise FiniteKeyInputError(f"theorem_id must be {THEOREM_ID!r}")
        if self.mode != MODE:
            raise FiniteKeyInputError(
                f"mode must be {MODE!r}; real-session evaluation is unsupported"
            )
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise FiniteKeyInputError("provenance must be a non-empty string")
        if set(self.numerical_inputs) - NUMERIC_FIELDS:
            raise FiniteKeyInputError("numerical_inputs contains unsupported fields")
        if set(self.protocol_assumptions) - set(ASSUMPTION_FIELDS):
            raise FiniteKeyInputError("protocol_assumptions contains unsupported fields")
        normalized_values = dict(self.numerical_inputs)
        for name in ("n_raw_key_bits", "k_parameter_sample_bits"):
            if name in normalized_values and normalized_values[name] is not None:
                normalized_values[name] = _integer(normalized_values[name], name, minimum=1)
        if "sample_error_count" in normalized_values and normalized_values[
            "sample_error_count"
        ] is not None:
            normalized_values["sample_error_count"] = _integer(
                normalized_values["sample_error_count"], "sample_error_count"
            )
        for name in NUMERIC_FIELDS - {
            "n_raw_key_bits",
            "k_parameter_sample_bits",
            "sample_error_count",
        }:
            if name in normalized_values and normalized_values[name] is not None:
                normalized_values[name] = _number(normalized_values[name], name)
        normalized_assumptions = dict(self.protocol_assumptions)
        for name, value in normalized_assumptions.items():
            if value is not None and not isinstance(value, bool):
                raise FiniteKeyInputError(
                    f"protocol_assumptions.{name} must be true, false, or null"
                )
        object.__setattr__(
            self, "numerical_inputs", MappingProxyType(normalized_values)
        )
        object.__setattr__(
            self, "protocol_assumptions", MappingProxyType(normalized_assumptions)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "theorem_id": self.theorem_id,
            "provenance": self.provenance,
            "mode": self.mode,
            "numerical_inputs": dict(self.numerical_inputs),
            "protocol_assumptions": dict(self.protocol_assumptions),
        }


def parse_finite_key_input(raw: Mapping[str, Any]) -> FiniteKeyInput:
    if not isinstance(raw, Mapping):
        raise FiniteKeyInputError("input must be a JSON object")
    required = {
        "schema_version",
        "theorem_id",
        "provenance",
        "mode",
        "numerical_inputs",
    }
    missing_top = required - set(raw)
    if missing_top:
        raise FiniteKeyInputError(
            "missing top-level fields: " + ", ".join(sorted(missing_top))
        )
    allowed = required | {"protocol_assumptions"}
    unknown = set(raw) - allowed
    if unknown:
        raise FiniteKeyInputError(
            "unsupported top-level fields: " + ", ".join(sorted(map(str, unknown)))
        )
    numerical = raw["numerical_inputs"]
    if not isinstance(numerical, Mapping):
        raise FiniteKeyInputError("numerical_inputs must be a JSON object")
    unknown_numeric = set(numerical) - NUMERIC_FIELDS
    if unknown_numeric:
        raise FiniteKeyInputError(
            "unsupported numerical inputs: "
            + ", ".join(sorted(map(str, unknown_numeric)))
        )
    assumptions = raw.get("protocol_assumptions", {})
    if not isinstance(assumptions, Mapping):
        raise FiniteKeyInputError("protocol_assumptions must be a JSON object")
    unknown_assumptions = set(assumptions) - set(ASSUMPTION_FIELDS)
    if unknown_assumptions:
        raise FiniteKeyInputError(
            "unsupported protocol assumptions: "
            + ", ".join(sorted(map(str, unknown_assumptions)))
        )
    try:
        return FiniteKeyInput(
            schema_version=raw["schema_version"],
            theorem_id=raw["theorem_id"],
            provenance=raw["provenance"].strip()
            if isinstance(raw["provenance"], str)
            else raw["provenance"],
            mode=raw["mode"],
            numerical_inputs=numerical,
            protocol_assumptions=assumptions,
        )
    except AttributeError as exc:
        raise FiniteKeyInputError("provenance must be a non-empty string") from exc
