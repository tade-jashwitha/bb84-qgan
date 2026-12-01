"""Strict versioned input schema for defensive communication assessment."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from types import MappingProxyType
from typing import Any, Mapping


SCHEMA_VERSION = "1.0"
SUPPORTED_CONFIDENCE_LEVELS = (0.90, 0.95, 0.99, 0.999)
SUPPORTED_MODES = ("simulation", "observation")
TOP_LEVEL_FIELDS = {
    "schema_version",
    "transmitted_count",
    "sifted_count",
    "compared_bits",
    "observed_error_count",
    "confidence_level",
    "provenance",
    "mode",
}
OPTIONAL_FIELDS = {"basis_counts", "reliability_limit"}


class ObservationValidationError(ValueError):
    """Raised when an input record is malformed or internally inconsistent."""


def _count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ObservationValidationError(f"{name} must be a non-negative integer")
    if value < 0:
        raise ObservationValidationError(f"{name} must be a non-negative integer")
    return value


def _probability(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ObservationValidationError(f"{name} must be a finite number in [0, 1]")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ObservationValidationError(f"{name} must be a finite number in [0, 1]")
    return result


@dataclass(frozen=True)
class BasisCounts:
    compared_bits: int
    error_count: int


@dataclass(frozen=True)
class Observation:
    schema_version: str
    transmitted_count: int
    sifted_count: int
    compared_bits: int
    observed_error_count: int
    confidence_level: float
    provenance: str
    mode: str
    reliability_limit: float | None = None
    basis_counts: Mapping[str, BasisCounts] | None = None

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ObservationValidationError(
                f"schema_version must be {SCHEMA_VERSION!r}"
            )
        transmitted = _count(self.transmitted_count, "transmitted_count")
        sifted = _count(self.sifted_count, "sifted_count")
        compared = _count(self.compared_bits, "compared_bits")
        errors = _count(self.observed_error_count, "observed_error_count")
        if transmitted < 1 or sifted > transmitted or compared > sifted or errors > compared:
            raise ObservationValidationError("observation counts are inconsistent")
        confidence = _probability(self.confidence_level, "confidence_level")
        if confidence not in SUPPORTED_CONFIDENCE_LEVELS:
            raise ObservationValidationError("unsupported confidence_level")
        if self.reliability_limit is not None:
            _probability(self.reliability_limit, "reliability_limit")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ObservationValidationError("provenance must be a non-empty string")
        if self.mode not in SUPPORTED_MODES:
            raise ObservationValidationError(
                "mode must be one of: " + ", ".join(SUPPORTED_MODES)
            )
        if self.basis_counts is not None:
            if not isinstance(self.basis_counts, Mapping) or set(self.basis_counts) != {
                "X",
                "Z",
            }:
                raise ObservationValidationError(
                    "basis_counts must contain exactly X and Z entries"
                )
            normalized: dict[str, BasisCounts] = {}
            for basis, item in self.basis_counts.items():
                if not isinstance(item, BasisCounts):
                    raise ObservationValidationError(
                        f"basis_counts.{basis} must be BasisCounts"
                    )
                n = _count(item.compared_bits, f"basis_counts.{basis}.compared_bits")
                k = _count(item.error_count, f"basis_counts.{basis}.error_count")
                if k > n:
                    raise ObservationValidationError(
                        f"basis_counts.{basis}.error_count cannot exceed compared_bits"
                    )
                normalized[basis] = item
            if sum(v.compared_bits for v in normalized.values()) != compared:
                raise ObservationValidationError(
                    "basis compared_bits must sum to compared_bits"
                )
            if sum(v.error_count for v in normalized.values()) != errors:
                raise ObservationValidationError(
                    "basis error_count must sum to observed_error_count"
                )
            object.__setattr__(
                self, "basis_counts", MappingProxyType(normalized)
            )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "schema_version": self.schema_version,
            "transmitted_count": self.transmitted_count,
            "sifted_count": self.sifted_count,
            "compared_bits": self.compared_bits,
            "observed_error_count": self.observed_error_count,
            "confidence_level": self.confidence_level,
            "provenance": self.provenance,
            "mode": self.mode,
        }
        if self.reliability_limit is not None:
            result["reliability_limit"] = self.reliability_limit
        if self.basis_counts is not None:
            result["basis_counts"] = {
                basis: {
                    "compared_bits": counts.compared_bits,
                    "error_count": counts.error_count,
                }
                for basis, counts in sorted(self.basis_counts.items())
            }
        return result


def parse_observation(raw: Mapping[str, Any]) -> Observation:
    """Validate one mapping; unknown fields are errors to prevent silent omissions."""
    if not isinstance(raw, Mapping):
        raise ObservationValidationError("observation must be a JSON object")
    missing = TOP_LEVEL_FIELDS - set(raw)
    unknown = set(raw) - TOP_LEVEL_FIELDS - OPTIONAL_FIELDS
    if missing:
        raise ObservationValidationError(
            "missing mandatory fields: " + ", ".join(sorted(missing))
        )
    if unknown:
        raise ObservationValidationError(
            "unsupported fields: " + ", ".join(sorted(str(v) for v in unknown))
        )
    version = raw["schema_version"]
    if version != SCHEMA_VERSION:
        raise ObservationValidationError(
            f"schema_version must be {SCHEMA_VERSION!r}"
        )

    transmitted = _count(raw["transmitted_count"], "transmitted_count")
    sifted = _count(raw["sifted_count"], "sifted_count")
    compared = _count(raw["compared_bits"], "compared_bits")
    errors = _count(raw["observed_error_count"], "observed_error_count")
    if transmitted < 1:
        raise ObservationValidationError("transmitted_count must be at least 1")
    if sifted > transmitted:
        raise ObservationValidationError("sifted_count cannot exceed transmitted_count")
    if compared > sifted:
        raise ObservationValidationError("compared_bits cannot exceed sifted_count")
    if errors > compared:
        raise ObservationValidationError(
            "observed_error_count cannot exceed compared_bits"
        )

    confidence = _probability(raw["confidence_level"], "confidence_level")
    if confidence not in SUPPORTED_CONFIDENCE_LEVELS:
        allowed = ", ".join(str(v) for v in SUPPORTED_CONFIDENCE_LEVELS)
        raise ObservationValidationError(
            f"unsupported confidence_level; supported values are {allowed}"
        )
    provenance = raw["provenance"]
    if not isinstance(provenance, str) or not provenance.strip():
        raise ObservationValidationError("provenance must be a non-empty string")
    mode = raw["mode"]
    if mode not in SUPPORTED_MODES:
        raise ObservationValidationError(
            "mode must be one of: " + ", ".join(SUPPORTED_MODES)
        )

    reliability_limit = None
    if "reliability_limit" in raw and raw["reliability_limit"] is not None:
        reliability_limit = _probability(raw["reliability_limit"], "reliability_limit")

    bases = None
    if "basis_counts" in raw and raw["basis_counts"] is not None:
        raw_bases = raw["basis_counts"]
        if not isinstance(raw_bases, Mapping) or set(raw_bases) != {"X", "Z"}:
            raise ObservationValidationError(
                "basis_counts must contain exactly X and Z entries"
            )
        bases = {}
        for basis in ("X", "Z"):
            item = raw_bases[basis]
            if not isinstance(item, Mapping) or set(item) != {
                "compared_bits",
                "error_count",
            }:
                raise ObservationValidationError(
                    f"basis_counts.{basis} must contain exactly compared_bits and error_count"
                )
            n = _count(item["compared_bits"], f"basis_counts.{basis}.compared_bits")
            k = _count(item["error_count"], f"basis_counts.{basis}.error_count")
            if k > n:
                raise ObservationValidationError(
                    f"basis_counts.{basis}.error_count cannot exceed compared_bits"
                )
            bases[basis] = BasisCounts(n, k)
        if sum(v.compared_bits for v in bases.values()) != compared:
            raise ObservationValidationError(
                "basis compared_bits must sum to compared_bits"
            )
        if sum(v.error_count for v in bases.values()) != errors:
            raise ObservationValidationError(
                "basis error_count must sum to observed_error_count"
            )

    return Observation(
        schema_version=SCHEMA_VERSION,
        transmitted_count=transmitted,
        sifted_count=sifted,
        compared_bits=compared,
        observed_error_count=errors,
        confidence_level=confidence,
        provenance=provenance.strip(),
        mode=mode,
        reliability_limit=reliability_limit,
        basis_counts=bases,
    )


def load_json_observations(text: str) -> list[Observation]:
    """Parse one JSON record or a JSON array of records."""
    try:
        raw = json.loads(text, parse_constant=lambda v: (_ for _ in ()).throw(
            ObservationValidationError(f"invalid non-finite JSON value {v}")
        ))
    except json.JSONDecodeError as exc:
        raise ObservationValidationError(f"invalid JSON: {exc}") from exc
    records = raw if isinstance(raw, list) else [raw]
    if not records:
        raise ObservationValidationError("observation list cannot be empty")
    return [parse_observation(record) for record in records]
