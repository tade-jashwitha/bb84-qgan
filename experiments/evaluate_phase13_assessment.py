"""Read-only descriptive compatibility evaluation against frozen Phase 11 data."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from from_scratch.defensive_assessment import assess_observation, parse_observation


DATA = ROOT / "results" / "defensive_v1" / "defensive_dataset_v1.jsonl"
OUT = ROOT / "results" / "defensive_assessment_v1" / "compatibility.json"
ILLUSTRATIVE_LIMITS = (0.05, 0.10)


def _map_record(row: dict, limit: float | None) -> dict:
    observed = row["observed"]
    return {
        "schema_version": "1.0",
        "transmitted_count": observed["transmitted_count"],
        "sifted_count": observed["sifted_count"],
        "compared_bits": observed["sifted_count"],
        "observed_error_count": observed["error_count"],
        "confidence_level": 0.95,
        "reliability_limit": limit,
        "provenance": "Phase 11 frozen synthetic dataset; compatibility evaluation",
        "mode": "simulation",
        "basis_counts": {
            "Z": {
                "compared_bits": observed["z_sifted_count"],
                "error_count": observed["z_error_count"],
            },
            "X": {
                "compared_bits": observed["x_sifted_count"],
                "error_count": observed["x_error_count"],
            },
        },
    }


def main() -> int:
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    base_reports = []
    errors = []
    duration = 0.0
    max_qber_difference = 0.0
    max_wilson_endpoint_difference = 0.0
    per_size: dict[str, dict] = {}
    per_partition: dict[str, int] = {}
    for row in rows:
        observed = row["observed"]
        try:
            observation = parse_observation(_map_record(row, None))
            start = time.perf_counter()
            report = assess_observation(observation)
            duration += time.perf_counter() - start
        except Exception as exc:
            errors.append({"record_id": row.get("record_id"), "error": str(exc)})
            continue
        base_reports.append((row, report))
        per_partition[row["partition"]] = per_partition.get(row["partition"], 0) + 1
        expected_qber = observed["error_count"] / observed["sifted_count"]
        actual_qber = report["metrics"]["observed_qber"]["value"]
        max_qber_difference = max(max_qber_difference, abs(expected_qber - actual_qber))
        ci = report["metrics"]["wilson_interval"]
        max_wilson_endpoint_difference = max(
            max_wilson_endpoint_difference,
            abs(ci["lower"] - observed["wilson_lcb"]),
            abs(ci["upper"] - observed["wilson_ucb"]),
        )
        size = str(observed["transmitted_count"])
        group = per_size.setdefault(
            size,
            {
                "record_count": 0,
                "max_wilson_width": 0.0,
                "mean_wilson_width": 0.0,
                "width_sum": 0.0,
                "mean_compared_bits": 0.0,
                "compared_bits_sum": 0,
            },
        )
        group["record_count"] += 1
        group["width_sum"] += ci["width"]
        group["compared_bits_sum"] += observed["sifted_count"]
        group["max_wilson_width"] = max(group["max_wilson_width"], ci["width"])
    for group in per_size.values():
        group["mean_wilson_width"] = group.pop("width_sum") / group["record_count"]
        group["mean_compared_bits"] = (
            group.pop("compared_bits_sum") / group["record_count"]
        )

    classification = {}
    for limit in ILLUSTRATIVE_LIMITS:
        counts: dict[str, int] = {}
        for row, _ in base_reports:
            observed = row["observed"]
            report = assess_observation(parse_observation(_map_record(row, limit)))
            status = report["classification"]["status"]
            counts[status] = counts.get(status, 0) + 1
        classification[str(limit)] = {
            "limit": limit,
            "counts": counts,
            "purpose": (
                "Illustrative sensitivity description fixed before evaluation; not a "
                "universal QKD threshold and not selected to optimize outcomes."
            ),
        }

    output = {
        "evaluation_version": "1.0",
        "dataset": "results/defensive_v1/defensive_dataset_v1.jsonl",
        "dataset_records": len(rows),
        "valid_assessments": len(base_reports),
        "invalid_assessments": len(errors),
        "validation_errors": errors,
        "direct_qber_agreement": {
            "records_compared": len(base_reports),
            "exact_ratio_agreement": max_qber_difference == 0.0,
            "maximum_absolute_difference": max_qber_difference,
            "baseline_mae_context": (
                "This verifies formula consistency, not target error; the Phase 11 "
                "test MAE remains 0.00605."
            ),
        },
        "wilson_consistency": {
            "maximum_absolute_endpoint_difference": max_wilson_endpoint_difference,
            "tolerance": 1e-12,
            "consistent_with_frozen_phase11_intervals": (
                max_wilson_endpoint_difference <= 1e-12
            ),
        },
        "by_transmitted_count": per_size,
        "by_partition_valid_count": per_partition,
        "illustrative_classification_sensitivity": classification,
        "runtime": {
            "assessment_seconds_total": duration,
            "assessment_seconds_mean_per_valid_record": (
                duration / len(base_reports) if base_reports else None
            ),
        },
        "numerical_precision": {
            "arithmetic": "IEEE-754 double precision Python float",
            "wilson_endpoint_tolerance": 1e-12,
            "max_observed_wilson_difference": max_wilson_endpoint_difference,
        },
        "security_boundary": {
            "finite_key_security_certified": False,
            "generalizes_beyond_phase11_simulator": False,
            "classification_limits_are_security_thresholds": False,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(output, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, sort_keys=True, indent=2, allow_nan=False))
    return 0 if not errors and max_wilson_endpoint_difference <= 1e-12 else 1


if __name__ == "__main__":
    raise SystemExit(main())
