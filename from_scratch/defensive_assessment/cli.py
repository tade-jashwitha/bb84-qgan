"""Local-only command line interface for synthetic or supplied observations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .engine import assess_observation
from .schema import ObservationValidationError, load_json_observations


def _demo_records() -> list[dict[str, Any]]:
    return [
        {
            "schema_version": "1.0",
            "transmitted_count": 500,
            "sifted_count": 250,
            "compared_bits": 200,
            "observed_error_count": 2,
            "confidence_level": 0.95,
            "reliability_limit": 0.05,
            "provenance": "fixed synthetic demonstration; no live link",
            "mode": "simulation",
            "basis_counts": {
                "X": {"compared_bits": 100, "error_count": 1},
                "Z": {"compared_bits": 100, "error_count": 1},
            },
        },
        {
            "schema_version": "1.0",
            "transmitted_count": 300,
            "sifted_count": 150,
            "compared_bits": 100,
            "observed_error_count": 8,
            "confidence_level": 0.95,
            "reliability_limit": 0.05,
            "provenance": "fixed synthetic demonstration; no live link",
            "mode": "simulation",
        },
        {
            "schema_version": "1.0",
            "transmitted_count": 20,
            "sifted_count": 10,
            "compared_bits": 10,
            "observed_error_count": 0,
            "confidence_level": 0.95,
            "reliability_limit": 0.05,
            "provenance": "fixed synthetic demonstration; no live link",
            "mode": "simulation",
        },
    ]


def _emit(reports: list[dict[str, Any]], output: str | None) -> None:
    payload = json.dumps(
        reports if len(reports) != 1 else reports[0],
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        indent=2,
    )
    if output:
        Path(output).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m from_scratch.defensive_assessment",
        description="Assess observed communication statistics descriptively; no security certification.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="emit fixed, synthetic examples")
    demo.add_argument("--output", help="write deterministic JSON to this local path")
    demo.add_argument("--minimum-compared-bits", type=int, default=30)
    assess = sub.add_parser("assess", help="assess one JSON record or an array of records")
    assess.add_argument("input_json", help="local JSON file path")
    assess.add_argument("--output", help="write deterministic JSON to this local path")
    assess.add_argument("--minimum-compared-bits", type=int, default=30)
    args = parser.parse_args(argv)
    try:
        if args.minimum_compared_bits < 1:
            raise ObservationValidationError("--minimum-compared-bits must be positive")
        if args.command == "demo":
            records = load_json_observations(json.dumps(_demo_records()))
        else:
            try:
                source = Path(args.input_json).read_text(encoding="utf-8")
            except OSError as exc:
                raise ObservationValidationError(
                    f"cannot read input file {args.input_json!r}: {exc}"
                ) from exc
            records = load_json_observations(source)
        _emit(
            [
                assess_observation(
                    observation,
                    minimum_compared_bits=args.minimum_compared_bits,
                )
                for observation in records
            ],
            args.output,
        )
        return 0
    except (ObservationValidationError, ValueError) as exc:
        print(f"validation error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
