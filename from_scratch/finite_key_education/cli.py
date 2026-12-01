"""Offline educational CLI; only synthetic, local inputs are accepted."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .engine import evaluate_finite_key
from .schema import (
    ASSUMPTION_FIELDS,
    MODE,
    SCHEMA_VERSION,
    THEOREM_ID,
    FiniteKeyInputError,
    parse_finite_key_input,
)


def _demo() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "theorem_id": THEOREM_ID,
        "provenance": "fixed synthetic educational illustration; not a QKD session",
        "mode": MODE,
        "numerical_inputs": {
            "n_raw_key_bits": 1_000_000,
            "k_parameter_sample_bits": 100_000,
            "sample_error_count": 2_000,
            "preparation_quality_q": 1.0,
            "q_tol": 0.03,
            "epsilon": 1e-8,
            "epsilon_bar": 1e-8,
            "epsilon_sec": 1e-6,
            "epsilon_cor": 1e-10,
            "leak_ec_bits": 150_000,
        },
        "protocol_assumptions": {name: True for name in ASSUMPTION_FIELDS},
    }


def _json_inputs(text: str):
    try:
        raw = json.loads(
            text,
            parse_constant=lambda value: (_ for _ in ()).throw(
                FiniteKeyInputError(f"non-finite JSON constant {value}")
            ),
        )
    except json.JSONDecodeError as exc:
        raise FiniteKeyInputError(f"invalid JSON: {exc}") from exc
    records = raw if isinstance(raw, list) else [raw]
    if not records:
        raise FiniteKeyInputError("input array cannot be empty")
    return [parse_finite_key_input(record) for record in records]


def _emit(reports: list[dict[str, Any]], path: str | None) -> None:
    payload = json.dumps(
        reports if len(reports) != 1 else reports[0],
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        indent=2,
    )
    if path:
        Path(path).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m from_scratch.finite_key_education",
        description=(
            "Evaluate one educational TLGR theorem allocation. "
            "This does not certify QKD security."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="run a fixed synthetic illustration")
    demo.add_argument("--output", help="write sorted JSON to a local path")
    assess = commands.add_parser(
        "assess", help="evaluate local synthetic educational JSON input"
    )
    assess.add_argument("input_json", help="local JSON object or array of objects")
    assess.add_argument("--output", help="write sorted JSON to a local path")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            records = _json_inputs(json.dumps(_demo()))
            output_path = args.output
        else:
            try:
                source = Path(args.input_json).read_text(encoding="utf-8")
            except OSError as exc:
                raise FiniteKeyInputError(
                    f"cannot read local input file {args.input_json!r}: {exc}"
                ) from exc
            records = _json_inputs(source)
            output_path = args.output
        reports = [evaluate_finite_key(record) for record in records]
        _emit(reports, output_path)
        return 0
    except (FiniteKeyInputError, ValueError, OverflowError) as exc:
        print(f"finite-key input error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
