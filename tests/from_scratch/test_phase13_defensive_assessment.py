from __future__ import annotations

import json
import ast
import subprocess
import sys
import unittest
from pathlib import Path

from from_scratch.defensive_assessment import (
    ObservationValidationError,
    assess_observation,
    parse_observation,
)
from from_scratch.defensive_assessment.schema import Observation, load_json_observations


ROOT = Path(__file__).resolve().parents[2]


def record(**overrides):
    value = {
        "schema_version": "1.0",
        "transmitted_count": 100,
        "sifted_count": 50,
        "compared_bits": 40,
        "observed_error_count": 2,
        "confidence_level": 0.95,
        "reliability_limit": 0.15,
        "provenance": "unit-test synthetic record",
        "mode": "simulation",
    }
    value.update(overrides)
    return value


class DefensiveAssessmentTests(unittest.TestCase):
    def test_valid_input_and_schema_version(self):
        parsed = parse_observation(record())
        self.assertEqual(parsed.compared_bits, 40)
        self.assertEqual(parsed.schema_version, "1.0")
        with self.assertRaises(ObservationValidationError):
            Observation(
                "1.0", 10, 9, 10, 0, 0.95, "direct constructor", "simulation"
            )

    def test_rejects_missing_and_unsupported_fields(self):
        missing = record()
        del missing["compared_bits"]
        with self.assertRaisesRegex(ObservationValidationError, "missing mandatory"):
            parse_observation(missing)
        with self.assertRaisesRegex(ObservationValidationError, "unsupported fields"):
            parse_observation(record(secret_key_length=12))

    def test_rejects_invalid_counts(self):
        cases = [
            {"transmitted_count": 0},
            {"sifted_count": 101},
            {"compared_bits": 51},
            {"observed_error_count": 41},
            {"observed_error_count": -1},
            {"compared_bits": 2.5},
            {"transmitted_count": True},
        ]
        for change in cases:
            with self.subTest(change=change), self.assertRaises(ObservationValidationError):
                parse_observation(record(**change))

    def test_rejects_invalid_confidence_and_provenance(self):
        for confidence in (0.8, float("nan"), 1.0, True):
            with self.subTest(confidence=confidence), self.assertRaises(
                ObservationValidationError
            ):
                parse_observation(record(confidence_level=confidence))
        with self.assertRaises(ObservationValidationError):
            parse_observation(record(provenance=" "))

    def test_zero_observations_is_not_zero_error_estimate(self):
        parsed = parse_observation(
            record(compared_bits=0, observed_error_count=0, sifted_count=0)
        )
        report = assess_observation(parsed)
        self.assertIsNone(report["metrics"]["observed_qber"]["value"])
        self.assertIsNone(report["metrics"]["wilson_interval"]["width"])
        self.assertEqual(
            report["classification"]["status"], "insufficient_observations"
        )

    def test_zero_errors_have_valid_nonzero_uncertainty(self):
        report = assess_observation(parse_observation(record(observed_error_count=0)))
        self.assertEqual(report["metrics"]["observed_qber"]["value"], 0.0)
        self.assertGreater(report["metrics"]["wilson_interval"]["upper"], 0.0)

    def test_all_observations_erroneous(self):
        report = assess_observation(
            parse_observation(
                record(compared_bits=40, observed_error_count=40, reliability_limit=0.5)
            )
        )
        self.assertEqual(report["metrics"]["observed_qber"]["value"], 1.0)
        self.assertEqual(
            report["classification"]["status"], "elevated_observed_disturbance"
        )

    def test_qber_and_sifting_efficiency(self):
        metrics = assess_observation(parse_observation(record()))["metrics"]
        self.assertAlmostEqual(metrics["observed_qber"]["value"], 2 / 40)
        self.assertAlmostEqual(metrics["sifting_efficiency"]["value"], 0.5)

    def test_reliability_limit_uses_interval_and_boundaries(self):
        parsed = parse_observation(
            record(
                transmitted_count=1000,
                sifted_count=1000,
                compared_bits=1000,
                observed_error_count=0,
            )
        )
        report = assess_observation(parsed)
        upper = report["metrics"]["wilson_interval"]["upper"]
        at_boundary = parse_observation(
            record(
                compared_bits=1000,
                transmitted_count=1000,
                sifted_count=1000,
                observed_error_count=0,
                reliability_limit=upper,
            )
        )
        self.assertEqual(
            assess_observation(at_boundary)["classification"]["status"],
            "within_configured_limit",
        )
        high = parse_observation(
            record(
                transmitted_count=1000,
                sifted_count=1000,
                compared_bits=1000,
                observed_error_count=500,
                reliability_limit=0.1,
            )
        )
        self.assertEqual(
            assess_observation(high)["classification"]["status"],
            "elevated_observed_disturbance",
        )

    def test_overlapping_interval_is_inconclusive(self):
        parsed = parse_observation(
            record(
                transmitted_count=100,
                sifted_count=100,
                compared_bits=100,
                observed_error_count=5,
                reliability_limit=0.05,
            )
        )
        self.assertEqual(
            assess_observation(parsed)["classification"]["status"], "inconclusive"
        )

    def test_missing_reliability_limit_is_inconclusive(self):
        parsed = parse_observation(record(reliability_limit=None))
        report = assess_observation(parsed)
        self.assertEqual(report["classification"]["status"], "inconclusive")
        self.assertIn(
            "reliability_limit",
            report["missing_or_unsupported_inputs"]["missing_optional_inputs"],
        )

    def test_basis_specific_rates_and_difference_interval(self):
        parsed = parse_observation(
            record(
                compared_bits=40,
                observed_error_count=3,
                basis_counts={
                    "X": {"compared_bits": 20, "error_count": 1},
                    "Z": {"compared_bits": 20, "error_count": 2},
                },
            )
        )
        stats = assess_observation(parsed)["metrics"]["basis_specific"]
        self.assertEqual(stats["Z"]["observed_error_rate"], 0.1)
        self.assertEqual(stats["X"]["observed_error_rate"], 0.05)
        difference = stats["z_minus_x_difference"]
        self.assertAlmostEqual(difference["observed_difference"], 0.05)
        self.assertLessEqual(
            difference["confidence_interval"][0],
            difference["observed_difference"],
        )
        self.assertGreaterEqual(
            difference["confidence_interval"][1],
            difference["observed_difference"],
        )

    def test_rejects_inconsistent_basis_counts(self):
        with self.assertRaisesRegex(ObservationValidationError, "must sum"):
            parse_observation(
                record(
                    basis_counts={
                        "X": {"compared_bits": 20, "error_count": 1},
                        "Z": {"compared_bits": 19, "error_count": 1},
                    }
                )
            )

    def test_missing_optional_basis_data_is_reported(self):
        report = assess_observation(parse_observation(record()))
        self.assertIsNone(report["metrics"]["basis_specific"])
        self.assertIn(
            "basis_counts",
            report["missing_or_unsupported_inputs"]["missing_optional_inputs"],
        )

    def test_json_serialization_is_deterministic_and_finite(self):
        report = assess_observation(parse_observation(record()))
        first = json.dumps(report, sort_keys=True, allow_nan=False)
        second = json.dumps(report, sort_keys=True, allow_nan=False)
        self.assertEqual(first, second)
        self.assertIn("is_finite_key_security_certification", first)
        self.assertIn('"establishes_secure_final_secret_key_length": false', first)

    def test_json_rejects_non_finite_constants(self):
        with self.assertRaises(ObservationValidationError):
            load_json_observations('{"x": NaN}')

    def test_cli_demo_and_local_json_validation(self):
        demo = subprocess.run(
            [sys.executable, "-m", "from_scratch.defensive_assessment", "demo"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(demo.returncode, 0, demo.stderr)
        demo_repeat = subprocess.run(
            [sys.executable, "-m", "from_scratch.defensive_assessment", "demo"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(demo_repeat.returncode, 0, demo_repeat.stderr)
        self.assertEqual(demo.stdout, demo_repeat.stdout)
        reports = json.loads(demo.stdout)
        self.assertEqual(len(reports), 3)
        statuses = [r["classification"]["status"] for r in reports]
        self.assertIn("insufficient_observations", statuses)
        self.assertIn("within_configured_limit", statuses)

        temp = ROOT / "tests" / "from_scratch" / "_phase13_invalid_input.tmp.json"
        output = ROOT / "tests" / "from_scratch" / "_phase13_cli_output.tmp.json"
        try:
            temp.write_text(json.dumps(record()), encoding="utf-8")
            valid = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "from_scratch.defensive_assessment",
                    "assess",
                    str(temp),
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(valid.returncode, 0, valid.stderr)
            valid_report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(valid_report["metrics"]["observed_qber"]["value"], 0.05)

            temp.write_text('{"schema_version":"9"}', encoding="utf-8")
            invalid = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "from_scratch.defensive_assessment",
                    "assess",
                    str(temp),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("validation error:", invalid.stderr)
        finally:
            temp.unlink(missing_ok=True)
            output.unlink(missing_ok=True)

    def test_security_boundary_metadata_is_explicit(self):
        report = assess_observation(parse_observation(record()))
        limits = report["security_limitations"]
        self.assertFalse(limits["is_finite_key_security_certification"])
        self.assertFalse(limits["wilson_intervals_are_composable_security_bounds"])
        self.assertFalse(limits["establishes_secure_final_secret_key_length"])
        self.assertTrue(limits["expert_review_required"])

    def test_production_namespace_has_no_forbidden_ml_or_quantum_imports(self):
        package = ROOT / "from_scratch" / "defensive_assessment"
        forbidden = {
            "torch",
            "pennylane",
            "qiskit",
            "scipy",
            "sklearn",
        }
        imported = set()
        for path in package.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])
        self.assertTrue(imported.isdisjoint(forbidden), imported & forbidden)

        probe = """
import builtins
blocked = {'torch', 'pennylane', 'qiskit', 'scipy', 'sklearn'}
original_import = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in blocked:
        raise AssertionError('forbidden production dependency: ' + name)
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded
from from_scratch.defensive_assessment import parse_observation, assess_observation
record = {
    'schema_version': '1.0', 'transmitted_count': 50, 'sifted_count': 25,
    'compared_bits': 20, 'observed_error_count': 1, 'confidence_level': 0.95,
    'reliability_limit': 0.2, 'provenance': 'blocked-import probe', 'mode': 'simulation'
}
result = assess_observation(parse_observation(record))
assert result['metrics']['observed_qber']['value'] == 0.05
"""
        probe_result = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(probe_result.returncode, 0, probe_result.stderr)


if __name__ == "__main__":
    unittest.main()
