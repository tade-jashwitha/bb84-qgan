import math
from contextlib import redirect_stdout
import io
import json
import tempfile
import unittest
from pathlib import Path

from from_scratch.finite_key_education.engine import (
    binary_entropy_truncated,
    evaluate_finite_key,
)
from from_scratch.finite_key_education.cli import main
from from_scratch.finite_key_education.schema import (
    ASSUMPTION_FIELDS,
    MODE,
    SCHEMA_VERSION,
    THEOREM_ID,
    FiniteKeyInput,
    FiniteKeyInputError,
    parse_finite_key_input,
)


def record(**overrides):
    nums = {
        "n_raw_key_bits": 100_000,
        "k_parameter_sample_bits": 20_000,
        "sample_error_count": 300,
        "preparation_quality_q": 1.0,
        "q_tol": 0.03,
        "epsilon": 1e-6,
        "epsilon_bar": 1e-7,
        "epsilon_sec": 3e-6,
        "epsilon_cor": 1e-10,
        "leak_ec_bits": 10_000,
    }
    nums.update(overrides)
    return FiniteKeyInput(
        SCHEMA_VERSION,
        THEOREM_ID,
        "synthetic unit-test record",
        MODE,
        nums,
        {name: True for name in ASSUMPTION_FIELDS},
    )


class Phase14FiniteKeyEducationTests(unittest.TestCase):
    def test_entropy_matches_truncated_theorem_convention(self):
        self.assertEqual(binary_entropy_truncated(0), 0)
        self.assertAlmostEqual(binary_entropy_truncated(0.5), 1)
        self.assertEqual(binary_entropy_truncated(0.50001), 1)
        self.assertEqual(binary_entropy_truncated(1.2), 1)
        for invalid in (-0.1, math.nan, math.inf, True):
            with self.assertRaises(ValueError):
                binary_entropy_truncated(invalid)

    def test_formula_deterministic_positive_and_matches_component_identity(self):
        a = evaluate_finite_key(record())
        b = evaluate_finite_key(record())
        self.assertEqual(a, b)
        c = a["numerical_evaluation"]["components"]
        self.assertGreater(c["integer_floor_bound_bits"], 0)
        self.assertEqual(c["integer_floor_bound_bits"], math.floor(c["raw_real_key_length_bound_bits"]))
        mu = math.sqrt(((c["n_raw_key_bits"] + c["k_parameter_sample_bits"]) /
                        (c["n_raw_key_bits"] * c["k_parameter_sample_bits"])) *
                       ((c["k_parameter_sample_bits"] + 1) / c["k_parameter_sample_bits"]) *
                       (-math.log(c["epsilon"])))
        self.assertAlmostEqual(c["mu_raw_sampling_correction"], mu)
        self.assertFalse(a["security_applicability"]["certified"])
        self.assertEqual(a["security_applicability"]["status"], "provisional_unreviewed")

    def test_abort_and_assumption_gates(self):
        aborted = evaluate_finite_key(record(sample_error_count=1_000))
        self.assertEqual(aborted["numerical_evaluation"]["status"], "protocol_abort_no_key")
        assumptions = {name: True for name in ASSUMPTION_FIELDS}
        assumptions[ASSUMPTION_FIELDS[0]] = False
        rejected = evaluate_finite_key(FiniteKeyInput(
            SCHEMA_VERSION, THEOREM_ID, "synthetic", MODE,
            dict(record().numerical_inputs), assumptions))
        self.assertEqual(rejected["security_applicability"]["status"], "unsupported")
        self.assertEqual(rejected["security_applicability"]["expert_review_status"], "not_performed")

    def test_missing_fields_and_schema_guards(self):
        partial = FiniteKeyInput(SCHEMA_VERSION, THEOREM_ID, "synthetic", MODE, {}, {})
        self.assertEqual(evaluate_finite_key(partial)["numerical_evaluation"]["status"], "insufficient_inputs")
        with self.assertRaises(FiniteKeyInputError):
            FiniteKeyInput(SCHEMA_VERSION, THEOREM_ID, "synthetic", "real_session", {}, {})
        raw = {"schema_version": SCHEMA_VERSION, "theorem_id": THEOREM_ID,
               "provenance": "synthetic", "mode": MODE,
               "numerical_inputs": {"unexpected": 1}}
        with self.assertRaises(FiniteKeyInputError):
            parse_finite_key_input(raw)
        with self.assertRaises(TypeError):
            evaluate_finite_key({})

    def test_invalid_mathematical_domains_rejected(self):
        for change in (
            {"sample_error_count": 20_001},
            {"preparation_quality_q": 1.1},
            {"q_tol": -0.1},
            {"leak_ec_bits": -1},
            {"epsilon": 0.0},
            {"epsilon_sec": 1e-7},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate_finite_key(record(**change))

    def test_small_large_and_precision_boundary_cases(self):
        small = evaluate_finite_key(record(
            n_raw_key_bits=1, k_parameter_sample_bits=1, sample_error_count=0,
            q_tol=1.0, epsilon=1e-6, epsilon_bar=1e-7,
            epsilon_sec=3e-6, epsilon_cor=1e-10, leak_ec_bits=0))
        self.assertIn(small["numerical_evaluation"]["status"], {
            "evaluated_positive_conditional_bound", "evaluated_no_positive_bound"})
        stable = evaluate_finite_key(record(
            epsilon=1e-300, epsilon_bar=1e-7, epsilon_sec=1e-5))
        self.assertTrue(math.isfinite(stable["numerical_evaluation"]["components"][
            "mu_raw_sampling_correction"]))
        with self.assertRaises(ValueError):
            evaluate_finite_key(record(n_raw_key_bits=2**53, k_parameter_sample_bits=1))

    def test_missing_assumption_and_repeatable_cli_demo(self):
        partial_assumptions = FiniteKeyInput(
            SCHEMA_VERSION, THEOREM_ID, "synthetic", MODE,
            dict(record().numerical_inputs), {})
        assessed = evaluate_finite_key(partial_assumptions)
        self.assertEqual(assessed["security_applicability"]["status"], "insufficient_evidence")
        outputs = []
        for _ in range(2):
            capture = io.StringIO()
            with redirect_stdout(capture):
                self.assertEqual(main(["demo"]), 0)
            outputs.append(capture.getvalue())
        self.assertEqual(outputs[0], outputs[1])
        parsed = json.loads(outputs[0])
        self.assertFalse(parsed["security_applicability"]["certified"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["demo", "--output", str(path)]), 0)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), parsed)


if __name__ == "__main__":
    unittest.main()
