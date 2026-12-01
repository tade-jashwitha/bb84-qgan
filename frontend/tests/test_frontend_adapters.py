import hashlib
import unittest
import ast
from pathlib import Path

from frontend.adapters import core


class FrontendAdapterTests(unittest.TestCase):
    def test_dataset_and_results_are_read_only_and_actual(self):
        before = hashlib.sha256(core.DATASET.read_bytes()).hexdigest()
        records = core.defensive_records()
        manifest = core.read_json(core.MANIFEST)
        results = core.read_json(core.BASELINES)
        self.assertEqual(len(records), 360)
        self.assertEqual(before, manifest["records_sha256"])
        self.assertIn("mlp", results["results"])
        self.assertEqual(hashlib.sha256(core.DATASET.read_bytes()).hexdigest(), before)
        audit=core.verify_artifacts()
        self.assertEqual(audit["frozen_match_count"],15)
        self.assertTrue(audit["dataset_matches_manifest"])
        self.assertTrue(audit["baseline_results_match_start_commit"])
        with self.assertRaises(ValueError): core.read_json(Path("C:/not-a-project-file.json"))

    def test_phase13_and_phase14_integrations_preserve_boundaries(self):
        report = core.defensive_assessment(transmitted=1000, sifted=500,
            compared=300, errors=12, confidence=.95, limit=.05,
            x_counts=(150, 6), z_counts=(150, 6))
        self.assertEqual(report["metrics"]["observed_qber"]["value"], .04)
        self.assertFalse(report["security_limitations"]["is_finite_key_security_certification"])
        theorem = core.finite_key_demo()
        self.assertEqual(theorem["numerical_evaluation"]["components"][
            "integer_floor_bound_bits"], 588532)
        self.assertFalse(theorem["security_applicability"]["certified"])
        self.assertEqual(theorem["security_applicability"]["expert_review_status"], "not_performed")

    def test_benign_bb84_is_seeded_and_bounded(self):
        a = core.benign_bb84(48, 123, "Identity", 0)
        b = core.benign_bb84(48, 123, "Identity", 0)
        self.assertEqual(a["alice_bits"], b["alice_bits"])
        self.assertEqual(a["bob_bits"], b["bob_bits"])
        self.assertLessEqual(a["sifted_key_length"], 48)
        self.assertGreaterEqual(a["qber"], 0)

    def test_model_traces_are_source_derived_and_fixed(self):
        data = core.fixed_models()
        self.assertEqual(data["cgan"]["model"].parameter_count, 20101)
        self.assertEqual(data["discriminator"]["model"].parameter_count, 9345)
        self.assertEqual(len(data["qgan"]["trace"]["gate_operations"]), 14)
        self.assertAlmostEqual(float(data["qgan"]["output"]["quantum_probabilities"].sum()), 1.0)

    def test_manual_training_is_disposable_forward_update(self):
        result = core.training_example()
        self.assertNotEqual(result["parameter_before"], result["parameter_after"])
        self.assertIn("loss_g", result["result"])

    def test_core_has_no_frontend_imports_and_data_remains_unchanged(self):
        forbidden={"streamlit","plotly","frontend"}
        for path in (core.ROOT/"from_scratch").rglob("*.py"):
            tree=ast.parse(path.read_text(encoding="utf-8"))
            imported=set()
            for node in ast.walk(tree):
                if isinstance(node,ast.Import): imported|={alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node,ast.ImportFrom) and node.module: imported.add(node.module.split(".")[0])
            self.assertFalse(imported & forbidden,path)
        dataset_hash=hashlib.sha256(core.DATASET.read_bytes()).hexdigest()
        baseline_hash=hashlib.sha256(core.BASELINES.read_bytes()).hexdigest()
        core.defensive_records();core.read_json(core.BASELINES)
        self.assertEqual(hashlib.sha256(core.DATASET.read_bytes()).hexdigest(),dataset_hash)
        self.assertEqual(hashlib.sha256(core.BASELINES.read_bytes()).hexdigest(),baseline_hash)


if __name__ == "__main__":
    unittest.main()
