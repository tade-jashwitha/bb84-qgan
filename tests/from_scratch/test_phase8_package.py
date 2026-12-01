"""Phase 8 configuration, pipeline, provenance, and safe checkpoint tests."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from from_scratch.checkpoint import (CheckpointError, load_checkpoint, restore_model,
    restore_optimizer, save_checkpoint)
from from_scratch.config import (ModelConfig, PipelineConfig, pipeline_config_from_dict,
    pipeline_config_to_dict, build_model)
from from_scratch.synthetic_demo_pipeline import run_demo, verify_reproducibility_and_checkpoint
from from_scratch.reproducibility import create_rng_streams
from from_scratch.training.adam_optimizer import AdamOptimizer
from from_scratch.training.synthetic_training_step import direct_parameters


class ConfigurationTests(unittest.TestCase):
    def test_jsonable_config_round_trip(self):
        config = PipelineConfig()
        restored = pipeline_config_from_dict(json.loads(json.dumps(pipeline_config_to_dict(config))))
        self.assertEqual(config, restored)

    def test_rejects_unsupported_precision_and_architecture(self):
        with self.assertRaises(ValueError):
            ModelConfig("classical_generator", dtype="float16")
        with self.assertRaises(ValueError):
            pipeline_config_from_dict({"unknown": 1})

    def test_named_rng_streams_repeat_and_are_independent(self):
        a, sa = create_rng_streams(9, ("a", "b"))
        b, sb = create_rng_streams(9, ("a", "b"))
        self.assertEqual(sa, sb)
        self.assertTrue(np.array_equal(a["a"].random(8), b["a"].random(8)))
        self.assertNotEqual(sa["a"], sa["b"])


class PipelineTests(unittest.TestCase):
    def test_integrated_synthetic_pipeline_shapes_and_provenance(self):
        result = run_demo(PipelineConfig(seed=52))
        self.assertEqual(result["dataset"]["condition_shape"], (1, 2))
        self.assertEqual(result["dataset"]["policy_shape"], (1, 5))
        self.assertEqual(result["discriminator"]["logits"].shape, (2, 1))
        self.assertEqual(result["training"]["adam_g_step"], 1)
        self.assertTrue(result["training"]["discriminator_parameters_unchanged_in_g_step"])
        metadata = result["metadata"]
        self.assertEqual(len(metadata["bb84_engine_child_seeds"]), 4)
        self.assertEqual(len(metadata["effective_model_seeds"]), 3)

    def test_repeated_pipeline_and_synthetic_checkpoint_resume(self):
        result = verify_reproducibility_and_checkpoint(PipelineConfig(seed=73))
        self.assertTrue(result["reproducible_repeated_run"])
        self.assertTrue(result["model_checkpoint_round_trip"])
        self.assertTrue(result["optimizer_state_round_trip"])


class SafeCheckpointTests(unittest.TestCase):
    def test_parameter_optimizer_round_trip_and_no_overwrite(self):
        config = ModelConfig("classical_generator", latent_dim=3, hidden_dims=(5, 4), seed=11)
        model = build_model(config)
        params = direct_parameters(model, "generator")
        optimizer = AdamOptimizer(params, lr=2e-4)
        optimizer.step({k: np.full_like(v, .01) for k, v in params.items()})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "synthetic"
            save_checkpoint(path, model, configuration=config,
                provenance={"kind": "test-only", "seed": 11}, optimizer=optimizer)
            loaded = load_checkpoint(path, expected_architecture="classical_generator",
                                     expected_configuration=config)
            restored_model = restore_model(loaded)
            restored_opt = restore_optimizer(restored_model, loaded)
            self.assertEqual(restored_opt.step_count, 1)
            for name, value in direct_parameters(restored_model, "generator").items():
                np.testing.assert_array_equal(value, params[name])
            with self.assertRaises(FileExistsError):
                save_checkpoint(path, model, configuration=config)

    def test_hash_tampering_is_rejected(self):
        config = ModelConfig("classical_generator", latent_dim=2, hidden_dims=(3,), seed=2)
        model = build_model(config)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tamper"
            save_checkpoint(path, model, configuration=config)
            archive = path / "arrays.npz"
            with archive.open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaises(CheckpointError):
                load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
