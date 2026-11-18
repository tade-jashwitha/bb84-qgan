"""Regression and validation tests for Phase 5A: Dataset and Classical cGAN Corrections.

Covers:
1. Task 1: Null Handling and procedural separation.
2. Task 2: Strict partition matching, invalid/missing/unexpected partition exclusion, and cross-partition isolation.
3. Task 3: Attack-family consistency across encoding, generator heads, discriminator inputs, and decoding.
4. Task 4: Training dynamics (importance weights, Gumbel-Softmax temperature schedule, straight-through gradients, policy diversity).
5. Task 5: Condition normalization (training-only fitting, exact invertibility, identity mode preservation for legacy checkpoints).
"""

import math
import os
import unittest
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.cgan.dataset import (
    BB84PolicyDataset,
    VALID_PARTITIONS,
    create_dataloaders,
    record_to_policy_tensors,
)
from src.cgan.models import (
    ConditionalDiscriminator,
    ConditionalGenerator,
    canonical_mask_policy,
    decode_policy_tensor,
)
from src.cgan.normalization import (
    ConditionNormalizer,
    TRAIN_C01_C16_Q_BUDGET_MEAN,
    TRAIN_C01_C16_Q_BUDGET_STD,
    TRAIN_C01_C16_Q_BUDGET_MIN,
    TRAIN_C01_C16_Q_BUDGET_MAX,
    TRAIN_C01_C16_GAMMA_HAT_MEAN,
    TRAIN_C01_C16_GAMMA_HAT_STD,
    TRAIN_C01_C16_GAMMA_HAT_MIN,
    TRAIN_C01_C16_GAMMA_HAT_MAX,
)
from src.cgan.policy_engine import cGANPolicyEngine, OperationalDecision
from src.dataset.generator import (
    execute_single_simulation,
    generate_environmental_condition,
    get_full_environmental_conditions,
)
from src.dataset.policy_generator import (
    get_all_attack_configurations,
    get_attack_configuration,
)
from src.dataset.schema import (
    AttackConfiguration,
    AttackFamily,
    AttackParameters,
    DatasetContainer,
    DatasetRecord,
    EnvironmentalCondition,
    StatisticalFeasibility,
)


class TestTask1NullHandling(unittest.TestCase):
    """Test suite for Task 1: Clean separation and consistent treatment of Null attacks."""

    @classmethod
    def setUpClass(cls):
        dataset_path = "results/full_training_dataset.json"
        if os.path.exists(dataset_path):
            cls.container = DatasetContainer.load_json(dataset_path)
            cls.records = cls.container.records
        else:
            cls.records = []

    def test_null_excluded_from_discriminator_training_loader(self):
        """Null records must be excluded from active cGAN training partition by default."""
        if not self.records:
            self.skipTest("full_training_dataset.json not found.")

        # Train partition with default include_null=False
        train_ds = BB84PolicyDataset(records=self.records, partition="train", filter_feasible=True)
        # Verify zero Null records in train_ds
        families = [r.attack_family for r in train_ds.filtered_records]
        self.assertNotIn(AttackFamily.NULL, families)
        self.assertGreater(len(train_ds), 0)
        # All records should be PIR or Unitary Probe
        for fam in families:
            self.assertIn(fam, (AttackFamily.PROBABILISTIC_INTERCEPT_RESEND, AttackFamily.UNITARY_PROBE))

    def test_null_included_when_explicitly_requested(self):
        """Null records must be retained when include_null=True is specified."""
        if not self.records:
            self.skipTest("full_training_dataset.json not found.")

        ds_with_null = BB84PolicyDataset(
            records=self.records,
            partition="train",
            filter_feasible=True,
            include_null=True,
        )
        families = [r.attack_family for r in ds_with_null.filtered_records]
        self.assertIn(AttackFamily.NULL, families)

    def test_create_dataloaders_excludes_null_by_default(self):
        """create_dataloaders factory must produce active-only attack datasets."""
        if not self.records:
            self.skipTest("full_training_dataset.json not found.")

        loaders = create_dataloaders(self.records, batch_size=32)
        for part_key in ("train_dataset", "val_dataset", "test_dataset"):
            ds = loaders[part_key]
            fams = [r.attack_family for r in ds.filtered_records]
            self.assertNotIn(AttackFamily.NULL, fams)

    def test_null_record_tensor_mapping(self):
        """Null record maps to the canonical zero vector in R^5."""
        cond = generate_environmental_condition("C01", p_depol=0.02, q_budget=0.05, seed_calib=101)
        null_config = get_attack_configuration("ATT-00")
        rec = execute_single_simulation(cond, null_config, seed_sim=101, n_pulses=500)

        c_t, p_t, i_gain = record_to_policy_tensors(rec)
        self.assertEqual(p_t.shape, (5,))
        np.testing.assert_allclose(p_t.tolist(), [0.0, 0.0, 0.0, 0.0, 0.0], atol=1e-7)
        self.assertEqual(i_gain, 0.0)

    def test_null_available_for_policy_engine_fallback(self):
        """Null configuration ATT-00 must be available for policy engine channel evaluation."""
        null_cfg = get_attack_configuration("ATT-00")
        self.assertEqual(null_cfg.family, AttackFamily.NULL)
        self.assertEqual(null_cfg.theoretical_disturbance, 0.0)


class TestTask2PartitionFiltering(unittest.TestCase):
    """Test suite for Task 2: Strict partition matching and cross-partition isolation."""

    def setUp(self):
        # Create base test records
        c_train = generate_environmental_condition("C01", p_depol=0.01, q_budget=0.05, seed_calib=101)
        c_train = EnvironmentalCondition(**{**c_train.__dict__, "partition": "train"})

        c_val = generate_environmental_condition("C17", p_depol=0.02, q_budget=0.05, seed_calib=102)
        c_val = EnvironmentalCondition(**{**c_val.__dict__, "partition": "val"})

        c_test = generate_environmental_condition("C21", p_depol=0.05, q_budget=0.05, seed_calib=103)
        c_test = EnvironmentalCondition(**{**c_test.__dict__, "partition": "test"})

        c_none = generate_environmental_condition("C99", p_depol=0.01, q_budget=0.05, seed_calib=104)
        c_none = EnvironmentalCondition(**{**c_none.__dict__, "partition": None})

        c_empty = generate_environmental_condition("C98", p_depol=0.01, q_budget=0.05, seed_calib=105)
        c_empty = EnvironmentalCondition(**{**c_empty.__dict__, "partition": ""})

        c_unknown = generate_environmental_condition("C97", p_depol=0.01, q_budget=0.05, seed_calib=106)
        c_unknown = EnvironmentalCondition(**{**c_unknown.__dict__, "partition": "experimental"})

        att = get_attack_configuration("ATT-02")
        self.r_train = execute_single_simulation(c_train, att, seed_sim=101, n_pulses=500)
        self.r_val = execute_single_simulation(c_val, att, seed_sim=102, n_pulses=500)
        self.r_test = execute_single_simulation(c_test, att, seed_sim=103, n_pulses=500)
        self.r_none = execute_single_simulation(c_none, att, seed_sim=104, n_pulses=500)
        self.r_empty = execute_single_simulation(c_empty, att, seed_sim=105, n_pulses=500)
        self.r_unknown = execute_single_simulation(c_unknown, att, seed_sim=106, n_pulses=500)

        self.mixed_records = [
            self.r_train, self.r_val, self.r_test,
            self.r_none, self.r_empty, self.r_unknown,
        ]

    def test_invalid_partition_name_raises_error(self):
        """Invalid partition argument must raise ValueError."""
        with self.assertRaises(ValueError):
            BB84PolicyDataset(records=self.mixed_records, partition="training")  # Must be 'train'
        with self.assertRaises(ValueError):
            BB84PolicyDataset(records=self.mixed_records, partition="TRAIN")
        with self.assertRaises(ValueError):
            BB84PolicyDataset(records=self.mixed_records, partition="dev")

    def test_none_empty_and_unknown_partitions_excluded_from_train(self):
        """Records with partition None, empty string, or unexpected labels must never enter 'train'."""
        ds_train = BB84PolicyDataset(records=self.mixed_records, partition="train", filter_feasible=False)
        self.assertEqual(len(ds_train), 1)
        self.assertEqual(ds_train.filtered_records[0].condition.partition, "train")

    def test_none_empty_and_unknown_partitions_excluded_from_val(self):
        """Records with partition None, empty string, or unexpected labels must never enter 'val'."""
        ds_val = BB84PolicyDataset(records=self.mixed_records, partition="val", filter_feasible=False)
        self.assertEqual(len(ds_val), 1)
        self.assertEqual(ds_val.filtered_records[0].condition.partition, "val")

    def test_none_empty_and_unknown_partitions_excluded_from_test(self):
        """Records with partition None, empty string, or unexpected labels must never enter 'test'."""
        ds_test = BB84PolicyDataset(records=self.mixed_records, partition="test", filter_feasible=False)
        self.assertEqual(len(ds_test), 1)
        self.assertEqual(ds_test.filtered_records[0].condition.partition, "test")

    def test_cross_partition_isolation(self):
        """Train, validation, and test datasets must have strictly disjoint condition sets."""
        dataset_path = "results/full_training_dataset.json"
        if not os.path.exists(dataset_path):
            self.skipTest("full_training_dataset.json not found.")

        container = DatasetContainer.load_json(dataset_path)
        ds_train = BB84PolicyDataset(records=container.records, partition="train", filter_feasible=False)
        ds_val = BB84PolicyDataset(records=container.records, partition="val", filter_feasible=False)
        ds_test = BB84PolicyDataset(records=container.records, partition="test", filter_feasible=False)

        train_conds = {r.condition.condition_id for r in ds_train.filtered_records}
        val_conds = {r.condition.condition_id for r in ds_val.filtered_records}
        test_conds = {r.condition.condition_id for r in ds_test.filtered_records}

        self.assertTrue(train_conds.isdisjoint(val_conds))
        self.assertTrue(train_conds.isdisjoint(test_conds))
        self.assertTrue(val_conds.isdisjoint(test_conds))
        self.assertEqual(len(train_conds), 16)
        self.assertEqual(len(val_conds), 4)
        self.assertEqual(len(test_conds), 4)


class TestTask3AttackFamilyConsistency(unittest.TestCase):
    """Test suite for Task 3: Attack-family consistency and validation."""

    def setUp(self):
        self.generator = ConditionalGenerator(latent_dim=8, condition_dim=2, hidden_dims=[32, 32])
        self.discriminator = ConditionalDiscriminator(policy_dim=5, condition_dim=2, hidden_dims=[32, 16])

    def test_generator_output_heads_and_simplex(self):
        """Generator must output family weights strictly on the 1-simplex (w_pir + w_probe = 1.0)."""
        b = 10
        z = torch.randn(b, 8)
        c = torch.tensor([[0.05, 0.01]] * b)
        out = self.generator(z, c, use_gumbel=False)

        weights = out["family_weights"]
        self.assertEqual(weights.shape, (b, 2))
        row_sums = weights.sum(dim=-1).detach().numpy()
        np.testing.assert_allclose(row_sums, np.ones(b), atol=1e-5)

    def test_discriminator_input_shape_consistency(self):
        """Discriminator must accept concatenated (a_masked, c) of dimension 5 + 2 = 7."""
        b = 8
        a = torch.rand(b, 5)
        c = torch.tensor([[0.08, 0.015]] * b)
        logit = self.discriminator(a, c)
        self.assertEqual(logit.shape, (b, 1))

    def test_decode_policy_tensor_pir(self):
        """decode_policy_tensor must decode PIR tensor correctly."""
        # [w_pir=1.0, w_probe=0.0, alpha=0.30, beta=0.70, theta_norm=0.0]
        pir_tensor = torch.tensor([1.0, 0.0, 0.30, 0.70, 0.0])
        family, params, dist = decode_policy_tensor(pir_tensor)
        self.assertEqual(family, "Probabilistic Intercept-Resend")
        self.assertAlmostEqual(params["alpha"], 0.30, places=4)
        self.assertAlmostEqual(params["beta"], 0.70, places=4)
        self.assertAlmostEqual(dist, 0.30 / 4.0, places=4)

    def test_decode_policy_tensor_probe(self):
        """decode_policy_tensor must decode Unitary Probe tensor correctly."""
        # [w_pir=0.0, w_probe=1.0, 0, 0, theta_norm=0.50]
        probe_tensor = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.50])
        family, params, dist = decode_policy_tensor(probe_tensor)
        self.assertEqual(family, "Unitary Probe")
        expected_theta = (math.pi / 4.0) * 0.50
        self.assertAlmostEqual(params["theta_E_rad"], expected_theta, places=4)
        self.assertAlmostEqual(dist, math.sin(expected_theta) ** 2, places=4)

    def test_decode_policy_tensor_nan_raises_error(self):
        """decode_policy_tensor must reject NaN values."""
        bad_tensor = torch.tensor([float("nan"), 0.5, 0.1, 0.2, 0.3])
        with self.assertRaises(ValueError):
            decode_policy_tensor(bad_tensor)


class TestTask4TrainingDynamics(unittest.TestCase):
    """Test suite for Task 4: Training dynamics, importance weights, and Gumbel-Softmax."""

    def test_importance_sampling_weights_finite_and_positive(self):
        """Importance weights exp(I_AE / tau_I) must be strictly positive and finite."""
        cond = generate_environmental_condition("C01", p_depol=0.01, q_budget=0.05, seed_calib=101)
        att_pir = get_attack_configuration("ATT-08")
        att_probe = get_attack_configuration("ATT-04")

        rec1 = execute_single_simulation(cond, att_pir, seed_sim=101, n_pulses=500)
        rec2 = execute_single_simulation(cond, att_probe, seed_sim=102, n_pulses=500)

        ds = BB84PolicyDataset(records=[rec1, rec2], filter_feasible=False, tau_I=0.10)
        self.assertEqual(len(ds.sample_weights), 2)
        for w in ds.sample_weights.numpy():
            self.assertGreater(w, 0.0)
            self.assertTrue(math.isfinite(w))

    def test_gumbel_softmax_straight_through_gradients(self):
        """Gradients must flow back through straight-through Gumbel-Softmax (hard=True)."""
        gen = ConditionalGenerator(latent_dim=4, condition_dim=2, hidden_dims=[16])
        gen.train()

        z = torch.randn(4, 4, requires_grad=True)
        c = torch.tensor([[0.08, 0.01]] * 4)

        out = gen(z, c, tau=0.5, hard=True, use_gumbel=True)
        masked_policy = out["masked_policy"]

        # Dummy loss on masked policy
        loss = masked_policy.sum()
        loss.backward()

        # Verify non-zero gradients on family_head
        self.assertIsNotNone(gen.family_head.weight.grad)
        grad_norm = float(gen.family_head.weight.grad.norm())
        self.assertGreater(grad_norm, 0.0)

    def test_gumbel_temperature_annealing_schedule(self):
        """Verify standard Gumbel temperature schedule progression."""
        tau_0 = 1.0
        tau_min = 0.20
        tau_decay = 0.985

        def get_tau(epoch):
            return max(tau_min, tau_0 * (tau_decay ** epoch))

        self.assertAlmostEqual(get_tau(0), 1.0, places=4)
        self.assertLess(get_tau(50), 0.50)
        self.assertGreaterEqual(get_tau(50), tau_min)
        self.assertEqual(get_tau(200), tau_min)

    def test_policy_diversity(self):
        """Generated continuous parameters across latent samples must exhibit variance > 0."""
        gen = ConditionalGenerator(latent_dim=16, condition_dim=2, hidden_dims=[64, 64])
        gen.eval()
        c = torch.tensor([[0.08, 0.015]] * 30)

        out = gen.sample_policy(c, num_samples=30)
        alphas = out["alpha"].numpy().flatten()
        thetas = out["theta_E_rad"].numpy().flatten()

        self.assertGreater(float(np.std(alphas)), 1e-4)
        self.assertGreater(float(np.std(thetas)), 1e-4)


class TestTask5ConditionNormalization(unittest.TestCase):
    """Test suite for Task 5: Observable condition normalization."""

    def test_precomputed_training_partition_statistics(self):
        """Precomputed statistics must match training partition C01–C16 exactly."""
        self.assertAlmostEqual(TRAIN_C01_C16_Q_BUDGET_MEAN, 0.08, places=4)
        self.assertAlmostEqual(TRAIN_C01_C16_Q_BUDGET_MIN, 0.05, places=4)
        self.assertAlmostEqual(TRAIN_C01_C16_Q_BUDGET_MAX, 0.11, places=4)
        self.assertAlmostEqual(TRAIN_C01_C16_GAMMA_HAT_MIN, 0.00, places=4)
        self.assertAlmostEqual(TRAIN_C01_C16_GAMMA_HAT_MAX, 0.036, places=4)

    def test_zscore_normalization_and_invertibility(self):
        """Z-score transformation must be exactly invertible."""
        normalizer = ConditionNormalizer(mode="zscore")
        c_raw = torch.tensor([[0.05, 0.01], [0.08, 0.02], [0.11, 0.03]], dtype=torch.float32)

        c_norm = normalizer.transform(c_raw)
        c_reconstructed = normalizer.inverse_transform(c_norm)

        np.testing.assert_allclose(c_reconstructed.numpy(), c_raw.numpy(), atol=1e-6)

    def test_minmax_normalization_bounds(self):
        """MinMax transformation of training boundary points must map into [0.0, 1.0]."""
        normalizer = ConditionNormalizer(mode="minmax")
        c_corners = torch.tensor([[0.05, 0.00], [0.11, 0.036]], dtype=torch.float32)

        c_norm = normalizer.transform(c_corners)
        np.testing.assert_allclose(c_norm[0].numpy(), [0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(c_norm[1].numpy(), [1.0, 1.0], atol=1e-5)

    def test_raw_identity_mode_preserves_unmodified_inputs(self):
        """Raw/identity mode must pass through inputs untouched for legacy checkpoint compatibility."""
        normalizer = ConditionNormalizer(mode="raw")
        c_raw = torch.tensor([[0.05, 0.025], [0.11, 0.040]])
        c_out = normalizer.transform(c_raw)
        np.testing.assert_allclose(c_out.numpy(), c_raw.numpy(), atol=1e-7)

    def test_normalizer_fitting_strictly_on_train_partition(self):
        """fit_from_training_records must reject datasets with zero training partition records."""
        c_val = generate_environmental_condition("C17", p_depol=0.02, q_budget=0.05, seed_calib=101)
        c_val = EnvironmentalCondition(**{**c_val.__dict__, "partition": "val"})
        att = get_attack_configuration("ATT-02")
        val_rec = execute_single_simulation(c_val, att, seed_sim=101, n_pulses=500)

        with self.assertRaises(ValueError):
            ConditionNormalizer.fit_from_training_records([val_rec])

    def test_policy_engine_condition_normalizer_integration(self):
        """cGANPolicyEngine must correctly utilize normalizer when provided."""
        gen = ConditionalGenerator(latent_dim=8, condition_dim=2, hidden_dims=[32])
        normalizer = ConditionNormalizer(mode="zscore")
        engine = cGANPolicyEngine(generator=gen, normalizer=normalizer)

        cond = generate_environmental_condition("C01", p_depol=0.02, q_budget=0.05, seed_calib=101)
        candidates = engine.propose_candidate_configurations(condition=cond, num_candidates=4, seed=42)
        self.assertEqual(len(candidates), 4)
        for cand in candidates:
            self.assertIn(cand.family, (AttackFamily.PROBABILISTIC_INTERCEPT_RESEND, AttackFamily.UNITARY_PROBE))


if __name__ == "__main__":
    unittest.main()
