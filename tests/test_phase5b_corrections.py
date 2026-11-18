"""Comprehensive unit and regression tests for Phase 5B corrections.

Validates:
1. Issue 13 (Task 1): Statistical boundary handling, NaN/infinity guards, invalid probabilities,
   integer count checks, and zero-sample protections in binary_entropy, compute_wilson_score_interval,
   classify_feasibility, and execute_single_simulation.
2. Issue 14 (Task 2): Calibration uncertainty vs test-bit margin vs attack disturbance distinction.
3. Issue 15 (Task 3): Exact physical simulation budget accounting (15 active + 1 Null = 16 queries total).
4. Issue 16 (Task 4): Tri-case decision logic respecting three-state feasibility (Feasible, Indeterminate, Infeasible).
5. Issues 17-18: Preservation of true analytical disturbance and decoupled independent confirmation.
"""

import math
import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import torch

from src.bb84.attacks import binary_entropy, FuchsPeresBrandtProbe, InterceptResendAttack
from src.cgan.models import ConditionalGenerator
from src.cgan.policy_engine import OperationalDecision, cGANPolicyEngine
from src.dataset.generator import execute_single_simulation, generate_environmental_condition
from src.dataset.policy_generator import get_attack_configuration
from src.dataset.schema import (
    AttackConfiguration,
    AttackFamily,
    AttackParameters,
    EnvironmentalCondition,
    RawObservation,
    DerivedEvaluation,
    DatasetRecord,
    StatisticalFeasibility,
)
from src.dataset.statistics import (
    classify_feasibility,
    compute_empirical_frequencies,
    compute_wilson_score_interval,
    get_standard_normal_quantile,
)


class TestTask1StatisticalValidation(unittest.TestCase):
    """Test suite for Issue 13: Edge cases, boundaries, invalid inputs, NaN, inf, and sample counts."""

    def test_binary_entropy_valid_boundaries(self):
        """binary_entropy must compute exact values at boundaries 0.0, 1.0, and 0.5."""
        self.assertEqual(binary_entropy(0.0), 0.0)
        self.assertEqual(binary_entropy(1.0), 0.0)
        self.assertAlmostEqual(binary_entropy(0.5), 1.0, places=7)
        self.assertAlmostEqual(binary_entropy(0.1), 0.46899559, places=6)
        self.assertAlmostEqual(binary_entropy(0.9), 0.46899559, places=6)

    def test_binary_entropy_numerical_tolerance(self):
        """binary_entropy must accept minor floating precision deviations near 0 and 1."""
        self.assertEqual(binary_entropy(-1e-13), 0.0)
        self.assertEqual(binary_entropy(1.0 + 1e-13), 0.0)

    def test_binary_entropy_invalid_probabilities_raise_error(self):
        """binary_entropy must reject negative, >1, NaN, and infinite inputs."""
        with self.assertRaises(ValueError):
            binary_entropy(-0.1)
        with self.assertRaises(ValueError):
            binary_entropy(1.1)
        with self.assertRaises(ValueError):
            binary_entropy(float("nan"))
        with self.assertRaises(ValueError):
            binary_entropy(float("inf"))
        with self.assertRaises(ValueError):
            binary_entropy(float("-inf"))

    def test_binary_entropy_type_validation(self):
        """binary_entropy must reject non-numeric inputs and booleans."""
        with self.assertRaises(TypeError):
            binary_entropy(True)
        with self.assertRaises(TypeError):
            binary_entropy(False)
        with self.assertRaises(TypeError):
            binary_entropy("0.5")
        with self.assertRaises(TypeError):
            binary_entropy(None)

    def test_wilson_interval_nan_and_inf_validation(self):
        """compute_wilson_score_interval must reject NaN or infinite inputs."""
        with self.assertRaises(ValueError):
            compute_wilson_score_interval(float("nan"), 100)
        with self.assertRaises(ValueError):
            compute_wilson_score_interval(10, float("nan"))
        with self.assertRaises(ValueError):
            compute_wilson_score_interval(10, 100, confidence=float("nan"))
        with self.assertRaises(ValueError):
            compute_wilson_score_interval(float("inf"), 100)
        with self.assertRaises(ValueError):
            compute_wilson_score_interval(10, float("inf"))
        with self.assertRaises(ValueError):
            compute_wilson_score_interval(10, 100, confidence=float("inf"))

    def test_wilson_interval_integer_type_enforcement(self):
        """compute_wilson_score_interval must reject boolean or non-integer counts."""
        with self.assertRaises(TypeError):
            compute_wilson_score_interval(True, 100)
        with self.assertRaises(TypeError):
            compute_wilson_score_interval(10, False)
        with self.assertRaises(TypeError):
            compute_wilson_score_interval(10.5, 100)
        with self.assertRaises(TypeError):
            compute_wilson_score_interval(10, 100.5)

    def test_wilson_interval_bounds(self):
        """compute_wilson_score_interval must enforce n >= 1 and 0 <= k <= n."""
        with self.assertRaises(ValueError):
            compute_wilson_score_interval(0, 0)
        with self.assertRaises(ValueError):
            compute_wilson_score_interval(-1, 100)
        with self.assertRaises(ValueError):
            compute_wilson_score_interval(101, 100)

        # Boundary checks
        res_zero = compute_wilson_score_interval(0, 100)
        self.assertEqual(res_zero.lcb, 0.0)
        self.assertGreater(res_zero.ucb, 0.0)

        res_full = compute_wilson_score_interval(100, 100)
        self.assertEqual(res_full.ucb, 1.0)
        self.assertLess(res_full.lcb, 1.0)

    def test_classify_feasibility_validation(self):
        """classify_feasibility must reject NaN, inf, invalid ranges, and q_lcb > q_ucb."""
        with self.assertRaises(ValueError):
            classify_feasibility(float("nan"), 0.05, 0.05)
        with self.assertRaises(ValueError):
            classify_feasibility(0.02, float("nan"), 0.05)
        with self.assertRaises(ValueError):
            classify_feasibility(0.02, 0.05, float("nan"))
        with self.assertRaises(ValueError):
            classify_feasibility(float("inf"), 0.05, 0.05)
        with self.assertRaises(ValueError):
            classify_feasibility(-0.01, 0.05, 0.05)
        with self.assertRaises(ValueError):
            classify_feasibility(0.02, 1.05, 0.05)
        with self.assertRaises(ValueError):
            classify_feasibility(0.02, 0.05, -0.01)
        with self.assertRaises(ValueError):
            classify_feasibility(0.06, 0.04, 0.05)  # q_lcb > q_ucb

    def test_execute_single_simulation_zero_samples_raises_error(self):
        """execute_single_simulation must raise ValueError when test bits are insufficient (zero samples)."""
        cond = generate_environmental_condition("C01", p_depol=0.01, q_budget=0.08, seed_calib=101)
        att = get_attack_configuration("ATT-00")

        # rho_test = 0.0 produces n_test = 0
        with self.assertRaises(ValueError):
            execute_single_simulation(cond, att, seed_sim=101, n_pulses=500, rho_test=0.0)


class TestTask2CalibrationUncertainty(unittest.TestCase):
    """Test suite for Issue 14: Distinguishing calibration uncertainty from test margin and disturbance."""

    def test_calibration_uncertainty_calculation(self):
        """EnvironmentalCondition must correctly compute binomial standard error on pilot pulses."""
        cond = generate_environmental_condition("C01", p_depol=0.04, q_budget=0.05, seed_calib=101)
        self.assertGreater(cond.gamma_noise_hat, 0.0)
        self.assertEqual(cond.n_calib, 1000)

        # Theoretical calibration standard error: sqrt(q_env * (1 - q_env) / n_calib)
        expected_sigma = math.sqrt(cond.q_env * (1.0 - cond.q_env) / cond.n_calib)
        self.assertAlmostEqual(cond.sigma_calib, expected_sigma, places=6)

        # Empirical calibration standard error estimate
        sigma_est = cond.sigma_estimated
        expected_sigma_est = math.sqrt(cond.gamma_noise_hat * (1.0 - cond.gamma_noise_hat) / cond.n_calib)
        self.assertAlmostEqual(sigma_est, expected_sigma_est, places=6)

    def test_uncertainty_separation(self):
        """Verify calibration SE, test-bit Wilson margin, and analytical attack disturbance are distinct quantities."""
        cond = generate_environmental_condition("C01", p_depol=0.02, q_budget=0.05, seed_calib=101)
        att = get_attack_configuration("ATT-02")  # Unitary probe theta_E = 0.10
        rec = execute_single_simulation(cond, att, seed_sim=101, n_pulses=1000, rho_test=0.50)

        # 1. Calibration uncertainty
        sigma_calib = cond.sigma_calib
        self.assertGreater(sigma_calib, 0.0)

        # 2. Observed finite-sample test uncertainty
        wilson_margin = rec.derived_evaluation.wilson_margin
        self.assertGreater(wilson_margin, 0.0)

        # 3. Analytical attack disturbance
        d_attack = math.sin(rec.attack_parameters.theta_E_rad) ** 2
        self.assertAlmostEqual(d_attack, math.sin(0.10) ** 2, places=6)

        # Verify quantities have distinct physical meanings and values
        self.assertNotEqual(sigma_calib, wilson_margin)
        self.assertNotEqual(wilson_margin, d_attack)


class TestTask3PhysicalQueryAccounting(unittest.TestCase):
    """Test suite for Issue 15: Exact physical simulation query accounting (15 active + 1 Null = 16 queries)."""

    def setUp(self):
        self.generator = ConditionalGenerator(latent_dim=8, condition_dim=2, hidden_dims=[32])
        self.engine = cGANPolicyEngine(generator=self.generator)

    def test_default_query_budget_is_exactly_16(self):
        """evaluate_and_select_policy must execute exactly 15 active + 1 Null = 16 physical simulations."""
        cond = generate_environmental_condition("C01", p_depol=0.01, q_budget=0.08, seed_calib=101)
        res = self.engine.evaluate_and_select_policy(
            condition=cond,
            num_candidates=16,
            seed_eval=501,
            n_pulses=500,
        )

        self.assertEqual(res["active_candidate_simulations"], 15)
        self.assertEqual(res["null_reference_simulations"], 1)
        self.assertEqual(res["total_selection_simulations"], 16)
        self.assertEqual(res["query_budget_consumed"], 16)
        self.assertEqual(res["independent_confirmation_simulations"], 0)
        self.assertEqual(len(res["candidate_records"]), 15)
        self.assertEqual(len(res["all_selection_records"]), 16)

    def test_custom_query_budget_accounting(self):
        """Custom budget K must evaluate exactly (K-1) active candidates and 1 Null reference."""
        cond = generate_environmental_condition("C01", p_depol=0.01, q_budget=0.08, seed_calib=101)
        res = self.engine.evaluate_and_select_policy(
            condition=cond,
            num_candidates=6,
            seed_eval=502,
            n_pulses=500,
        )

        self.assertEqual(res["active_candidate_simulations"], 5)
        self.assertEqual(res["null_reference_simulations"], 1)
        self.assertEqual(res["total_selection_simulations"], 6)
        self.assertEqual(res["query_budget_consumed"], 6)
        self.assertEqual(len(res["candidate_records"]), 5)
        self.assertEqual(len(res["all_selection_records"]), 6)

    def test_invalid_query_budget_raises_error(self):
        """num_candidates < 2 must raise ValueError."""
        cond = generate_environmental_condition("C01", p_depol=0.01, q_budget=0.08, seed_calib=101)
        with self.assertRaises(ValueError):
            self.engine.evaluate_and_select_policy(cond, num_candidates=1)
        with self.assertRaises(ValueError):
            self.engine.evaluate_and_select_policy(cond, num_candidates=0)

    def test_no_hidden_simulations_when_all_active_fail(self):
        """When all active candidates are infeasible, total queries must remain exactly 16 (no hidden 17th)."""
        # Tight budget Q_budget = 0.01 forces active attacks to fail
        cond = generate_environmental_condition("C01", p_depol=0.005, q_budget=0.01, seed_calib=101)

        res = self.engine.evaluate_and_select_policy(
            condition=cond,
            num_candidates=16,
            seed_eval=503,
            n_pulses=500,
        )

        self.assertEqual(res["active_candidate_simulations"], 15)
        self.assertEqual(res["null_reference_simulations"], 1)
        self.assertEqual(res["total_selection_simulations"], 16)
        self.assertEqual(res["query_budget_consumed"], 16)
        self.assertIn(res["decision"], [
            OperationalDecision.CASE_B_NULL_FALLBACK,
            OperationalDecision.CASE_B_NULL_INDETERMINATE,
            OperationalDecision.CASE_C_CHANNEL_ABORT,
        ])


class TestTask4ThreeStateFeasibility(unittest.TestCase):
    """Test suite for Issue 16: Three-state feasibility logic (Case A, B-Feasible, B-Indeterminate, Case C)."""

    def setUp(self):
        self.generator = ConditionalGenerator(latent_dim=8, condition_dim=2, hidden_dims=[32])
        self.engine = cGANPolicyEngine(generator=self.generator)

    def test_case_a_active_feasible_selection(self):
        """When at least one active attack is feasible, Case A must be selected."""
        cond = generate_environmental_condition("C01", p_depol=0.005, q_budget=0.10, seed_calib=101)
        res = self.engine.evaluate_and_select_policy(
            condition=cond,
            num_candidates=4,
            seed_eval=101,
            n_pulses=500,
        )

        if res["num_feasible"] > 0:
            self.assertEqual(res["decision"], OperationalDecision.CASE_A_ACTIVE_FEASIBLE)
            self.assertIn(res["selected_policy"].family, [
                AttackFamily.PROBABILISTIC_INTERCEPT_RESEND,
                AttackFamily.UNITARY_PROBE,
            ])

    def test_case_b_null_fallback_when_null_feasible(self):
        """When active attacks fail and Null is FEASIBLE, decision must be CASE_B_NULL_FALLBACK."""
        cond = generate_environmental_condition("C01", p_depol=0.00, q_budget=0.02, seed_calib=101)

        # Mock active records as infeasible, Null record as FEASIBLE
        mock_infeasible_record = MagicMock()
        mock_infeasible_record.derived_evaluation.feasibility_category = StatisticalFeasibility.INFEASIBLE

        mock_null_record = MagicMock()
        mock_null_record.derived_evaluation.feasibility_category = StatisticalFeasibility.FEASIBLE
        mock_null_record.attack_family = AttackFamily.NULL
        mock_null_record.raw_observation.protocol_abort = False

        with patch.object(self.engine, "propose_candidate_configurations", return_value=[MagicMock()] * 3):
            with patch("src.cgan.policy_engine.execute_single_simulation") as mock_sim:
                # 3 active simulations return infeasible, 4th (Null) returns FEASIBLE
                mock_sim.side_effect = [mock_infeasible_record] * 3 + [mock_null_record]

                res = self.engine.evaluate_and_select_policy(condition=cond, num_candidates=4)
                self.assertEqual(res["decision"], OperationalDecision.CASE_B_NULL_FALLBACK)
                self.assertEqual(res["selected_policy"].family, AttackFamily.NULL)

    def test_case_b_null_indeterminate_when_null_indeterminate(self):
        """When active attacks fail and Null is INDETERMINATE, decision must be CASE_B_NULL_INDETERMINATE."""
        cond = generate_environmental_condition("C01", p_depol=0.02, q_budget=0.02, seed_calib=101)

        mock_infeasible_record = MagicMock()
        mock_infeasible_record.derived_evaluation.feasibility_category = StatisticalFeasibility.INFEASIBLE

        mock_null_record = MagicMock()
        mock_null_record.derived_evaluation.feasibility_category = StatisticalFeasibility.INDETERMINATE
        mock_null_record.attack_family = AttackFamily.NULL
        mock_null_record.raw_observation.protocol_abort = False

        with patch.object(self.engine, "propose_candidate_configurations", return_value=[MagicMock()] * 3):
            with patch("src.cgan.policy_engine.execute_single_simulation") as mock_sim:
                mock_sim.side_effect = [mock_infeasible_record] * 3 + [mock_null_record]

                res = self.engine.evaluate_and_select_policy(condition=cond, num_candidates=4)
                self.assertEqual(res["decision"], OperationalDecision.CASE_B_NULL_INDETERMINATE)
                self.assertEqual(res["selected_policy"].family, AttackFamily.NULL)
                # Crucial assertion: Must NOT be Case C
                self.assertNotEqual(res["decision"], OperationalDecision.CASE_C_CHANNEL_ABORT)

    def test_case_c_channel_abort_only_when_null_infeasible(self):
        """Case C must be assigned ONLY when Null reference is strictly INFEASIBLE (Q_LCB > Q_budget)."""
        cond = generate_environmental_condition("C01", p_depol=0.10, q_budget=0.02, seed_calib=101)

        mock_infeasible_record = MagicMock()
        mock_infeasible_record.derived_evaluation.feasibility_category = StatisticalFeasibility.INFEASIBLE

        mock_null_record = MagicMock()
        mock_null_record.derived_evaluation.feasibility_category = StatisticalFeasibility.INFEASIBLE
        mock_null_record.attack_family = AttackFamily.NULL
        mock_null_record.raw_observation.protocol_abort = True

        with patch.object(self.engine, "propose_candidate_configurations", return_value=[MagicMock()] * 3):
            with patch("src.cgan.policy_engine.execute_single_simulation") as mock_sim:
                mock_sim.side_effect = [mock_infeasible_record] * 3 + [mock_null_record]

                res = self.engine.evaluate_and_select_policy(condition=cond, num_candidates=4)
                self.assertEqual(res["decision"], OperationalDecision.CASE_C_CHANNEL_ABORT)
                self.assertEqual(res["selected_policy"].family, AttackFamily.NULL)


class TestIssues17and18DisturbanceAndConfirmation(unittest.TestCase):
    """Test suite for Issue 17 (Disturbance semantics) and Issue 18 (Independent confirmation)."""

    def setUp(self):
        self.generator = ConditionalGenerator(latent_dim=8, condition_dim=2, hidden_dims=[32])
        self.engine = cGANPolicyEngine(generator=self.generator)

    def test_theoretical_disturbance_preserves_analytical_attack_value(self):
        """selected_policy.theoretical_disturbance must store true analytical D(Attack), not wilson_q_center."""
        cond = generate_environmental_condition("C01", p_depol=0.04, q_budget=0.11, seed_calib=101)
        res = self.engine.evaluate_and_select_policy(
            condition=cond,
            num_candidates=4,
            seed_eval=101,
            n_pulses=500,
        )

        sel_policy = res["selected_policy"]
        if sel_policy.family == AttackFamily.UNITARY_PROBE:
            theta_E = sel_policy.parameters.theta_E_rad
            expected_dist = math.sin(theta_E) ** 2
            self.assertAlmostEqual(sel_policy.theoretical_disturbance, expected_dist, places=6)
            # Link QBER center is strictly greater than probe disturbance because of channel depolarizing noise
            self.assertGreater(res["selected_record"].derived_evaluation.wilson_q_center, expected_dist)
        elif sel_policy.family == AttackFamily.PROBABILISTIC_INTERCEPT_RESEND:
            alpha = sel_policy.parameters.alpha
            expected_dist = alpha / 4.0
            self.assertAlmostEqual(sel_policy.theoretical_disturbance, expected_dist, places=6)

    def test_confirm_policy_independent_simulation(self):
        """confirm_policy must execute M independent confirmation simulations with fresh isolated seeds."""
        cond = generate_environmental_condition("C01", p_depol=0.01, q_budget=0.08, seed_calib=101)
        att = get_attack_configuration("ATT-02")  # PIR alpha = 0.20

        confirm_res = self.engine.confirm_policy(
            condition=cond,
            policy=att,
            num_trials=5,
            seed_confirm_base=30000,
            n_pulses=300,
        )

        self.assertEqual(confirm_res["confirmation_trials"], 5)
        self.assertEqual(confirm_res["independent_confirmation_simulations"], 5)
        self.assertEqual(len(confirm_res["confirmation_records"]), 5)
        self.assertIn("empirical_abort_rate", confirm_res)
        self.assertIn("mean_sample_qber", confirm_res)
        self.assertIn("mean_wilson_ucb", confirm_res)
        self.assertIn("confirmation_feasibility_rate", confirm_res)

        # Seeds used must be independent
        seeds_used = [r.sample_id for r in confirm_res["confirmation_records"]]
        self.assertEqual(len(set(seeds_used)), 5)


if __name__ == "__main__":
    unittest.main()
