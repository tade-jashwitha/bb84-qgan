"""Runtime candidate policy generator and Tri-Case operational fallback engine.

Implements:
1. `cGANPolicyEngine`: Proposes K=16 candidate attack policies from G_phi for condition c = (Q_budget, gamma_hat).
2. Differentiable to physical parameter mapping (alpha, beta, theta_E).
3. Physical BB84 forward simulation of proposed candidates under the noisy channel.
4. Statistically exact Wilson score feasibility filtering: F(c) = { a_k | Q_UCB_k <= Q_budget }.
5. Tri-Case operational fallback decision logic:
   - Case A: Active feasible attack maximizing I_AE.
   - Case B: Null attack fallback when active attacks are infeasible but link noise is tolerable.
   - Case C: Null attack fallback when link noise itself exceeds budget.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch

from src.bb84.bb84_engine import BB84Engine
from src.cgan.models import ConditionalGenerator
from src.dataset.generator import execute_single_simulation
from src.dataset.policy_generator import get_attack_configuration
from src.dataset.schema import (
    AttackConfiguration,
    AttackFamily,
    AttackParameters,
    DatasetRecord,
    EnvironmentalCondition,
    StatisticalFeasibility,
)


class OperationalDecision(str):
    """Tri-case operational selection outcome incorporating three-state statistical feasibility."""

    CASE_A_ACTIVE_FEASIBLE = "Case A: Active Attack Feasible"
    CASE_B_NULL_FALLBACK = "Case B: Null Attack Fallback"
    CASE_B_NULL_INDETERMINATE = "Case B: Null Attack Indeterminate"
    CASE_C_CHANNEL_ABORT = "Case C: Channel Noise Abort"


class cGANPolicyEngine:
    """Policy engine coordinating candidate generation, forward evaluation, and Tri-Case selection."""

    def __init__(
        self,
        generator: ConditionalGenerator,
        device: Optional[torch.device] = None,
        normalizer: Optional[Any] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.generator = generator.to(self.device)
        self.generator.eval()
        self.normalizer = normalizer

    def propose_candidate_configurations(
        self,
        condition: EnvironmentalCondition,
        num_candidates: int = 16,
        seed: Optional[int] = None,
    ) -> List[AttackConfiguration]:
        """Propose K candidate physical attack configurations from the generator.

        Args:
            condition: EnvironmentalCondition specification.
            num_candidates: Number of candidates K (default 16).
            seed: Optional RNG seed for reproducibility.

        Returns:
            List of K AttackConfiguration instances with validated parameters.
        """
        if seed is not None:
            torch.manual_seed(seed)

        c_tuple = condition.get_observable_condition()
        c_raw = torch.tensor(
            [[c_tuple[0], c_tuple[1]]],
            dtype=torch.float32,
            device=self.device,
        )
        if self.normalizer is not None:
            c_tensor = self.normalizer.transform(c_raw).to(self.device)
        else:
            c_tensor = c_raw

        with torch.no_grad():
            gen_out = self.generator.sample_policy(c_tensor, num_samples=num_candidates)

        fam_weights = gen_out["family_weights"].cpu().numpy()
        alphas = gen_out["alpha"].squeeze(-1).cpu().numpy()
        betas = gen_out["beta"].squeeze(-1).cpu().numpy()
        theta_rads = gen_out["theta_E_rad"].squeeze(-1).cpu().numpy()

        candidates: List[AttackConfiguration] = []
        for i in range(num_candidates):
            w_pir = float(fam_weights[i, 0])
            w_probe = float(fam_weights[i, 1])

            # Select family based on argmax probability
            if w_pir >= w_probe:
                # PIR Attack
                alpha_val = float(np.clip(alphas[i], 0.0, 1.0))
                beta_val = float(np.clip(betas[i], 0.0, 1.0))
                params = AttackParameters(
                    alpha=alpha_val,
                    beta=beta_val,
                    theta_E_rad=None,
                    theta_E_deg=None,
                )
                dist = alpha_val / 4.0
                desc = f"cGAN-generated PIR (alpha={alpha_val:.4f}, beta={beta_val:.4f})"
                config = AttackConfiguration(
                    attack_id=f"cGAN-PIR-{i:02d}",
                    family=AttackFamily.PROBABILISTIC_INTERCEPT_RESEND,
                    parameters=params,
                    theoretical_disturbance=dist,
                    description=desc,
                )
            else:
                # Unitary Probe Attack
                theta_val = float(np.clip(theta_rads[i], 0.0, math.pi / 4.0))
                theta_deg = float(math.degrees(theta_val))
                params = AttackParameters(
                    alpha=None,
                    beta=None,
                    theta_E_rad=theta_val,
                    theta_E_deg=theta_deg,
                )
                dist = float(math.sin(theta_val) ** 2)
                desc = f"cGAN-generated Probe (theta_E={theta_val:.4f} rad, {theta_deg:.2f} deg)"
                config = AttackConfiguration(
                    attack_id=f"cGAN-Probe-{i:02d}",
                    family=AttackFamily.UNITARY_PROBE,
                    parameters=params,
                    theoretical_disturbance=dist,
                    description=desc,
                )

            candidates.append(config)

        return candidates

    def evaluate_and_select_policy(
        self,
        condition: EnvironmentalCondition,
        num_candidates: int = 16,
        seed_eval: int = 42,
        n_pulses: int = 2000,
        rho_test: float = 0.50,
    ) -> Dict[str, Any]:
        """Execute candidate proposal, forward evaluation, and Tri-Case selection.

        Selection Protocol:
            - Exactly (num_candidates - 1) active attack candidate simulations.
            - Exactly 1 Null/channel-reference simulation.
            - Total selection budget: exactly num_candidates physical simulations.
            The Null reference is counted and simulated unconditionally.

        Args:
            condition: EnvironmentalCondition specification.
            num_candidates: Total selection simulation budget K (default 16).
            seed_eval: Base seed for simulation executions.
            n_pulses: Carrier pulses per simulation.
            rho_test: Test bit fraction.

        Returns:
            Dictionary containing:
                - 'decision': OperationalDecision (Case A, B, B-Indeterminate, or C)
                - 'selected_policy': Winning AttackConfiguration
                - 'selected_record': DatasetRecord of winning policy
                - 'candidate_records': All evaluated active DatasetRecords
                - 'null_record': DatasetRecord of Null reference simulation
                - 'all_selection_records': All evaluated DatasetRecords (active + null)
                - 'num_feasible': Count of statistically feasible active candidates
                - 'active_candidate_simulations': Count of active candidate simulations (K - 1)
                - 'null_reference_simulations': 1
                - 'total_selection_simulations': Total simulations executed (K)
                - 'independent_confirmation_simulations': 0 (tracked separately)
                - 'query_budget_consumed': Total forward physical simulations executed (K)
        """
        if num_candidates < 2:
            raise ValueError(f"Total selection budget num_candidates must be >= 2, got {num_candidates}")

        num_active = num_candidates - 1

        # 1. Propose (K - 1) active candidates
        candidates = self.propose_candidate_configurations(
            condition=condition,
            num_candidates=num_active,
            seed=seed_eval,
        )

        # 2. Forward physical simulations for active candidates
        active_records: List[DatasetRecord] = []
        for i, cand in enumerate(candidates):
            sim_seed = seed_eval * 1000 + i + 1
            record = execute_single_simulation(
                condition=condition,
                attack_config=cand,
                seed_sim=sim_seed,
                n_pulses=n_pulses,
                rho_test=rho_test,
            )
            active_records.append(record)

        # 3. Simulate Null reference unconditionally (exactly 1 simulation)
        null_config = get_attack_configuration("ATT-00")
        null_seed = seed_eval * 1000 + num_active + 1
        null_record = execute_single_simulation(
            condition=condition,
            attack_config=null_config,
            seed_sim=null_seed,
            n_pulses=n_pulses,
            rho_test=rho_test,
        )

        eval_records = active_records + [null_record]

        # 4. Filter feasible active candidates under Wilson interval
        feasible_active = [
            r for r in active_records
            if r.derived_evaluation.feasibility_category == StatisticalFeasibility.FEASIBLE
        ]

        # 5. Tri-Case Operational Decision Logic
        if len(feasible_active) > 0:
            # Case A: Select feasible active attack maximizing empirical mutual information
            best_record = max(feasible_active, key=lambda r: r.raw_observation.eve_info_gain)

            # Preserve true analytical physical disturbance of the winning candidate
            if best_record.attack_family == AttackFamily.UNITARY_PROBE:
                theta_rad = best_record.attack_parameters.theta_E_rad or 0.0
                true_dist = float(math.sin(theta_rad) ** 2)
            elif best_record.attack_family == AttackFamily.PROBABILISTIC_INTERCEPT_RESEND:
                alpha_val = best_record.attack_parameters.alpha or 0.0
                true_dist = float(alpha_val / 4.0)
            else:
                true_dist = 0.0

            best_config = AttackConfiguration(
                attack_id=best_record.attack_id,
                family=best_record.attack_family,
                parameters=best_record.attack_parameters,
                theoretical_disturbance=true_dist,
                description="Winning cGAN candidate",
            )
            decision = OperationalDecision.CASE_A_ACTIVE_FEASIBLE
        else:
            # Active attacks are infeasible. Evaluate Null reference feasibility category.
            null_feas = null_record.derived_evaluation.feasibility_category
            best_config = null_config
            best_record = null_record

            if null_feas == StatisticalFeasibility.FEASIBLE:
                # Case B (Feasible): Ambient channel noise alone is statistically stealthy (Q_UCB <= Q_budget)
                decision = OperationalDecision.CASE_B_NULL_FALLBACK
            elif null_feas == StatisticalFeasibility.INDETERMINATE:
                # Case B (Indeterminate): Ambient channel noise confidence interval spans budget (Q_LCB <= Q_budget < Q_UCB)
                decision = OperationalDecision.CASE_B_NULL_INDETERMINATE
            else:
                # Case C: Ambient channel noise alone statistically breaches budget (Q_LCB > Q_budget)
                decision = OperationalDecision.CASE_C_CHANNEL_ABORT

        return {
            "decision": decision,
            "selected_policy": best_config,
            "selected_record": best_record,
            "candidate_records": active_records,
            "null_record": null_record,
            "all_selection_records": eval_records,
            "num_feasible": len(feasible_active),
            "active_candidate_simulations": len(active_records),
            "null_reference_simulations": 1,
            "total_selection_simulations": len(eval_records),
            "independent_confirmation_simulations": 0,
            "query_budget_consumed": len(eval_records),
        }

    # Alias for API consistency
    select_optimal_policy = evaluate_and_select_policy

    def confirm_policy(
        self,
        condition: EnvironmentalCondition,
        policy: AttackConfiguration,
        num_trials: int = 10,
        seed_confirm_base: int = 20000,
        n_pulses: int = 2000,
        rho_test: float = 0.50,
    ) -> Dict[str, Any]:
        """Perform independent out-of-sample confirmation simulations with fresh random seeds.

        Args:
            condition: EnvironmentalCondition specification.
            policy: Selected winning AttackConfiguration to independently confirm.
            num_trials: Number of independent confirmation trials M (default 10).
            seed_confirm_base: Base seed for confirmation runs (isolated from selection seeds).
            n_pulses: Carrier pulses per simulation.
            rho_test: Test bit fraction.

        Returns:
            Dictionary containing:
                - 'confirmation_trials': Number of trials M
                - 'abort_count': Number of trials where Q_sample > Q_budget
                - 'empirical_abort_rate': Fraction of trials that aborted
                - 'mean_sample_qber': Mean sample QBER across confirmation trials
                - 'mean_wilson_ucb': Mean Wilson UCB across confirmation trials
                - 'confirmation_feasibility_rate': Fraction of trials where Q_UCB <= Q_budget
                - 'confirmation_records': List of all M DatasetRecords
                - 'independent_confirmation_simulations': M
        """
        if num_trials < 1:
            raise ValueError(f"Confirmation trials num_trials must be >= 1, got {num_trials}")

        confirm_records: List[DatasetRecord] = []
        for trial_idx in range(num_trials):
            trial_seed = seed_confirm_base + trial_idx
            rec = execute_single_simulation(
                condition=condition,
                attack_config=policy,
                seed_sim=trial_seed,
                n_pulses=n_pulses,
                rho_test=rho_test,
            )
            confirm_records.append(rec)

        aborts = sum(1 for r in confirm_records if r.raw_observation.protocol_abort)
        feasibles = sum(
            1 for r in confirm_records
            if r.derived_evaluation.feasibility_category == StatisticalFeasibility.FEASIBLE
        )
        sample_qbers = [r.raw_observation.qber_test for r in confirm_records]
        wilson_ucbs = [r.derived_evaluation.wilson_q_ucb for r in confirm_records]

        return {
            "confirmation_trials": num_trials,
            "abort_count": aborts,
            "empirical_abort_rate": float(aborts / num_trials),
            "mean_sample_qber": float(np.mean(sample_qbers)),
            "mean_wilson_ucb": float(np.mean(wilson_ucbs)),
            "confirmation_feasibility_rate": float(feasibles / num_trials),
            "confirmation_records": confirm_records,
            "independent_confirmation_simulations": num_trials,
        }
