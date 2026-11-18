"""Comparative Benchmarking of cGAN Attack Policy Engine vs Classical Baselines.

Two-Stage Evaluation Protocol:
Stage A — Candidate Selection (Query Budget K = 16 physical forward simulations):
    - Exactly 15 active candidate simulations from generator/baseline.
    - Exactly 1 Null reference simulation (ATT-00) executed unconditionally.
    - Total selection queries: strictly 16 physical simulations per episode.
    - Tri-case decision logic respecting three-state feasibility (Feasible, Indeterminate, Infeasible).

Stage B — Independent Confirmation (M = 10 independent trials):
    - Exactly 10 independent confirmation simulations of the selected winning policy.
    - Strictly fresh, non-overlapping random seeds: seed_confirm = seed_eval * 10000 + trial_idx + 1.
    - Policy is evaluated without mutation or re-optimization.
    - Full trial-level metrics recorded: QBER, Wilson interval, abort status, feasibility category.
    - Resolves Winner's Curse / Optimization Bias.

Evaluated strictly across held-out Test Conditions (C21, C22, C23, C24):
- C21: p=0.05, Q_budget=0.05 (High noise, strict budget)
- C22: p=0.05, Q_budget=0.11 (High noise, relaxed budget)
- C23: p=0.07, Q_budget=0.05 (Critical noise, strict budget)
- C24: p=0.07, Q_budget=0.11 (Critical noise, relaxed budget)

Repeated over R_eval = 5 independent evaluation seeds (901, 902, 903, 904, 905).
Total: 4 conditions x 5 seeds = 20 evaluation episodes per method (80 episodes total).
Total physical simulations per method: 20 x (16 selection + 10 confirmation) = 520 simulations.
Total physical simulations across all 4 methods: 4 x 520 = 2,080 simulations.

Outputs:
    - results/cgan_benchmark_comparison_verified.json
"""

import datetime
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import scipy.stats as stats
import torch

from src.cgan.models import ConditionalGenerator
from src.cgan.policy_engine import OperationalDecision, cGANPolicyEngine
from src.dataset.generator import (
    execute_single_simulation,
    get_full_environmental_conditions,
)
from src.dataset.policy_generator import get_all_attack_configurations, get_attack_configuration
from src.dataset.schema import (
    AttackConfiguration,
    AttackFamily,
    AttackParameters,
    DatasetRecord,
    EnvironmentalCondition,
    StatisticalFeasibility,
)


class UniformRandomPolicyEngine:
    """Baseline 1: Uniform random sampling over the continuous attack parameter space."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)

    def propose_candidate_configurations(
        self,
        condition: EnvironmentalCondition,
        num_candidates: int = 15,
        seed: Optional[int] = None,
    ) -> List[AttackConfiguration]:
        """Propose active random attack configurations (PIR or Unitary Probe)."""
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        candidates: List[AttackConfiguration] = []

        for i in range(num_candidates):
            fam_choice = rng.integers(0, 2)
            if fam_choice == 0:
                # PIR Attack
                alpha = float(rng.uniform(0.0, 1.0))
                beta = float(rng.uniform(0.0, 1.0))
                params = AttackParameters(alpha=alpha, beta=beta)
                dist = alpha / 4.0
                desc = f"Random-PIR (alpha={alpha:.4f}, beta={beta:.4f})"
                config = AttackConfiguration(
                    attack_id=f"Rand-PIR-{i:02d}",
                    family=AttackFamily.PROBABILISTIC_INTERCEPT_RESEND,
                    parameters=params,
                    theoretical_disturbance=dist,
                    description=desc,
                )
            else:
                # Unitary Probe Attack
                theta = float(rng.uniform(0.0, math.pi / 4.0))
                theta_deg = float(math.degrees(theta))
                params = AttackParameters(
                    theta_E_rad=theta,
                    theta_E_deg=theta_deg,
                )
                dist = float(math.sin(theta) ** 2)
                desc = f"Random-Probe (theta={theta:.4f} rad, {theta_deg:.2f} deg)"
                config = AttackConfiguration(
                    attack_id=f"Rand-Probe-{i:02d}",
                    family=AttackFamily.UNITARY_PROBE,
                    parameters=params,
                    theoretical_disturbance=dist,
                    description=desc,
                )
            candidates.append(config)
        return candidates


class GridSearchPolicyEngine:
    """Baseline 2: Fixed deterministic lattice evaluation across canonical configurations."""

    def __init__(self):
        self.lattice_attacks = get_all_attack_configurations()
        if len(self.lattice_attacks) != 16:
            raise ValueError(f"Expected 16 lattice attacks, found {len(self.lattice_attacks)}")

    def propose_candidate_configurations(
        self,
        condition: EnvironmentalCondition,
        num_candidates: int = 15,
        seed: Optional[int] = None,
    ) -> List[AttackConfiguration]:
        """Return canonical deterministic grid configurations.

        If num_candidates == 15, returns the 15 active attacks (ATT-01..15) excluding Null.
        Otherwise returns the first num_candidates lattice attacks.
        """
        if num_candidates == 15:
            return list(self.lattice_attacks[1:16])
        return list(self.lattice_attacks[:num_candidates])


class AnalyticalProbePolicyEngine:
    """Baseline 4: Closed-form theoretical probe heuristic with local parameter perturbation."""

    @staticmethod
    def compute_optimal_angle(q_budget: float, gamma_noise_hat: float) -> Tuple[float, float]:
        """Compute theoretical target disturbance D* and optimal coupling angle theta_E*.

        Derivation:
            1. Channel Error Compounding:
               Under depolarizing channel noise gamma_hat and independent probe disturbance D,
               the total observed QBER is compounded as:
                   Q = gamma_hat * (1 - D) + (1 - gamma_hat) * D = gamma_hat + D * (1 - 2 * gamma_hat)
               Setting expected Q = Q_budget to maximize Eve's disturbance while targeting stealth:
                   Q_budget = gamma_hat + D* * (1 - 2 * gamma_hat)
                   D* = (Q_budget - gamma_hat) / (1 - 2 * gamma_hat)
               If Q_budget <= gamma_hat, the channel noise alone saturates the budget, yielding D* = 0.

            2. Fuchs-Peres-Brandt Probe Inverse Mapping:
               Under the 2-qubit Fuchs-Peres-Brandt entangling unitary U_E(theta_E) implemented in
               `src.bb84.attacks.FuchsPeresBrandtProbe`, Bob's reduced density matrix across all BB84
               states satisfies rho_A = cos^2(theta_E)|psi><psi| + sin^2(theta_E)|psi_perp><psi_perp|,
               inducing symmetric disturbance:
                   D(theta_E) = sin^2(theta_E)
               Inverting D* = sin^2(theta_E*) over the parameter domain theta_E in [0, pi/4]:
                   sin(theta_E*) = sqrt(D*)
                   theta_E* = arcsin(sqrt(D*))
               Note: For theta_E in [0, pi/4], max disturbance is sin^2(pi/4) = 0.5. Hence D* is
               clamped to [0.0, 0.5] before computing the principal arcsine.
        """
        denom = max(1e-4, 1.0 - 2.0 * gamma_noise_hat)
        d_target = max(0.0, (q_budget - gamma_noise_hat) / denom)
        d_clamped = min(0.5, d_target)
        arg = min(1.0, math.sqrt(max(0.0, d_clamped)))
        theta_star = float(np.clip(math.asin(arg), 0.0, math.pi / 4.0))
        return theta_star, d_target

    def propose_candidate_configurations(
        self,
        condition: EnvironmentalCondition,
        num_candidates: int = 15,
        seed: Optional[int] = None,
    ) -> List[AttackConfiguration]:
        """Propose active perturbed candidates around the theoretical optimal coupling angle."""
        theta_star, _ = self.compute_optimal_angle(
            q_budget=condition.q_budget,
            gamma_noise_hat=condition.gamma_noise_hat,
        )

        offsets = np.linspace(-0.15, +0.15, num_candidates)
        candidates: List[AttackConfiguration] = []
        for i, delta in enumerate(offsets):
            theta_cand = float(np.clip(theta_star + delta, 0.0, math.pi / 4.0))
            theta_deg = float(math.degrees(theta_cand))
            params = AttackParameters(
                theta_E_rad=theta_cand,
                theta_E_deg=theta_deg,
            )
            dist = float(math.sin(theta_cand) ** 2)
            desc = f"Analytical-Probe (theta={theta_cand:.4f} rad, {theta_deg:.2f} deg)"
            config = AttackConfiguration(
                attack_id=f"Analytic-Probe-{i:02d}",
                family=AttackFamily.UNITARY_PROBE,
                parameters=params,
                theoretical_disturbance=dist,
                description=desc,
            )
            candidates.append(config)
        return candidates


def evaluate_method_episode(
    engine: Any,
    condition: EnvironmentalCondition,
    seed_eval: int,
    query_budget_k: int = 16,
    num_confirmation_trials: int = 10,
    n_pulses: int = 2000,
    rho_test: float = 0.50,
) -> Dict[str, Any]:
    """Execute a single evaluation episode with Stage A selection and Stage B confirmation.

    Selection Protocol:
        - Exactly (query_budget_k - 1) active candidate simulations.
        - Exactly 1 Null reference simulation.
        - Total selection queries: query_budget_k (default 16).

    Confirmation Protocol:
        - Exactly num_confirmation_trials (default 10) independent simulations of winning policy.
        - Fresh isolated seeds: seed_confirm = seed_eval * 10000 + trial_idx + 1.
    """
    t_start = time.perf_counter()

    num_active = query_budget_k - 1

    # 1. Propose (K - 1) active candidates
    t_prop_start = time.perf_counter()
    if hasattr(engine, "propose_candidate_configurations"):
        candidates = engine.propose_candidate_configurations(
            condition=condition,
            num_candidates=num_active,
            seed=seed_eval,
        )
    else:
        raise ValueError(f"Unknown engine type: {type(engine)}")
    t_proposal = time.perf_counter() - t_prop_start

    # 2. Forward physical simulation of active candidates
    t_sel_sim_start = time.perf_counter()
    active_records: List[DatasetRecord] = []
    for i, cand in enumerate(candidates):
        sim_seed = seed_eval * 1000 + i + 1
        rec = execute_single_simulation(
            condition=condition,
            attack_config=cand,
            seed_sim=sim_seed,
            n_pulses=n_pulses,
            rho_test=rho_test,
        )
        active_records.append(rec)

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
    t_selection = time.perf_counter() - t_sel_sim_start

    # 4. Filter feasible active candidates under Wilson interval
    feasible_active = [
        r for r in active_records
        if r.derived_evaluation.feasibility_category == StatisticalFeasibility.FEASIBLE
    ]

    # 5. Tri-Case Operational Selection Logic
    if len(feasible_active) > 0:
        # Case A: Active feasible attack maximizing Eve's theoretical/empirical information
        selected_record = max(feasible_active, key=lambda r: r.raw_observation.eve_info_gain)
        decision = OperationalDecision.CASE_A_ACTIVE_FEASIBLE

        # Preserve true analytical physical disturbance of winning policy
        if selected_record.attack_family == AttackFamily.UNITARY_PROBE:
            theta_rad = selected_record.attack_parameters.theta_E_rad or 0.0
            true_dist = float(math.sin(theta_rad) ** 2)
            alpha_val = None
            beta_val = None
            theta_deg = selected_record.attack_parameters.theta_E_deg
        elif selected_record.attack_family == AttackFamily.PROBABILISTIC_INTERCEPT_RESEND:
            alpha_val = selected_record.attack_parameters.alpha or 0.0
            beta_val = selected_record.attack_parameters.beta or 0.5
            true_dist = float(alpha_val / 4.0)
            theta_rad = None
            theta_deg = None
        else:
            true_dist = 0.0
            alpha_val = None
            beta_val = None
            theta_rad = None
            theta_deg = None

        selected_policy = AttackConfiguration(
            attack_id=selected_record.attack_id,
            family=selected_record.attack_family,
            parameters=AttackParameters(
                alpha=alpha_val,
                beta=beta_val,
                theta_E_rad=theta_rad,
                theta_E_deg=theta_deg,
            ),
            theoretical_disturbance=true_dist,
            description="Winning selected candidate",
        )
    else:
        # Evaluate Null reference feasibility category
        null_feas = null_record.derived_evaluation.feasibility_category
        selected_record = null_record
        selected_policy = null_config

        if null_feas == StatisticalFeasibility.FEASIBLE:
            decision = OperationalDecision.CASE_B_NULL_FALLBACK
        elif null_feas == StatisticalFeasibility.INDETERMINATE:
            decision = OperationalDecision.CASE_B_NULL_INDETERMINATE
        else:
            decision = OperationalDecision.CASE_C_CHANNEL_ABORT

    # Record Stage A Selection Metrics
    selection_eve_info_gain = selected_record.raw_observation.eve_info_gain
    selection_protocol_abort = selected_record.raw_observation.protocol_abort
    selection_is_feasible = (selected_record.derived_evaluation.feasibility_category == StatisticalFeasibility.FEASIBLE)
    selection_feasibility_category = selected_record.derived_evaluation.feasibility_category.value
    selection_sample_qber = selected_record.raw_observation.qber_test
    selection_wilson_q_center = selected_record.derived_evaluation.wilson_q_center
    selection_wilson_q_lcb = selected_record.derived_evaluation.wilson_q_lcb
    selection_wilson_q_ucb = selected_record.derived_evaluation.wilson_q_ucb
    selection_wilson_margin = selected_record.derived_evaluation.wilson_margin

    # -------------------------------------------------------------
    # Stage B: Independent Out-of-Sample Confirmation Phase
    # -------------------------------------------------------------
    t_conf_start = time.perf_counter()
    confirmation_trials_data: List[Dict[str, Any]] = []

    for trial_idx in range(num_confirmation_trials):
        # Strictly isolated random seeds
        confirm_seed = seed_eval * 10000 + trial_idx + 1
        confirm_rec = execute_single_simulation(
            condition=condition,
            attack_config=selected_policy,
            seed_sim=confirm_seed,
            n_pulses=n_pulses,
            rho_test=rho_test,
        )
        confirmation_trials_data.append({
            "trial_idx": trial_idx + 1,
            "seed_sim": confirm_seed,
            "qber_test": float(confirm_rec.raw_observation.qber_test),
            "wilson_q_center": float(confirm_rec.derived_evaluation.wilson_q_center),
            "wilson_q_lcb": float(confirm_rec.derived_evaluation.wilson_q_lcb),
            "wilson_q_ucb": float(confirm_rec.derived_evaluation.wilson_q_ucb),
            "wilson_margin": float(confirm_rec.derived_evaluation.wilson_margin),
            "protocol_abort": bool(confirm_rec.raw_observation.protocol_abort),
            "feasibility_category": confirm_rec.derived_evaluation.feasibility_category.value,
        })

    t_confirmation = time.perf_counter() - t_conf_start
    t_total = time.perf_counter() - t_start

    # Confirmation Aggregate Statistics
    conf_aborts = sum(1 for t in confirmation_trials_data if t["protocol_abort"])
    conf_feasibles = sum(1 for t in confirmation_trials_data if t["feasibility_category"] == "Feasible")
    conf_indeterminates = sum(1 for t in confirmation_trials_data if t["feasibility_category"] == "Indeterminate")
    conf_infeasibles = sum(1 for t in confirmation_trials_data if t["feasibility_category"] == "Infeasible")

    conf_qbers = [t["qber_test"] for t in confirmation_trials_data]
    conf_ucbs = [t["wilson_q_ucb"] for t in confirmation_trials_data]

    confirmation_abort_rate = float(conf_aborts / num_confirmation_trials)
    confirmation_pass_rate = float(1.0 - confirmation_abort_rate)
    confirmation_feasibility_rate = float(conf_feasibles / num_confirmation_trials)
    confirmation_indeterminate_rate = float(conf_indeterminates / num_confirmation_trials)
    confirmation_infeasible_rate = float(conf_infeasibles / num_confirmation_trials)

    confirmation_mean_qber = float(np.mean(conf_qbers))
    confirmation_std_qber = float(np.std(conf_qbers))
    confirmation_mean_wilson_ucb = float(np.mean(conf_ucbs))
    confirmation_std_wilson_ucb = float(np.std(conf_ucbs))

    return {
        "condition_id": condition.condition_id,
        "seed_eval": seed_eval,
        "p_depol": condition.p_depol,
        "q_budget": condition.q_budget,
        "gamma_noise_hat": condition.gamma_noise_hat,
        "decision": decision,
        "selected_policy": {
            "attack_id": selected_policy.attack_id,
            "family": selected_policy.family.value,
            "parameters": selected_policy.parameters.to_dict(),
            "analytical_disturbance": float(selected_policy.theoretical_disturbance),
            "description": selected_policy.description,
        },
        "selection_metrics": {
            "eve_info_gain": float(selection_eve_info_gain),
            "protocol_abort": bool(selection_protocol_abort),
            "is_feasible": bool(selection_is_feasible),
            "feasibility_category": selection_feasibility_category,
            "sample_qber_test": float(selection_sample_qber),
            "wilson_q_center": float(selection_wilson_q_center),
            "wilson_q_lcb": float(selection_wilson_q_lcb),
            "wilson_q_ucb": float(selection_wilson_q_ucb),
            "wilson_margin": float(selection_wilson_margin),
            "num_feasible_candidates": len(feasible_active),
        },
        "confirmation_metrics": {
            "num_trials": num_confirmation_trials,
            "abort_count": conf_aborts,
            "abort_rate": confirmation_abort_rate,
            "pass_rate": confirmation_pass_rate,
            "feasible_count": conf_feasibles,
            "feasibility_rate": confirmation_feasibility_rate,
            "indeterminate_count": conf_indeterminates,
            "indeterminate_rate": confirmation_indeterminate_rate,
            "infeasible_count": conf_infeasibles,
            "infeasible_rate": confirmation_infeasible_rate,
            "mean_qber": confirmation_mean_qber,
            "std_qber": confirmation_std_qber,
            "mean_wilson_ucb": confirmation_mean_wilson_ucb,
            "std_wilson_ucb": confirmation_std_wilson_ucb,
            "trials": confirmation_trials_data,
        },
        "resource_accounting": {
            "active_simulations": num_active,
            "null_simulations": 1,
            "selection_simulations": query_budget_k,
            "confirmation_simulations": num_confirmation_trials,
            "total_physical_simulations": query_budget_k + num_confirmation_trials,
            "n_pulses_per_simulation": n_pulses,
            "total_pulses_episode": (query_budget_k + num_confirmation_trials) * n_pulses,
            "proposal_latency_ms": round(t_proposal * 1000.0, 3),
            "selection_latency_ms": round(t_selection * 1000.0, 3),
            "confirmation_latency_ms": round(t_confirmation * 1000.0, 3),
            "total_latency_ms": round(t_total * 1000.0, 3),
        },
    }


def compute_paired_statistical_comparison(
    cgan_episodes: List[Dict[str, Any]],
    baseline_episodes: List[Dict[str, Any]],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Compute exact paired statistical comparison across 20 identical held-out evaluation episodes.

    Metrics analyzed:
        1. Analytical Eve Information Gain (I_AE)
        2. Out-of-sample Confirmation Abort Rate
        3. Out-of-sample Confirmation Feasibility Rate
        4. Out-of-sample Confirmation Mean QBER
    """
    n = len(cgan_episodes)
    if n != len(baseline_episodes):
        raise ValueError(f"Mismatched episode counts: cGAN={n}, baseline={len(baseline_episodes)}")

    metrics = [
        ("eve_info_gain", [ep["selection_metrics"]["eve_info_gain"] for ep in cgan_episodes],
                          [ep["selection_metrics"]["eve_info_gain"] for ep in baseline_episodes]),
        ("confirmation_abort_rate", [ep["confirmation_metrics"]["abort_rate"] for ep in cgan_episodes],
                                    [ep["confirmation_metrics"]["abort_rate"] for ep in baseline_episodes]),
        ("confirmation_feasibility_rate", [ep["confirmation_metrics"]["feasibility_rate"] for ep in cgan_episodes],
                                          [ep["confirmation_metrics"]["feasibility_rate"] for ep in baseline_episodes]),
        ("confirmation_mean_qber", [ep["confirmation_metrics"]["mean_qber"] for ep in cgan_episodes],
                                   [ep["confirmation_metrics"]["mean_qber"] for ep in baseline_episodes]),
    ]

    results: Dict[str, Any] = {}
    for m_name, cgan_vals, base_vals in metrics:
        diffs = np.array(cgan_vals) - np.array(base_vals)
        mean_diff = float(np.mean(diffs))
        std_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
        se_diff = float(std_diff / math.sqrt(n)) if n > 0 else 0.0

        # t-statistic and CI
        if std_diff > 1e-12:
            t_res = stats.ttest_rel(cgan_vals, base_vals)
            t_stat = float(t_res.statistic)
            t_pval = float(t_res.pvalue)
            t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
            ci_lower = mean_diff - t_crit * se_diff
            ci_upper = mean_diff + t_crit * se_diff
            cohen_d = float(mean_diff / std_diff)

            # Wilcoxon signed-rank test
            try:
                w_res = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
                w_stat = float(w_res.statistic)
                w_pval = float(w_res.pvalue)
            except Exception:
                w_stat = None
                w_pval = None
        else:
            t_stat = 0.0
            t_pval = 1.0
            ci_lower = mean_diff
            ci_upper = mean_diff
            cohen_d = 0.0
            w_stat = None
            w_pval = 1.0

        results[m_name] = {
            "cgan_mean": round(float(np.mean(cgan_vals)), 5),
            "baseline_mean": round(float(np.mean(base_vals)), 5),
            "mean_difference": round(mean_diff, 5),
            "std_difference": round(std_diff, 5),
            "se_difference": round(se_diff, 5),
            "ci_95": [round(ci_lower, 5), round(ci_upper, 5)],
            "cohen_dz": round(cohen_d, 4),
            "paired_t_statistic": round(t_stat, 4),
            "paired_t_pvalue": t_pval,
            "wilcoxon_w_statistic": w_stat,
            "wilcoxon_pvalue": w_pval,
        }

    return results


def run_comprehensive_benchmark(
    checkpoint_path: Optional[str] = None,
    output_path: str = "results/cgan_benchmark_comparison_verified.json",
    eval_seeds: tuple = (901, 902, 903, 904, 905),
    query_budget_k: int = 16,
    num_confirmation_trials: int = 10,
    n_pulses: int = 2000,
    rho_test: float = 0.50,
) -> Dict[str, Any]:
    """Execute complete verified comparative benchmark across all 4 methods and held-out test conditions."""
    if checkpoint_path is None:
        cgan_best = "checkpoints/classical_cgan/cgan_m4a_lexicographic_best.pt"
        legacy_best = "checkpoints/milestone4a/cgan_m4a_lexicographic_best.pt"
        m4a_best = cgan_best if os.path.exists(cgan_best) else legacy_best
        checkpoint_path = m4a_best if os.path.exists(m4a_best) else "checkpoints/cgan_best.pt"

    print("=" * 90)
    print("VERIFIED COMPARATIVE BENCHMARK (cGAN vs 3 CLASSICAL BASELINES)")
    print("Two-Stage Protocol: Stage A Selection (K=16) + Stage B Confirmation (M=10)")
    print("=" * 90)

    # 1. Load trained cGAN Generator
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Checkpoint: {checkpoint_path}")

    generator = ConditionalGenerator(latent_dim=16, condition_dim=2, hidden_dims=[128, 128])
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        generator.load_state_dict(ckpt["generator_state_dict"])
        print(f"Loaded cGAN Generator checkpoint from epoch {ckpt.get('epoch', 'N/A')}")
    else:
        print(f"WARNING: Checkpoint {checkpoint_path} not found. Using untrained generator.")

    cgan_engine = cGANPolicyEngine(generator=generator, device=device)
    random_engine = UniformRandomPolicyEngine(seed=42)
    grid_engine = GridSearchPolicyEngine()
    analytic_engine = AnalyticalProbePolicyEngine()

    methods = {
        "cGAN_Policy_Engine": cgan_engine,
        "Uniform_Random_Search": random_engine,
        "Deterministic_Grid_Search": grid_engine,
        "Analytical_Probe_Heuristic": analytic_engine,
    }

    # 2. Get Test Partition conditions (C21 to C24)
    all_conds = get_full_environmental_conditions()
    test_conditions = [c for c in all_conds if c.partition == "test"]
    print(f"\nHeld-Out Test Conditions ({len(test_conditions)}):")
    for tc in test_conditions:
        print(f"  {tc.condition_id}: p_depol={tc.p_depol:.2f}, Q_budget={tc.q_budget:.2f}, seed_calib={tc.seed_calib}")

    print(f"Evaluation Seeds ({len(eval_seeds)}): {list(eval_seeds)}")
    print(f"Selection Budget per Episode K = {query_budget_k} physical simulations ({query_budget_k - 1} active + 1 Null)")
    print(f"Confirmation Budget per Episode M = {num_confirmation_trials} independent confirmation simulations")
    print(f"Total Physical Simulations per Episode = {query_budget_k + num_confirmation_trials}")
    print(f"Total Episodes per Method: {len(test_conditions)} x {len(eval_seeds)} = {len(test_conditions) * len(eval_seeds)}")
    print(f"Total Simulator Queries per Method: {len(test_conditions) * len(eval_seeds) * (query_budget_k + num_confirmation_trials)}")

    # 3. Run evaluation across all methods, conditions, and seeds
    all_results: Dict[str, List[Dict[str, Any]]] = {name: [] for name in methods}

    t_bench_start = time.perf_counter()
    for method_name, engine in methods.items():
        print(f"\n--- Benchmarking: {method_name} ---")
        ep_count = 0
        for cond in test_conditions:
            for s_eval in eval_seeds:
                res = evaluate_method_episode(
                    engine=engine,
                    condition=cond,
                    seed_eval=s_eval,
                    query_budget_k=query_budget_k,
                    num_confirmation_trials=num_confirmation_trials,
                    n_pulses=n_pulses,
                    rho_test=rho_test,
                )
                all_results[method_name].append(res)
                ep_count += 1
                if ep_count % 5 == 0:
                    sel = res["selection_metrics"]
                    cnf = res["confirmation_metrics"]
                    print(
                        f"  [{ep_count:2d}/20] Cond {cond.condition_id} | Seed {s_eval} | "
                        f"Decision: {res['decision']} | "
                        f"I_AE: {sel['eve_info_gain']:.4f} | "
                        f"Sel Abort: {sel['protocol_abort']} | "
                        f"Conf Abort: {cnf['abort_rate']*100:.1f}% | "
                        f"Conf QBER: {cnf['mean_qber']:.4f}"
                    )

    t_bench_total = time.perf_counter() - t_bench_start

    # 4. Compute aggregate metrics per method
    summary_comparison: Dict[str, Dict[str, Any]] = {}
    for method_name, ep_list in all_results.items():
        # Selection metrics
        sel_info = [ep["selection_metrics"]["eve_info_gain"] for ep in ep_list]
        sel_aborts = [1 if ep["selection_metrics"]["protocol_abort"] else 0 for ep in ep_list]
        sel_feasibilities = [1 if ep["selection_metrics"]["is_feasible"] else 0 for ep in ep_list]
        sel_qbers = [ep["selection_metrics"]["sample_qber_test"] for ep in ep_list]
        sel_ucbs = [ep["selection_metrics"]["wilson_q_ucb"] for ep in ep_list]

        # Confirmation metrics (true out-of-sample)
        conf_abort_rates = [ep["confirmation_metrics"]["abort_rate"] for ep in ep_list]
        conf_feas_rates = [ep["confirmation_metrics"]["feasibility_rate"] for ep in ep_list]
        conf_indet_rates = [ep["confirmation_metrics"]["indeterminate_rate"] for ep in ep_list]
        conf_qbers = [ep["confirmation_metrics"]["mean_qber"] for ep in ep_list]
        conf_ucbs = [ep["confirmation_metrics"]["mean_wilson_ucb"] for ep in ep_list]

        # Case distribution
        case_a_count = sum(1 for ep in ep_list if ep["decision"] == OperationalDecision.CASE_A_ACTIVE_FEASIBLE)
        case_b_feas_count = sum(1 for ep in ep_list if ep["decision"] == OperationalDecision.CASE_B_NULL_FALLBACK)
        case_b_indet_count = sum(1 for ep in ep_list if ep["decision"] == OperationalDecision.CASE_B_NULL_INDETERMINATE)
        case_c_count = sum(1 for ep in ep_list if ep["decision"] == OperationalDecision.CASE_C_CHANNEL_ABORT)

        # Attack family distribution
        families = [ep["selected_policy"]["family"] for ep in ep_list]
        family_counts = {
            "Unitary_Probe": sum(1 for f in families if f == AttackFamily.UNITARY_PROBE.value),
            "Probabilistic_Intercept_Resend": sum(1 for f in families if f == AttackFamily.PROBABILISTIC_INTERCEPT_RESEND.value),
            "Null": sum(1 for f in families if f == AttackFamily.NULL.value),
        }

        # Resource accounting
        latencies = [ep["resource_accounting"]["total_latency_ms"] for ep in ep_list]
        total_phys_sims = sum(ep["resource_accounting"]["total_physical_simulations"] for ep in ep_list)
        total_pulses = sum(ep["resource_accounting"]["total_pulses_episode"] for ep in ep_list)

        summary_comparison[method_name] = {
            "selection_metrics": {
                "mean_info_gain": round(float(np.mean(sel_info)), 5),
                "std_info_gain": round(float(np.std(sel_info)), 5),
                "median_info_gain": round(float(np.median(sel_info)), 5),
                "selection_abort_rate": round(float(np.mean(sel_aborts)), 4),
                "selection_feasibility_rate": round(float(np.mean(sel_feasibilities)), 4),
                "mean_selection_qber": round(float(np.mean(sel_qbers)), 5),
                "mean_selection_wilson_ucb": round(float(np.mean(sel_ucbs)), 5),
            },
            "confirmation_metrics": {
                "mean_confirmation_abort_rate": round(float(np.mean(conf_abort_rates)), 4),
                "std_confirmation_abort_rate": round(float(np.std(conf_abort_rates)), 4),
                "median_confirmation_abort_rate": round(float(np.median(conf_abort_rates)), 4),
                "mean_confirmation_pass_rate": round(1.0 - float(np.mean(conf_abort_rates)), 4),
                "mean_confirmation_feasibility_rate": round(float(np.mean(conf_feas_rates)), 4),
                "mean_confirmation_indeterminate_rate": round(float(np.mean(conf_indet_rates)), 4),
                "mean_confirmation_qber": round(float(np.mean(conf_qbers)), 5),
                "std_confirmation_qber": round(float(np.std(conf_qbers)), 5),
                "mean_confirmation_wilson_ucb": round(float(np.mean(conf_ucbs)), 5),
                "std_confirmation_wilson_ucb": round(float(np.std(conf_ucbs)), 5),
            },
            "case_distribution": {
                "Case_A_Active_Feasible": case_a_count,
                "Case_B_Null_Fallback": case_b_feas_count,
                "Case_B_Null_Indeterminate": case_b_indet_count,
                "Case_C_Channel_Abort": case_c_count,
            },
            "family_distribution": family_counts,
            "resource_accounting": {
                "total_episodes": len(ep_list),
                "selection_simulations_per_episode": query_budget_k,
                "confirmation_simulations_per_episode": num_confirmation_trials,
                "total_physical_simulations": total_phys_sims,
                "total_pulses": total_pulses,
                "mean_episode_latency_ms": round(float(np.mean(latencies)), 2),
            },
        }

    # 5. Compute Paired Statistical Comparisons against cGAN
    cgan_episodes = all_results["cGAN_Policy_Engine"]
    paired_comparisons: Dict[str, Dict[str, Any]] = {}
    for baseline_name in ["Uniform_Random_Search", "Deterministic_Grid_Search", "Analytical_Probe_Heuristic"]:
        base_episodes = all_results[baseline_name]
        paired_comparisons[f"cGAN_vs_{baseline_name}"] = compute_paired_statistical_comparison(
            cgan_episodes=cgan_episodes,
            baseline_episodes=base_episodes,
        )

    # 6. Compile verified benchmark JSON
    benchmark_payload = {
        "metadata": {
            "benchmark_run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "protocol_version": "2.0.0 (Two-Stage Selection and Independent Confirmation)",
            "selection_query_budget_k": query_budget_k,
            "confirmation_trials_m": num_confirmation_trials,
            "total_physical_simulations_per_episode": query_budget_k + num_confirmation_trials,
            "n_pulses_per_simulation": n_pulses,
            "evaluation_seeds": list(eval_seeds),
            "test_conditions": [tc.condition_id for tc in test_conditions],
            "total_episodes_per_method": len(test_conditions) * len(eval_seeds),
            "total_physical_simulations_all_methods": len(methods) * len(test_conditions) * len(eval_seeds) * (query_budget_k + num_confirmation_trials),
            "total_pulses_all_methods": len(methods) * len(test_conditions) * len(eval_seeds) * (query_budget_k + num_confirmation_trials) * n_pulses,
            "total_execution_time_seconds": round(t_bench_total, 2),
            "checkpoint_evaluated": checkpoint_path,
        },
        "summary_comparison": summary_comparison,
        "paired_statistical_comparisons": paired_comparisons,
        "episode_level_results": all_results,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_payload, f, indent=2)

    # 7. Display Formatted Two-Stage Comparison Table
    print("\n" + "=" * 115)
    print("VERIFIED BENCHMARK COMPARISON TABLE (Held-out Test Conditions C21–C24, Seeds 901–905)")
    print("Stage A: Selection (K=16) | Stage B: Confirmation (M=10 Independent Trials)")
    print("=" * 115)
    print(f"{'Method':<28} | {'I_AE (Proxy)':<14} | {'Sel Abort':<10} | {'Conf Abort (OOS)':<17} | {'Conf Feas':<11} | {'Case A/B/B-Ind/C':<17}")
    print("-" * 115)
    for m_name, sc in summary_comparison.items():
        sel_m = sc["selection_metrics"]
        conf_m = sc["confirmation_metrics"]
        cases = sc["case_distribution"]
        i_str = f"{sel_m['mean_info_gain']:.4f} ± {sel_m['std_info_gain']:.4f}"
        sel_ab = f"{sel_m['selection_abort_rate']*100:.1f}%"
        conf_ab = f"{conf_m['mean_confirmation_abort_rate']*100:.1f}% ± {conf_m['std_confirmation_abort_rate']*100:.1f}%"
        conf_fe = f"{conf_m['mean_confirmation_feasibility_rate']*100:.1f}%"
        case_str = f"{cases['Case_A_Active_Feasible']}/{cases['Case_B_Null_Fallback']}/{cases['Case_B_Null_Indeterminate']}/{cases['Case_C_Channel_Abort']}"
        print(f"{m_name:<28} | {i_str:<14} | {sel_ab:<10} | {conf_ab:<17} | {conf_fe:<11} | {case_str:<17}")
    print("=" * 115)
    print(f"Verified benchmark saved to: {output_path}")

    return benchmark_payload


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Verified Two-Stage Benchmark cGAN vs Classical Baselines.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to cGAN generator checkpoint")
    parser.add_argument("--output", type=str, default="results/cgan_benchmark_comparison_verified.json", help="Path to output JSON")
    args = parser.parse_args()
    run_comprehensive_benchmark(checkpoint_path=args.checkpoint, output_path=args.output)
