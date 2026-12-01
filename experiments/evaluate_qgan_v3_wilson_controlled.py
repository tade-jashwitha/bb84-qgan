
"""
Wilson-Aware QGAN V3 Validation Experiment

Compares:
1. Original QGAN V3
2. Fixed-margin Constrained QGAN V3
3. Wilson-aware Constrained QGAN V3

Run:
python -m experiments.evaluate_qgan_v3_wilson --trials 3
"""

import argparse
import csv
import json
import math
import random

from pathlib import Path
from statistics import NormalDist

import numpy as np
import torch
from torch import nn

from src.qgan.quantum_generator import ConditionalQuantumGenerator
from experiments.evaluate_heldout_comparison import evaluate_once


# 95% two-sided Wilson confidence interval
Z_95 = NormalDist().inv_cdf(0.975)


# -------------------------------------------------
# 1. Wilson upper confidence bound
# -------------------------------------------------

def wilson_upper(errors, n):

    if n <= 0:
        raise ValueError("n must be positive")

    p = errors / n
    z2 = Z_95 ** 2

    denominator = 1 + z2 / n

    numerator = (
        p
        + z2 / (2 * n)
        + Z_95 * math.sqrt(
            p * (1 - p) / n
            + z2 / (4 * n ** 2)
        )
    )

    return numerator / denominator


# -------------------------------------------------
# 2. Maximum statistically accepted errors
# -------------------------------------------------

def max_feasible_errors(budget, n):

    accepted = [
        k
        for k in range(n + 1)
        if wilson_upper(k, n) <= budget
    ]

    return max(accepted, default=-1)


# -------------------------------------------------
# 3. Binomial cumulative probability
# -------------------------------------------------

def binomial_cdf(k, n, p):

    if k < 0:
        return 0.0

    if k >= n or p <= 0:
        return 1.0

    if p >= 1:
        return 0.0

    term = (1.0 - p) ** n
    total = term

    ratio = p / (1.0 - p)

    for x in range(1, k + 1):

        term *= ((n - x + 1) / x) * ratio
        total += term

    return min(1.0, max(0.0, total))


# -------------------------------------------------
# 4. Wilson-aware target expected QBER
# -------------------------------------------------

def wilson_aware_target(
    budget,
    n,
    pass_probability=0.90
):

    max_errors = max_feasible_errors(budget, n)

    if max_errors < 0:
        return max_errors, 0.0

    low = 0.0
    high = min(0.5, budget)

    for _ in range(50):

        middle = (low + high) / 2

        probability = binomial_cdf(
            max_errors,
            n,
            middle
        )

        if probability >= pass_probability:
            low = middle
        else:
            high = middle

    return max_errors, low


# -------------------------------------------------
# 5. Constraint-aware decoder
# -------------------------------------------------

class BudgetDecoder(nn.Module):

    def __init__(
        self,
        generator,
        mode,
        margin=0.015,
        n_design=475,
        pass_probability=0.90,
        noise_pad=0.0
    ):

        super().__init__()

        if mode not in ("fixed", "wilson"):
            raise ValueError("Invalid decoder mode")

        self.generator = generator

        self.latent_dim = generator.latent_dim

        self.mode = mode
        self.margin = margin
        self.n_design = n_design

        self.pass_probability = pass_probability
        self.noise_pad = noise_pad

        self.target_cache = {}

    def get_target(self, budget):

        if self.mode == "fixed":

            return max(
                0.0,
                budget - self.margin
            )

        key = round(budget, 5)

        if key not in self.target_cache:

            _, target = wilson_aware_target(
                key,
                self.n_design,
                self.pass_probability
            )

            self.target_cache[key] = target

        return self.target_cache[key]

    def forward(self, z, conditions):

        raw = self.generator(z, conditions)

        if conditions.ndim != 2 or conditions.shape[1] < 2:
            raise ValueError(
                "Conditions must have shape (batch, >=2)"
            )

        # Observable conditions:
        # column 0: QBER budget
        # column 1: estimated channel noise

        targets = [
            self.get_target(float(budget))
            for budget in conditions[:, 0].detach().cpu()
        ]

        target = torch.tensor(
            targets,
            dtype=conditions.dtype,
            device=conditions.device
        ).reshape(-1, 1)

        gamma = (
            conditions[:, 1:2] + self.noise_pad
        ).clamp(0.0, 0.499)

        # QBER approximation:
        # Q = gamma + D - 2*gamma*D

        disturbance_limit = (
            (target - gamma)
            / (1 - 2 * gamma)
        ).clamp(0.0, 0.5)

        # Intercept-resend:
        # D = alpha / 4

        alpha_max = (
            4 * disturbance_limit
        ).clamp(0.0, 1.0)

        # Unitary probe:
        # D = (1 - cos(theta)) / 4 for controlled rotation

        theta_max = torch.acos(
            (1.0 - 4.0 * disturbance_limit).clamp(0.0, 1.0)
        )

        def column(value):
            return value.reshape(-1, 1)

        family_weights = raw["family_weights"]

        alpha = torch.minimum(
            column(raw["alpha"]),
            alpha_max
        )

        beta = column(raw["beta"])

        old_theta = column(raw["theta_E_rad"])

        new_theta = torch.minimum(
            old_theta,
            theta_max
        )

        old_theta_norm = column(
            raw["theta_norm"]
        )

        # Preserve the model's theta normalization

        new_theta_norm = torch.where(
            old_theta > 1e-9,
            old_theta_norm
            * new_theta
            / old_theta.clamp_min(1e-9),
            torch.zeros_like(old_theta_norm)
        ).clamp(0.0, 1.0)

        # Canonical masked attack policy:
        # [w_PIR, w_Probe, w_PIR*alpha,
        #  w_PIR*beta, w_Probe*theta_norm]

        masked_policy = torch.cat(
            [
                family_weights[:, 0:1],
                family_weights[:, 1:2],
                family_weights[:, 0:1] * alpha,
                family_weights[:, 0:1] * beta,
                family_weights[:, 1:2] * new_theta_norm
            ],
            dim=1
        )

        output = dict(raw)

        output.update(
            alpha=alpha,
            theta_E_rad=new_theta,
            theta_norm=new_theta_norm,
            masked_policy=masked_policy
        )

        return output


# -------------------------------------------------
# 6. Load trained QGAN V3
# -------------------------------------------------

def load_generator(checkpoint_path):

    generator = ConditionalQuantumGenerator(
        latent_dim=16,
        n_qubits=2,
        n_layers=2
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    expected = set(generator.state_dict())

    def find_candidates(node, depth=0):

        if depth > 4:
            return

        if isinstance(node, nn.Module):
            yield node.state_dict()

        if isinstance(node, dict):

            if set(node).intersection(expected):
                yield node

            for child in node.values():

                if isinstance(child, (dict, nn.Module)):
                    yield from find_candidates(
                        child,
                        depth + 1
                    )

    for candidate in find_candidates(checkpoint):

        try:

            generator.load_state_dict(
                candidate,
                strict=True
            )

            generator.eval()

            return generator

        except RuntimeError:
            continue

    raise RuntimeError(
        "Unable to load generator from checkpoint. "
        "Please check the checkpoint structure."
    )


# -------------------------------------------------
# 7. Load validation conditions
# -------------------------------------------------

def load_validation_conditions(dataset_path):

    with open(
        dataset_path,
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    conditions = {}

    for record in data["records"]:

        environment = record["condition"]

        if environment.get("partition") == "val":

            condition_id = environment["condition_id"]

            conditions[condition_id] = environment

    if not conditions:
        raise RuntimeError(
            "No validation conditions found"
        )

    return sorted(conditions.items())


# -------------------------------------------------
# 8. JSON serialization helper
# -------------------------------------------------

def json_converter(value):

    if isinstance(value, (np.integer, np.floating)):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Unsupported type: {type(value).__name__}"
    )


# -------------------------------------------------
# 9. Average metric helper
# -------------------------------------------------

def mean_metric(rows, possible_keys):

    for key in possible_keys:

        values = [
            float(row[key])
            for row in rows
            if key in row and row[key] is not None
        ]

        if len(values) == len(rows):
            return sum(values) / len(values)

    return None


# -------------------------------------------------
# 10. Main experiment
# -------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials",
        type=int,
        default=3
    )

    parser.add_argument(
        "--signals",
        type=int,
        default=2000
    )

    parser.add_argument(
        "--n-design",
        type=int,
        default=475
    )

    parser.add_argument(
        "--pass-probability",
        type=float,
        default=0.90
    )

    parser.add_argument(
        "--noise-pad",
        type=float,
        default=0.0
    )

    parser.add_argument(
        "--fixed-margin",
        type=float,
        default=0.015
    )

    args = parser.parse_args()

    if args.trials < 1:
        parser.error("--trials must be positive")

    if args.signals < 1:
        parser.error("--signals must be positive")

    if args.n_design < 1:
        parser.error("--n-design must be positive")

    if not (0 < args.pass_probability < 1):
        parser.error(
            "--pass-probability must be between 0 and 1"
        )

    checkpoint_path = Path(
        "checkpoints/qgan_v3_10epochs/"
        "qgan_v3_epoch_010.pt"
    )

    dataset_path = Path(
        "results/full_training_dataset.json"
    )

    print("\n================================")
    print("QGAN V3 WILSON-AWARE EXPERIMENT")
    print("================================")

    generator = load_generator(
        checkpoint_path
    )

    conditions = load_validation_conditions(
        dataset_path
    )

    # Three evaluation models

    models = {

        "Original V3": generator,

        "Fixed-margin V3": BudgetDecoder(
            generator,
            mode="fixed",
            margin=args.fixed_margin
        ),

        "Wilson-aware V3": BudgetDecoder(
            generator,
            mode="wilson",
            n_design=args.n_design,
            pass_probability=args.pass_probability,
            noise_pad=args.noise_pad
        )
    }

    for model in models.values():
        model.eval()

    print("Checkpoint:", checkpoint_path)

    print(
        "Validation conditions:",
        ", ".join(
            condition_id
            for condition_id, _ in conditions
        )
    )

    print("Trials per condition:", args.trials)
    print("Signals per trial:", args.signals)
    print("Design test bits:", args.n_design)
    print("Target pass probability:", args.pass_probability)

    print("\nWILSON TARGET TABLE")

    budgets = sorted({
        round(float(env["q_budget"]), 5)
        for _, env in conditions
    })

    for budget in budgets:

        max_errors, target = wilson_aware_target(
            budget,
            args.n_design,
            args.pass_probability
        )

        print(
            f"Budget={budget:.0%} | "
            f"Max errors={max_errors}/{args.n_design} | "
            f"Target expected QBER={target:.2%}"
        )

    results = []

    # Run the physical BB84 simulator

    for condition_index, (
        condition_id,
        environment
    ) in enumerate(conditions):

        print("\n--------------------------------")
        print("Condition:", condition_id)

        print(
            "QBER budget:",
            f"{float(environment['q_budget']):.2%}"
        )

        for trial in range(1, args.trials + 1):

            for model_name, model in models.items():

                # Use a matching seed for model comparisons

                seed = (
                    43717
                    + condition_index * 1000
                    + trial
                )

                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)

                with torch.no_grad():

                    result = evaluate_once(
                        model_name,
                        model,
                        environment,
                        condition_index,
                        trial,
                        args.signals
                    )

                if not isinstance(result, dict):
                    raise TypeError(
                        "evaluate_once must return a dictionary"
                    )

                row = dict(result)

                row.update(
                    model=model_name,
                    condition_id=condition_id,
                    trial=trial
                )

                results.append(row)

                print(
                    f"Trial {trial} | {model_name} | "
                    f"QBER={float(row['test_qber']):.2%} | "
                    f"Wilson UCB={float(row['wilson_ucb']):.2%} | "
                    f"Feasible={row['statistically_feasible']} | "
                    f"Abort={row['protocol_abort']}"
                )

    # -------------------------------------------------
    # 11. Overall summary
    # -------------------------------------------------

    print("\n================================")
    print("OVERALL VALIDATION COMPARISON")
    print("================================")

    summary = {}

    for model_name in models:

        selected = [
            row
            for row in results
            if row["model"] == model_name
        ]

        total = len(selected)

        feasible = sum(
            str(row["statistically_feasible"]).lower()
            == "true"
            for row in selected
        )

        aborts = sum(
            str(row["protocol_abort"]).lower()
            == "true"
            for row in selected
        )

        mean_qber = mean_metric(
            selected,
            ["test_qber"]
        )

        mean_info = mean_metric(
            selected,
            [
                "eve_information_gain",
                "eve_info_gain",
                "eve_information_bits",
                "eve_info_bits",
                "eve_information",
                "information_gain",
                "eve_info"
            ]
        )

        feasibility_rate = feasible / total

        summary[model_name] = {
            "mean_test_qber": mean_qber,
            "statistical_feasibility": feasibility_rate,
            "feasible_trials": feasible,
            "total_trials": total,
            "protocol_aborts": aborts,
            "mean_eve_information": mean_info
        }

        print("\nModel:", model_name)

        print(
            f"Mean QBER: {mean_qber:.2%}"
        )

        print(
            f"Statistical feasibility: "
            f"{feasible}/{total} "
            f"({feasibility_rate:.2%})"
        )

        print(
            f"Protocol aborts: {aborts}/{total}"
        )

        if mean_info is not None:

            print(
                f"Eve information gain: "
                f"{mean_info:.5f} bits"
            )

        else:
            print(
                "Eve information gain: "
                "metric name not recognized"
            )

    # -------------------------------------------------
    # 12. Save results
    # -------------------------------------------------

    output_directory = Path("results")

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = (
        f"qgan_v3_wilson_validation_"
        f"{args.trials}trials_"
        f"{args.signals}signals_"
        f"n{args.n_design}_"
        f"p{round(args.pass_probability * 100)}"
    )

    csv_path = output_directory / (
        filename + ".csv"
    )

    json_path = output_directory / (
        filename + ".json"
    )

    # Do not overwrite previous research results

    if csv_path.exists() or json_path.exists():
        raise FileExistsError(
            "Output already exists. "
            "Move or rename the old results before rerunning."
        )

    columns = sorted({
        key
        for row in results
        for key in row
    })

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )

        writer.writeheader()
        writer.writerows(results)

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "configuration": vars(args),
                "checkpoint": str(checkpoint_path),
                "summary": summary,
                "results": results
            },
            file,
            indent=2,
            default=json_converter
        )

    print("\n================================")
    print("EXPERIMENT COMPLETED")
    print("================================")

    print("CSV saved:", csv_path)
    print("JSON saved:", json_path)

    print(
        "\nNote: These are validation results, "
        "not final independent test results."
    )


if __name__ == "__main__":
    main()
