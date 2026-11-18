
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from src.cgan.models import (
    ConditionalGenerator,
    decode_policy_tensor,
)
from src.qgan.quantum_generator import ConditionalQuantumGenerator

from src.bb84.bb84_engine import BB84Engine
from src.bb84.attacks import (
    InterceptResendAttack,
    FuchsPeresBrandtProbe,
)
from src.channel.noise_models import build_depolarizing_noise_model
from src.dataset.statistics import compute_wilson_score_interval


DATASET_PATH = "results/full_training_dataset.json"


def load_models():
    # Load Classical CGAN
    c_ckpt = torch.load(
        "checkpoints/classical_cgan/cgan_m4a_lexicographic_best.pt",
        map_location="cpu",
        weights_only=True,
    )

    classical = ConditionalGenerator(
        latent_dim=c_ckpt["config"]["latent_dim"],
        condition_dim=c_ckpt["config"]["condition_dim"],
    )
    classical.load_state_dict(c_ckpt["generator_state_dict"])
    classical.eval()

    # Load Quantum GAN
    q_ckpt = torch.load(
        "checkpoints/qgan_v2_research/qgan_v2_epoch_001.pt",
        map_location="cpu",
        weights_only=True,
    )

    quantum = ConditionalQuantumGenerator()
    quantum.load_state_dict(q_ckpt["generator_state_dict"])
    quantum.eval()

    print("Both trained models loaded successfully!")

    return {
        "Classical CGAN": classical,
        "Quantum GAN": quantum,
    }


def load_test_conditions():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    conditions = {}
    partitions = {
        "train": set(),
        "val": set(),
        "test": set(),
    }

    for record in dataset["records"]:
        condition = record["condition"]
        partition = condition.get("partition")
        condition_id = condition["condition_id"]

        if partition in partitions:
            partitions[partition].add(condition_id)

        if partition == "test":
            if condition_id in conditions:
                old = conditions[condition_id]
                for field in (
                    "p_depol",
                    "q_budget",
                    "gamma_noise_hat",
                ):
                    if old[field] != condition[field]:
                        raise ValueError(
                            f"Inconsistent {field} for {condition_id}"
                        )
            else:
                conditions[condition_id] = condition

    # Prevent training/test or validation/test overlap
    assert not (
        partitions["train"] & partitions["test"]
    ), "Training/test condition overlap detected!"

    assert not (
        partitions["val"] & partitions["test"]
    ), "Validation/test condition overlap detected!"

    if not conditions:
        raise ValueError("No held-out test conditions found.")

    print("Held-out test conditions:", sorted(conditions))

    return [
        conditions[key]
        for key in sorted(conditions)
    ]


def generate_attack(model_name, model, condition, seed):
    # Same latent random seed for each paired evaluation
    rng = torch.Generator().manual_seed(seed)

    z = torch.randn(
        1,
        model.latent_dim,
        generator=rng,
    )

    with torch.no_grad():
        if model_name == "Classical CGAN":
            output = model(
                z,
                condition,
                tau=0.2,
                hard=False,
                use_gumbel=False,
            )
        else:
            output = model(z, condition)

    family, params, _ = decode_policy_tensor(
        output["masked_policy"][0]
    )

    if family == "Probabilistic Intercept-Resend":
        attack = InterceptResendAttack(
            alpha=params["alpha"],
            beta=params["beta"],
            seed=seed,
        )
    elif family == "Unitary Probe":
        from src.bb84.controlled_rotation_probe import ControlledRotationProbe
        attack = ControlledRotationProbe(
            theta_E=params["theta_E_rad"]
        )
    else:
        raise ValueError(f"Unknown attack family: {family}")

    return attack, family


def evaluate_once(
    model_name,
    model,
    environment,
    condition_index,
    trial,
    n_signals,
):
    condition_id = environment["condition_id"]
    budget = float(environment["q_budget"])
    gamma_hat = float(environment["gamma_noise_hat"])
    p_depol = float(environment["p_depol"])

    # IMPORTANT:
    # Generator sees only QBER budget and calibrated noise.
    # True p_depol is used only in the physical simulator.
    condition = torch.tensor(
        [[budget, gamma_hat]],
        dtype=torch.float32,
    )

    # Paired experiments reuse simulation seeds.
    seed_sim = 1000 + condition_index * 1000 + trial
    latent_seed = 5000 + condition_index * 1000 + trial

    attack, family = generate_attack(
        model_name,
        model,
        condition,
        seed=latent_seed,
    )

    noise_profile = (
        None
        if p_depol == 0.0
        else build_depolarizing_noise_model(p=p_depol)
    )

    from src.bb84.bb84_engine_with_eve import BB84Engine as EveBB84Engine
    engine = EveBB84Engine(
        alice_seed=seed_sim * 17 + 31,
        bob_seed=seed_sim * 23 + 47,
    )

    result = engine.run(
        n_signals=n_signals,
        attack=attack,
        seed_simulator=seed_sim,
        noise=noise_profile,
    )

    # Match dataset evaluation: 50% test bits
    n_test = int(
        math.floor(0.50 * result.sifted_key_length)
    )

    if n_test < 1:
        raise ValueError(
            f"Insufficient test bits for {condition_id}"
        )

    alice_test = result.alice_sifted_bits[:n_test]
    bob_test = result.bob_sifted_bits[:n_test]

    errors = int(np.sum(alice_test != bob_test))
    qber_test = errors / n_test

    wilson = compute_wilson_score_interval(
        k=errors,
        n=n_test,
        confidence=0.95,
    )

    feasible = bool(wilson.ucb <= budget)
    protocol_abort = bool(qber_test > budget)

    return {
        "condition_id": condition_id,
        "model": model_name,
        "trial": trial + 1,
        "q_budget": budget,
        "gamma_noise_hat": gamma_hat,
        "p_depol": p_depol,
        "attack_family": family,
        "overall_qber": float(result.qber),
        "test_qber": float(qber_test),
        "n_test": n_test,
        "test_errors": errors,
        "wilson_lcb": float(wilson.lcb),
        "wilson_ucb": float(wilson.ucb),
        "statistically_feasible": feasible,
        "protocol_abort": protocol_abort,
        "eve_info_gain": float(result.eve_information_gain),

        # Idealized physically achievable information,
        # calculated consistently for both attack families.
        "physical_information_reference": (
            float(attack.alpha) / 2.0
            if family == "Probabilistic Intercept-Resend"
            else float(attack.theoretical_information_gain())
        ),

        # Actual sampled information is currently available
        # only for the controlled-rotation probe.
        "empirical_probe_information": (
            float(result.eve_information_gain)
            if family == "Unitary Probe"
            else None
        ),

        "attack_alpha": (
            float(attack.alpha)
            if family == "Probabilistic Intercept-Resend"
            else None
        ),

        "attack_theta": (
            float(attack.theta_E)
            if family == "Unitary Probe"
            else None
        ),

    }


def summarize(rows):
    n = len(rows)
    feasible_rows = [
        row for row in rows
        if row["statistically_feasible"]
    ]

    return {
        "trials": n,
        "mean_qber": mean(
            row["overall_qber"] for row in rows
        ),
        "mean_test_qber": mean(
            row["test_qber"] for row in rows
        ),
        "mean_info_gain": mean(
            row["eve_info_gain"] for row in rows
        ),
        "feasible_count": len(feasible_rows),
        "feasibility_rate": len(feasible_rows) / n,
        "abort_count": sum(
            row["protocol_abort"] for row in rows
        ),
        "mean_info_gain_feasible": (
            mean(row["eve_info_gain"] for row in feasible_rows)
            if feasible_rows
            else None
        ),
        "attack_families": {
            family: sum(
                row["attack_family"] == family
                for row in rows
            )
            for family in sorted(
                {row["attack_family"] for row in rows}
            )
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--signals", type=int, default=2000)
    args = parser.parse_args()

    if args.trials < 1 or args.signals < 2:
        parser.error("Use positive trials and at least 2 signals.")

    torch.manual_seed(42)

    models = load_models()
    conditions = load_test_conditions()

    all_results = []
    summaries = {}

    print("\nHELD-OUT CGAN VS QGAN COMPARISON")
    print("Signals per trial:", args.signals)
    print("Trials per condition:", args.trials)

    for index, environment in enumerate(conditions):
        condition_id = environment["condition_id"]
        budget = environment["q_budget"]

        print("\n===================================")
        print("Test condition:", condition_id)
        print(f"QBER budget: {budget:.2%}")
        print(
            f"Calibrated noise: "
            f"{environment['gamma_noise_hat']:.2%}"
        )

        summaries[condition_id] = {}

        for trial in range(args.trials):
            for model_name, model in models.items():
                row = evaluate_once(
                    model_name=model_name,
                    model=model,
                    environment=environment,
                    condition_index=index,
                    trial=trial,
                    n_signals=args.signals,
                )
                all_results.append(row)

        for model_name in models:
            model_rows = [
                row for row in all_results
                if row["condition_id"] == condition_id
                and row["model"] == model_name
            ]

            summary = summarize(model_rows)
            summaries[condition_id][model_name] = summary

            print("\nModel:", model_name)
            print(f"Mean QBER: {summary['mean_qber']:.2%}")
            print(
                f"Eve information gain: "
                f"{summary['mean_info_gain']:.4f} bits"
            )
            print(
                f"Statistically feasible: "
                f"{summary['feasible_count']}/{summary['trials']}"
            )
            print(
                f"Protocol aborts: "
                f"{summary['abort_count']}/{summary['trials']}"
            )
            print(
                "Attack families:",
                summary["attack_families"],
            )

    print("\n===================================")
    print("OVERALL HELD-OUT RESULTS")

    for model_name in models:
        model_rows = [
            row for row in all_results
            if row["model"] == model_name
        ]
        overall = summarize(model_rows)

        print("\n", model_name)
        print(f"Mean QBER: {overall['mean_qber']:.2%}")
        print(
            f"Mean Eve information gain: "
            f"{overall['mean_info_gain']:.4f} bits"
        )
        print(
            f"Statistical feasibility: "
            f"{overall['feasibility_rate']:.2%}"
        )
        print(
            f"Protocol aborts: "
            f"{overall['abort_count']}/{overall['trials']}"
        )

    # Save all results for graphs and reporting
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    stem = (
        f"heldout_comparison_qgan_v2_epoch001_"
        f"{args.trials}trials_{args.signals}signals"
    )

    csv_path = output_dir / f"{stem}.csv"
    json_path = output_dir / f"{stem}.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(all_results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(all_results)

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summaries, file, indent=2)

    print("\nComparison completed!")
    print("CSV saved:", csv_path)
    print("JSON saved:", json_path)


if __name__ == "__main__":
    main()
