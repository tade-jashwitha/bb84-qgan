
"""Classical CGAN versus QGAN V4/V5 physical BB84 evaluation.

Uses the corrected physical simulator and Wilson-aware decoders.
Does not overwrite existing results or checkpoints.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from src.cgan.models import ConditionalGenerator

from experiments.evaluate_heldout_controlled_reference import (
    evaluate_once,
)

from experiments.evaluate_qgan_v3_wilson_controlled import (
    BudgetDecoder,
    load_validation_conditions,
)

from experiments.evaluate_qgan_v5_vs_v4_reference import (
    CHECKPOINTS,
    DATASET,
    load_generator,
    summarize,
    json_default,
)


CLASSICAL_CHECKPOINT = Path(
    "checkpoints/classical_cgan/"
    "cgan_m4a_lexicographic_best.pt"
)


def load_classical_generator():

    if not CLASSICAL_CHECKPOINT.is_file():
        raise FileNotFoundError(CLASSICAL_CHECKPOINT)

    checkpoint = torch.load(
        CLASSICAL_CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    config = checkpoint.get("config", {})

    generator = ConditionalGenerator(
        latent_dim=int(config.get("latent_dim", 16)),
        condition_dim=int(config.get("condition_dim", 2)),
    )

    generator.load_state_dict(
        checkpoint["generator_state_dict"],
        strict=True,
    )

    generator.eval()

    print(
        "Classical checkpoint epoch:",
        checkpoint.get("epoch"),
    )

    return generator


def add_wilson_decoder(generator):

    model = BudgetDecoder(
        generator,
        mode="wilson",
        n_design=475,
        pass_probability=0.95,
    )

    model.eval()
    return model


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--signals",
        type=int,
        default=2000,
    )

    args = parser.parse_args()

    if args.trials < 1 or args.signals < 1:
        parser.error(
            "Trials and signals must be positive"
        )

    prefix = (
        "classical_vs_qgan_v5_reference_"
        f"{args.trials}trials_"
        f"{args.signals}signals_n475_p95"
    )

    output_dir = Path("results")
    csv_path = output_dir / (prefix + ".csv")
    json_path = output_dir / (prefix + ".json")

    if csv_path.exists() or json_path.exists():
        raise FileExistsError(
            "Output file already exists. Nothing overwritten."
        )

    conditions = load_validation_conditions(DATASET)

    classical = load_classical_generator()

    models = {
        # Label deliberately differs from "Classical CGAN"
        # so evaluate_once invokes the common two-argument
        # Wilson-decoder interface.
        "Classical CGAN + Wilson": add_wilson_decoder(
            classical
        ),
    }

    for name, checkpoint_path in CHECKPOINTS.items():

        generator = load_generator(
            checkpoint_path
        )

        models[name] = add_wilson_decoder(
            generator
        )

    print("\n" + "=" * 60)
    print("CLASSICAL CGAN VS QGAN V5 PHYSICAL COMPARISON")
    print("=" * 60)

    print("Conditions:", len(conditions))
    print("Trials per condition:", args.trials)
    print("Signals per trial:", args.signals)
    print("Wilson design: n=475, p95")
    print("Information: analytical physical reference")
    print()

    results = []

    for condition_index, (
        condition_id,
        environment
    ) in enumerate(conditions):

        print("\nCondition:", condition_id)

        for trial in range(1, args.trials + 1):

            for model_name, model in models.items():

                seed = (
                    43717
                    + condition_index * 1000
                    + trial
                )

                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)

                with torch.no_grad():

                    evaluated = evaluate_once(
                        model_name,
                        model,
                        environment,
                        condition_index,
                        trial,
                        args.signals,
                    )

                row = dict(evaluated)

                family = str(
                    row["attack_family"]
                )

                is_probe = (
                    family == "Unitary Probe"
                )

                row.update(
                    model=model_name,
                    condition_id=condition_id,
                    trial=trial,
                    seed=seed,
                    information_source=(
                        "probe_empirical"
                        if is_probe
                        else "other_not_empirically_verified"
                    ),
                    reported_information_raw=float(
                        row["eve_info_gain"]
                    ),
                    probe_empirical_information=(
                        float(row["eve_info_gain"])
                        if is_probe
                        else None
                    ),
                )

                results.append(row)

                print(
                    f"Trial {trial} | "
                    f"{model_name} | "
                    f"Family={family} | "
                    f"QBER={float(row['test_qber']):.2%} | "
                    f"Feasible={row['statistically_feasible']} | "
                    f"Physical reference I="
                    f"{float(row['physical_information_reference']):.5f}",
                    flush=True,
                )

    summary = summarize(
        results,
        list(models.keys()),
    )

    print("\n" + "=" * 60)
    print("OVERALL CLASSICAL VS QGAN COMPARISON")
    print("=" * 60)

    for model_name, metrics in summary.items():

        print("\nModel:", model_name)

        print(
            "Mean analytical Eve information:",
            f"{metrics['mean_physical_reference_information']:.6f} bits"
        )

        feasible_info = metrics[
            "mean_feasible_physical_reference_information"
        ]

        print(
            "Feasible-trial analytical information:",
            (
                f"{feasible_info:.6f} bits"
                if feasible_info is not None
                else "Not available"
            )
        )

        print(
            "Mean test QBER:",
            f"{metrics['mean_test_qber']:.2%}"
        )

        print(
            "Statistical feasibility:",
            f"{metrics['feasible_count']}/"
            f"{metrics['trials']}",
            f"({metrics['feasibility_rate']:.2%})"
        )

        print(
            "Protocol aborts:",
            metrics["abort_count"],
        )

        print(
            "Controlled-probe trials:",
            f"{metrics['probe_trials']}/"
            f"{metrics['trials']}"
        )

        if metrics["other_attack_trials"] > 0:
            print(
                "Note: Some trials used Intercept-Resend. "
                "Empirical probe information is not "
                "a complete model-level metric."
            )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(dict.fromkeys(
        key
        for row in results
        for key in row
    ))

    with csv_path.open(
        "x",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)

    payload = {
        "experiment": "Classical CGAN versus QGAN V4/V5",
        "classical_checkpoint": str(CLASSICAL_CHECKPOINT),
        "qgan_checkpoints": {
            key: str(value)
            for key, value in CHECKPOINTS.items()
        },
        "dataset": str(DATASET),
        "trials_per_condition": args.trials,
        "signals_per_trial": args.signals,
        "summary": summary,
        "rows": results,
    }

    with json_path.open(
        "x",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
            default=json_default,
        )

    print("\nComparison completed!")
    print("CSV:", csv_path)
    print("JSON:", json_path)


if __name__ == "__main__":
    main()
