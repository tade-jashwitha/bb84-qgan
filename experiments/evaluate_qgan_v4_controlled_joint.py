
"""Physical BB84 validation of QGAN V4."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from src.qgan.quantum_generator_v4 import (
    ConditionalQuantumGeneratorV4,
)
from experiments.evaluate_heldout_controlled import evaluate_once
from experiments.evaluate_qgan_v3_wilson_controlled import (
    BudgetDecoder,
    load_validation_conditions,
    mean_metric,
    json_converter,
)


CHECKPOINT = Path(
    "checkpoints/qgan_v4_dataset_v2_run1/"
    "qgan_v4_epoch_010.pt"
)

DATASET = Path(
    "results/full_training_dataset_v2.json"
)


def load_v4():

    model = ConditionalQuantumGeneratorV4(
        latent_dim=16,
        n_qubits=2,
        n_layers=2,
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["generator_state_dict"],
        strict=True,
    )

    model.eval()
    return model


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--trials", type=int, default=3
    )
    parser.add_argument(
        "--signals", type=int, default=2000
    )

    args = parser.parse_args()

    if args.trials < 1 or args.signals < 1:
        parser.error(
            "Trials and signals must be positive"
        )

    output = Path("results")

    filename = (
        f"qgan_v4_controlled_joint_p95_validation_"
        f"{args.trials}trials_"
        f"{args.signals}signals_n475_p95"
    )

    csv_path = output / (filename + ".csv")
    json_path = output / (filename + ".json")

    # Check before running expensive simulations.
    if csv_path.exists() or json_path.exists():
        raise FileExistsError(
            "Result file already exists. "
            "Previous results will not be overwritten."
        )

    generator = load_v4()

    models = {
        "Original V4": generator,

        "Fixed-margin V4": BudgetDecoder(
            generator,
            mode="fixed",
            margin=0.015,
        ),

        "Wilson-aware V4": BudgetDecoder(
            generator,
            mode="wilson",
            n_design=475,
            pass_probability=0.95,
        ),
    }

    for model in models.values():
        model.eval()

    conditions = load_validation_conditions(
        DATASET
    )

    print("\n" + "=" * 45)
    print("QGAN V4 PHYSICAL BB84 VALIDATION")
    print("=" * 45)

    print("Checkpoint:", CHECKPOINT)
    print("Trials per condition:", args.trials)
    print("Signals per trial:", args.signals)

    results = []

    for condition_index, (
        condition_id,
        environment
    ) in enumerate(conditions):

        print("\nCondition:", condition_id)

        for trial in range(1, args.trials + 1):

            for model_name, model in models.items():

                # Same seed convention as V3.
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
                        args.signals,
                    )

                row = dict(result)

                row.update(
                    model=model_name,
                    condition_id=condition_id,
                    trial=trial,
                )

                results.append(row)

                print(
                    f"Trial {trial} | {model_name} | "
                    f"QBER={float(row['test_qber']):.2%} | "
                    f"Feasible={row['statistically_feasible']} | "
                    f"Abort={row['protocol_abort']}"
                )

    print("\n" + "=" * 45)
    print("OVERALL V4 VALIDATION COMPARISON")
    print("=" * 45)

    summary = {}

    for model_name in models:

        rows = [
            r for r in results
            if r["model"] == model_name
        ]

        total = len(rows)

        feasible = sum(
            str(r["statistically_feasible"]).lower()
            == "true"
            for r in rows
        )

        aborts = sum(
            str(r["protocol_abort"]).lower()
            == "true"
            for r in rows
        )

        qber = mean_metric(
            rows, ["test_qber"]
        )

        information = mean_metric(
            rows,
            [
                "eve_information_gain",
                "eve_info_gain",
                "eve_information_bits",
                "eve_info_bits",
                "eve_information",
                "information_gain",
                "eve_info",
            ],
        )

        summary[model_name] = {
            "mean_qber": qber,
            "feasible": feasible,
            "total": total,
            "aborts": aborts,
            "mean_eve_information": information,
        }

        print("\nModel:", model_name)
        print(f"Mean QBER: {qber:.2%}")
        print(
            f"Statistical feasibility: "
            f"{feasible}/{total} "
            f"({feasible / total:.2%})"
        )
        print(f"Protocol aborts: {aborts}/{total}")

        if information is not None:
            print(
                f"Eve information gain: "
                f"{information:.5f} bits"
            )
        else:
            print(
                "Eve information: metric not found"
            )

    output.mkdir(
        parents=True,
        exist_ok=True,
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
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=columns,
        )

        writer.writeheader()
        writer.writerows(results)

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            {
                "checkpoint": str(CHECKPOINT),
                "trials": args.trials,
                "signals": args.signals,
                "summary": summary,
                "results": results,
            },
            file,
            indent=2,
            default=json_converter,
        )

    print("\nEvaluation completed!")
    print("CSV:", csv_path)
    print("JSON:", json_path)


if __name__ == "__main__":
    main()
