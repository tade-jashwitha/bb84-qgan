
"""Compare QGAN V4 and V5 using controlled-probe BB84 evaluation.

All models:
- Use matching conditions and trial seeds.
- Use the corrected Wilson-aware decoder.
- Use the controlled-rotation BB84 evaluation.
- Keep empirical probe information separate from other metrics.

Existing models, checkpoints and results are not modified.
"""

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

from experiments.evaluate_heldout_controlled_reference import (
    evaluate_once,
)

from experiments.evaluate_qgan_v3_wilson_controlled import (
    BudgetDecoder,
    load_validation_conditions,
)


DATASET = Path(
    "results/full_training_dataset_v2.json"
)

CHECKPOINTS = {
    "V4 Epoch 10": Path(
        "checkpoints/qgan_v4_dataset_v2_run1/"
        "qgan_v4_epoch_010.pt"
    ),
    "V5 Epoch 8": Path(
        "checkpoints/qgan_v5_physical_run1/"
        "qgan_v5_epoch_008.pt"
    ),
    "V5 Epoch 10": Path(
        "checkpoints/qgan_v5_physical_run1/"
        "qgan_v5_epoch_010.pt"
    ),
}


def load_generator(checkpoint_path):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint: {checkpoint_path}"
        )

    generator = ConditionalQuantumGeneratorV4(
        latent_dim=16,
        n_qubits=2,
        n_layers=2,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    generator.load_state_dict(
        checkpoint["generator_state_dict"],
        strict=True,
    )

    generator.eval()
    return generator


def mean(values):
    if not values:
        return None
    return sum(values) / len(values)


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Cannot serialize type {type(value).__name__}"
    )


def summarize(rows, model_names):
    summary = {}

    for name in model_names:

        group = [
            row for row in rows
            if row["model"] == name
        ]

        probe_rows = [
            row for row in group
            if row["information_source"] == "probe_empirical"
        ]

        feasible_rows = [
            row for row in group
            if bool(row["statistically_feasible"])
        ]

        probe_feasible_rows = [
            row for row in probe_rows
            if bool(row["statistically_feasible"])
        ]

        summary[name] = {
            "mean_physical_reference_information": mean([
                float(r["physical_information_reference"])
                for r in group
            ]),
            "mean_feasible_physical_reference_information": mean([
                float(r["physical_information_reference"])
                for r in feasible_rows
            ]),
            "trials": len(group),
            "mean_test_qber": mean([
                float(r["test_qber"])
                for r in group
            ]),
            "feasible_count": len(feasible_rows),
            "feasibility_rate": (
                len(feasible_rows) / len(group)
                if group else None
            ),
            "abort_count": sum(
                bool(r["protocol_abort"])
                for r in group
            ),
            "probe_trials": len(probe_rows),
            "other_attack_trials": (
                len(group) - len(probe_rows)
            ),
            "mean_empirical_probe_information": mean([
                float(r["probe_empirical_information"])
                for r in probe_rows
            ]),
            "mean_empirical_probe_information_feasible": mean([
                float(r["probe_empirical_information"])
                for r in probe_feasible_rows
            ]),
            "all_trials_have_empirical_probe_information": (
                len(probe_rows) == len(group)
            ),
        }

    return summary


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

    output_dir = Path("results")

    prefix = (
        "qgan_v5_vs_v4_reference_"
        f"{args.trials}trials_"
        f"{args.signals}signals_n475_p95"
    )

    csv_path = output_dir / (prefix + ".csv")
    json_path = output_dir / (prefix + ".json")

    if csv_path.exists() or json_path.exists():
        raise FileExistsError(
            "Result file already exists. "
            "Nothing overwritten."
        )

    conditions = load_validation_conditions(
        DATASET
    )

    if not conditions:
        raise RuntimeError(
            "No validation conditions found."
        )

    models = {}

    for name, checkpoint_path in CHECKPOINTS.items():

        generator = load_generator(
            checkpoint_path
        )

        model = BudgetDecoder(
            generator,
            mode="wilson",
            n_design=475,
            pass_probability=0.95,
        )

        model.eval()
        models[name] = model

    print("\n" + "=" * 58)
    print("QGAN V5 VS V4: PHYSICAL BB84 VALIDATION")
    print("=" * 58)

    print("Dataset:", DATASET)
    print("Validation conditions:", len(conditions))
    print("Trials per condition:", args.trials)
    print("Signals per trial:", args.signals)
    print("Decoder: Wilson-aware, n=475, p95")

    results = []

    for condition_index, (
        condition_id,
        environment
    ) in enumerate(conditions):

        print("\nCondition:", condition_id)

        for trial in range(1, args.trials + 1):

            for model_name, model in models.items():

                # Match the original V4 evaluation
                # seed convention.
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
                    row.get("attack_family", "")
                )

                # The corrected controlled probe reports
                # sampled Eve mutual information.
                # Other attack families are not treated
                # as empirical measurements.
                is_probe = (
                    "probe" in family.lower()
                )

                reported_information = float(
                    row["eve_info_gain"]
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
                    reported_information_raw=reported_information,
                    probe_empirical_information=(
                        reported_information
                        if is_probe
                        else None
                    ),
                )

                results.append(row)

                information_text = (
                    f"{reported_information:.5f} bits"
                    if is_probe
                    else "not comparable as empirical I"
                )

                print(
                    f"Trial {trial} | "
                    f"{model_name} | "
                    f"Family={family} | "
                    f"QBER={float(row['test_qber']):.2%} | "
                    f"Feasible={row['statistically_feasible']} | "
                    f"Abort={row['protocol_abort']} | "
                    f"Empirical I={information_text}",
                    flush=True,
                )

    summary = summarize(
        results,
        list(models.keys())
    )

    print("\n" + "=" * 58)
    print("OVERALL V5 VS V4 VALIDATION COMPARISON")
    print("=" * 58)

    for name, metrics in summary.items():

        print("\nModel:", name)

        print(
            "Mean analytical physical information:",
            f"{metrics['mean_physical_reference_information']:.6f} bits"
        )

        feasible_reference = metrics[
            "mean_feasible_physical_reference_information"
        ]

        print(
            "Mean feasible analytical information:",
            (
                f"{feasible_reference:.6f} bits"
                if feasible_reference is not None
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
            f"{metrics['abort_count']}/"
            f"{metrics['trials']}"
        )

        print(
            "Controlled-probe trials:",
            f"{metrics['probe_trials']}/"
            f"{metrics['trials']}"
        )

        information = metrics[
            "mean_empirical_probe_information"
        ]

        if information is not None:
            print(
                "Mean empirical probe information:",
                f"{information:.6f} bits"
            )
        else:
            print(
                "Mean empirical probe information: "
                "Not available"
            )

        feasible_info = metrics[
            "mean_empirical_probe_information_feasible"
        ]

        if feasible_info is not None:
            print(
                "Mean feasible-probe information:",
                f"{feasible_info:.6f} bits"
            )
        else:
            print(
                "Mean feasible-probe information: "
                "Not available"
            )

        if metrics["other_attack_trials"] > 0:
            print(
                "CAUTION: Other attack families occurred. "
                "Probe-only information is a subset metric, "
                "not an overall model information score."
            )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = list(dict.fromkeys(
        key
        for row in results
        for key in row.keys()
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

        for row in results:
            writer.writerow(row)

    payload = {
        "experiment": "QGAN V5 versus V4 controlled probe",
        "dataset": str(DATASET),
        "checkpoints": {
            name: str(path)
            for name, path in CHECKPOINTS.items()
        },
        "trials_per_condition": args.trials,
        "signals_per_trial": args.signals,
        "decoder": "Wilson-aware p95 n475",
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

    print("\nEvaluation completed!")
    print("CSV:", csv_path)
    print("JSON:", json_path)

    print(
        "\nNote: Empirical Eve information applies "
        "to controlled-probe trials only. "
        "One trial per condition is insufficient "
        "for reliable performance conclusions."
    )


if __name__ == "__main__":
    main()
