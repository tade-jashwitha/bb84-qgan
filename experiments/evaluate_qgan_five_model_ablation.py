
"""Five-model QGAN-BB84 ablation evaluation.

Models:
1. Matched Classical CGAN E10
2. Full QGAN V5 E8
3. QGAN without entanglement E10
4. QGAN without information reward E10
5. QGAN without feasibility penalty E10

Uses the existing MATCH01-MATCH04 conditions.
This is an exploratory ablation, not an unseen-condition test.

Existing checkpoints and historical results are not modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import pennylane as qml

from src.cgan.models import ConditionalGenerator

from src.qgan.quantum_generator_v4 import (
    ConditionalQuantumGeneratorV4,
)

from experiments.evaluate_classical_vs_qgan_v5_reference import (
    add_wilson_decoder,
)

from experiments.evaluate_heldout_controlled_reference import (
    evaluate_once,
)

from experiments.train_qgan_ablation import (
    remove_entanglement_only,
)


REFERENCE = Path(
    "results/matched_cgan_qgan_4c_10t_2000s.json"
)

CHECKPOINTS = {
    "Matched CGAN E10": Path(
        "checkpoints/cgan_v5_matched_run1/"
        "cgan_v5_matched_epoch_010.pt"
    ),
    "QGAN V5 E8": Path(
        "checkpoints/qgan_v5_physical_run1/"
        "qgan_v5_epoch_008.pt"
    ),
    "QGAN no entanglement E10": Path(
        "checkpoints/ablation_noent_full_seed42/"
        "qgan_ablation_no_entanglement_epoch_010.pt"
    ),
    "QGAN no info reward E10": Path(
        "checkpoints/ablation_noinfo_full_seed42/"
        "qgan_ablation_no_information_reward_epoch_010.pt"
    ),
    "QGAN no feas penalty E10": Path(
        "checkpoints/ablation_nofeas_full_seed42/"
        "qgan_ablation_no_feasibility_penalty_epoch_010.pt"
    ),
}

VARIANTS = {
    "QGAN no entanglement E10": "no_entanglement",
    "QGAN no info reward E10": "no_information_reward",
    "QGAN no feas penalty E10": "no_feasibility_penalty",
}


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def average(values):
    return sum(values) / len(values) if values else None


def model_from_checkpoint(name):

    checkpoint = torch.load(
        CHECKPOINTS[name],
        map_location="cpu",
        weights_only=True,
    )

    expected_epoch = (
        8 if name == "QGAN V5 E8" else 10
    )

    if checkpoint.get("epoch") != expected_epoch:
        raise ValueError(
            f"{name}: unexpected checkpoint epoch"
        )

    if name == "Matched CGAN E10":

        generator = ConditionalGenerator(
            latent_dim=16,
            condition_dim=2,
        )

    else:

        generator = ConditionalQuantumGeneratorV4(
            latent_dim=16,
            n_qubits=2,
            n_layers=2,
        )

        if name in VARIANTS:

            variant = VARIANTS[name]

            if checkpoint.get("variant") != variant:
                raise ValueError(
                    f"{name}: checkpoint variant mismatch"
                )

            if variant == "no_entanglement":

                remove_entanglement_only(generator)

                z = torch.zeros(generator.n_qubits)
                c = torch.zeros(generator.n_qubits)

                specs = qml.specs(generator.circuit)(
                    z,
                    c,
                    generator.weights,
                )

                gates = specs["resources"].gate_types

                if gates.get("CNOT", 0) != 0:
                    raise ValueError(
                        "No-entanglement circuit "
                        f"still contains CNOT: {gates}"
                    )

                print(
                    "Verified: no-entanglement "
                    "circuit has zero CNOT gates"
                )

    generator.load_state_dict(
        checkpoint["generator_state_dict"],
        strict=True,
    )

    generator.eval()

    # All models use the same Wilson decoder.
    model = add_wilson_decoder(generator)
    model.eval()

    return model


def summary(rows):

    return {
        "total_trials": len(rows),

        "mean_empirical_eve_cmi": average([
            r["empirical_eve_cmi"]
            for r in rows
        ]),

        "mean_test_qber": average([
            r["test_qber"]
            for r in rows
        ]),

        "wilson_feasible_count": sum(
            bool(r["statistically_feasible"])
            for r in rows
        ),

        "wilson_feasibility_rate": average([
            float(r["statistically_feasible"])
            for r in rows
        ]),

        "feasibility_adjusted_empirical_cmi": average([
            r["empirical_eve_cmi"]
            if r["statistically_feasible"]
            else 0.0
            for r in rows
        ]),

        "mean_analytical_information_reference": average([
            r["physical_information_reference"]
            for r in rows
        ]),

        "protocol_abort_count": sum(
            bool(r["protocol_abort"])
            for r in rows
        ),

        "attack_families": {
            family: sum(
                r["attack_family"] == family
                for r in rows
            )
            for family in sorted({
                r["attack_family"]
                for r in rows
            })
        },
    }


def main():

    parser = argparse.ArgumentParser(
        description="Five-model QGAN ablation evaluation"
    )

    parser.add_argument(
        "--conditions",
        type=int,
        default=1,
    )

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

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    if (
        not 1 <= args.conditions <= 4
        or args.trials < 1
        or args.signals < 50
    ):
        parser.error(
            "Use 1-4 conditions, positive trials, "
            "and at least 50 signals"
        )

    # Verify reference experiment.
    if not REFERENCE.is_file():
        raise FileNotFoundError(
            f"Missing reference: {REFERENCE}"
        )

    # Verify all checkpoint files.
    for path in CHECKPOINTS.values():
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing checkpoint: {path}"
            )

    reference = json.loads(
        REFERENCE.read_text(encoding="utf-8")
    )

    if len(reference.get("rows", [])) != 80:
        raise ValueError(
            "Expected original 80-row evaluation JSON"
        )

    conditions = reference["conditions"][
        :args.conditions
    ]

    if len(conditions) != args.conditions:
        raise ValueError(
            "Missing condition specifications"
        )

    hashes = {
        name: sha256(path)
        for name, path in CHECKPOINTS.items()
    }

    original_hashes = reference["checkpoint_hashes"]

    expected_hashes = [
        ("Matched CGAN E10", "classical_sha256"),
        ("QGAN V5 E8", "qgan_sha256"),
    ]

    for name, key in expected_hashes:

        if (
            hashes[name].lower()
            != original_hashes[key].lower()
        ):
            raise ValueError(
                f"Checkpoint SHA256 mismatch: {name}"
            )

    # Verify the corrected Eve-information engine.
    engine = Path(
        "src/bb84/bb84_engine_with_eve.py"
    )

    if (
        not engine.exists()
        or "empirical_conditional_mutual_information"
        not in engine.read_text(encoding="utf-8")
    ):
        raise ValueError(
            "Corrected empirical Eve-CMI "
            "engine not detected"
        )

    # Load all five models.
    models = {
        name: model_from_checkpoint(name)
        for name in CHECKPOINTS
    }

    print("\n" + "=" * 60)
    print("FIVE-MODEL QGAN ABLATION EVALUATION")
    print("=" * 60)

    print("All five checkpoints loaded successfully")
    print("Original checkpoint hashes verified")

    for name in models:
        print("LOADED:", name)

    print(
        "Conditions:",
        [c["condition_id"] for c in conditions],
    )

    if args.dry_run:
        print(
            "\nDRY RUN PASSED: "
            "No simulations or files written"
        )
        return

    # Never overwrite historical results.
    stem = (
        f"qgan_5model_ablation_"
        f"{args.conditions}c_"
        f"{args.trials}t_"
        f"{args.signals}s"
    )

    output_json = Path("results") / f"{stem}.json"
    output_csv = Path("results") / f"{stem}.csv"

    if output_json.exists() or output_csv.exists():
        raise FileExistsError(
            f"Output already exists: "
            f"{output_json} or {output_csv}"
        )

    rows = []

    print("\nSTARTING BB84 EVALUATION")
    print("=" * 60)

    for index, condition in enumerate(conditions):

        condition_index = 1700 + index

        for trial in range(
            1,
            args.trials + 1,
        ):

            setup_seed = (
                43717
                + condition_index * 1000
                + trial
            )

            for name, model in models.items():

                # Paired seeds for every model.
                random.seed(setup_seed)
                np.random.seed(setup_seed)
                torch.manual_seed(setup_seed)

                with torch.no_grad():

                    evaluated = evaluate_once(
                        name,
                        model,
                        condition,
                        condition_index,
                        trial,
                        args.signals,
                    )

                row = dict(evaluated)

                row.update({
                    "model": name,
                    "condition_id": condition["condition_id"],
                    "trial": trial,
                    "setup_seed": setup_seed,

                    "seed_simulator": (
                        1000
                        + condition_index * 1000
                        + trial
                    ),

                    "latent_seed": (
                        5000
                        + condition_index * 1000
                        + trial
                    ),

                    "empirical_eve_cmi": float(
                        evaluated["eve_info_gain"]
                    ),

                    "checkpoint_sha256": hashes[name],
                })

                metric_keys = (
                    "test_qber",
                    "wilson_ucb",
                    "empirical_eve_cmi",
                    "physical_information_reference",
                )

                if not all(
                    math.isfinite(float(row[key]))
                    for key in metric_keys
                ):
                    raise ValueError(
                        f"Non-finite metric: "
                        f"{name}, trial {trial}"
                    )

                rows.append(row)

                status = (
                    "PASS"
                    if row["statistically_feasible"]
                    else "FAIL"
                )

                print(
                    f'{condition["condition_id"]} | '
                    f'Trial {trial} | '
                    f'{name} | '
                    f'QBER={row["test_qber"]:.2%} | '
                    f'Wilson={status} | '
                    f'I_emp={row["empirical_eve_cmi"]:.5f}',
                    flush=True,
                )

    results = {
        name: summary([
            r for r in rows
            if r["model"] == name
        ])
        for name in models
    }

    payload = {
        "experiment": (
            "Exploratory five-model QGAN V5 ablation"
        ),

        "limitations": (
            "MATCH conditions were previously examined. "
            "No-entanglement model has entangled V4 warm start. "
            "Ablation E10 is compared with full QGAN V5 E8. "
            "Wilson decoder retained for every model."
        ),

        "conditions": conditions,
        "signals_per_trial": args.signals,
        "trials_per_condition": args.trials,

        "checkpoint_paths": {
            name: str(path)
            for name, path in CHECKPOINTS.items()
        },

        "checkpoint_sha256": hashes,

        "summary": results,
        "rows": rows,
    }

    output_json.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Exclusive mode prevents overwriting files.
    with output_json.open(
        "x",
        encoding="utf-8",
    ) as f:
        json.dump(payload, f, indent=2)

    fieldnames = list(
        dict.fromkeys(
            key
            for row in rows
            for key in row
        )
    )

    with output_csv.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 60)
    print("FINAL FIVE-MODEL RESULTS")
    print("=" * 60)

    for name, metrics in results.items():
        print(
            name,
            json.dumps(metrics, indent=2),
        )

    print("\nRESULT FILES CREATED")
    print("JSON:", output_json)
    print("CSV:", output_csv)


if __name__ == "__main__":
    main()
