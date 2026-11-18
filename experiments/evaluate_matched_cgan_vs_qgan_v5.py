
"""Matched Classical CGAN vs Hybrid QGAN V5 evaluation.

Run from the bb84-qgan-research repository root.

Requires the corrected BB84 engine where PIR and probe both
report empirical conditional mutual information.

No training is performed. Existing checkpoints and historical
results are never overwritten.
"""

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.cgan.models import ConditionalGenerator
from src.dataset.generator import generate_environmental_condition
from experiments.evaluate_classical_vs_qgan_v5_reference import (
    add_wilson_decoder,
)
from experiments.evaluate_qgan_v5_vs_v4_reference import (
    load_generator,
)
from experiments.evaluate_heldout_controlled_reference import (
    evaluate_once,
)


# ============================================================
# 1. CHECKPOINTS
# ============================================================

CLASSICAL_PATH = Path(
    "checkpoints/cgan_v5_matched_run1/"
    "cgan_v5_matched_epoch_010.pt"
)

QGAN_PATH = Path(
    "checkpoints/qgan_v5_physical_run1/"
    "qgan_v5_epoch_008.pt"
)

DATASET_PATH = Path(
    "results/full_training_dataset_v2.json"
)

EXPECTED_HASHES = {
    "Classical CGAN": (
        "79A91EC05EC7430B90C72E796E2F3D2D"
        "DD5EC2AF2E88743E7E2282EB103A2263"
    ),
    "QGAN V5": (
        "F4374EA1E05F4218CE5A48712D7A439"
        "AE3A51B6181904AFAF027B1199A6155C9"
    ),
}


# ============================================================
# 2. EVALUATION CONDITIONS
# ============================================================

# New condition IDs avoid confusion with historical C25-C32.
# These conditions were designed after previous experiments,
# so do not describe them as a fully blinded test.

CONDITIONS = [
    ("MATCH01", 0.018, 0.065, 52001),
    ("MATCH02", 0.034, 0.085, 52002),
    ("MATCH03", 0.052, 0.065, 52003),
    ("MATCH04", 0.064, 0.085, 52004),
]


# ============================================================
# 3. REPRODUCIBILITY CHECKS
# ============================================================

def calculate_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest().upper()


def verify_files():
    print("\nVERIFYING RESEARCH FILES")
    print("=" * 60)

    for path in [
        CLASSICAL_PATH,
        QGAN_PATH,
        DATASET_PATH,
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    classical_hash = calculate_hash(CLASSICAL_PATH)
    qgan_hash = calculate_hash(QGAN_PATH)

    if classical_hash != EXPECTED_HASHES["Classical CGAN"]:
        raise RuntimeError("Classical checkpoint hash mismatch!")

    if qgan_hash != EXPECTED_HASHES["QGAN V5"]:
        raise RuntimeError("QGAN checkpoint hash mismatch!")

    engine_file = Path(
        "src/bb84/bb84_engine_with_eve.py"
    )

    if not engine_file.is_file():
        raise FileNotFoundError(engine_file)

    engine_source = engine_file.read_text(
        encoding="utf-8"
    )

    if "empirical_conditional_mutual_information" not in engine_source:
        raise RuntimeError(
            "Corrected Eve-information estimator not detected. "
            "Verify the Codex fix before running."
        )

    print("Classical CGAN checkpoint: VERIFIED")
    print("QGAN V5 checkpoint: VERIFIED")
    print("Dataset: FOUND")
    print("Updated Eve-information field: FOUND")

    return {
        "classical_sha256": classical_hash,
        "qgan_sha256": qgan_hash,
        "dataset_sha256": calculate_hash(DATASET_PATH),
    }


# ============================================================
# 4. LOAD TRAINED MODELS
# ============================================================

def load_models():
    print("\nLOADING TRAINED MODELS")
    print("=" * 60)

    classical_checkpoint = torch.load(
        CLASSICAL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    if classical_checkpoint["epoch"] != 10:
        raise RuntimeError(
            "Expected matched Classical CGAN Epoch 10"
        )

    classical = ConditionalGenerator(
        latent_dim=16,
        condition_dim=2,
    )

    classical.load_state_dict(
        classical_checkpoint["generator_state_dict"],
        strict=True,
    )

    classical.eval()

    qgan_checkpoint = torch.load(
        QGAN_PATH,
        map_location="cpu",
        weights_only=True,
    )

    if qgan_checkpoint["epoch"] != 8:
        raise RuntimeError(
            "Expected QGAN V5 Epoch 8"
        )

    qgan = load_generator(QGAN_PATH)
    qgan.eval()

    # Both models receive the same Wilson-aware decoder.
    classical = add_wilson_decoder(classical)
    qgan = add_wilson_decoder(qgan)

    classical.eval()
    qgan.eval()

    print("Matched Classical CGAN E10: LOADED")
    print("Hybrid QGAN V5 E8: LOADED")

    # "Classical CGAN" is deliberately used here because the
    # existing evaluator recognizes this exact model label.
    return {
        "Matched CGAN E10": classical,
        "QGAN V5 E8": qgan,
    }


# ============================================================
# 5. BUILD ENVIRONMENT CONDITIONS
# ============================================================

def build_conditions(number):
    environments = []

    for cid, p, budget, calibration_seed in CONDITIONS[:number]:
        env = generate_environmental_condition(
            condition_id=cid,
            p_depol=p,
            q_budget=budget,
            n_calib=1000,
            seed_calib=calibration_seed,
            partition="test",
        )

        environments.append(env)

    return environments


# ============================================================
# 6. AGGREGATE EVALUATION RESULTS
# ============================================================

def safe_mean(values):
    if len(values) == 0:
        return None

    return float(mean(values))


def summarize(rows):
    feasible_rows = [
        row for row in rows
        if row["statistically_feasible"]
    ]

    empirical_information = [
        row["empirical_eve_cmi"]
        for row in rows
    ]

    analytical_information = [
        row["physical_information_reference"]
        for row in rows
    ]

    adjusted_empirical = [
        row["empirical_eve_cmi"]
        if row["statistically_feasible"] else 0.0
        for row in rows
    ]

    adjusted_analytical = [
        row["physical_information_reference"]
        if row["statistically_feasible"] else 0.0
        for row in rows
    ]

    return {
        "total_trials": len(rows),

        "mean_test_qber": safe_mean([
            row["test_qber"] for row in rows
        ]),

        "mean_empirical_eve_cmi": safe_mean(
            empirical_information
        ),

        "mean_analytical_information": safe_mean(
            analytical_information
        ),

        "feasibility_adjusted_empirical_cmi": safe_mean(
            adjusted_empirical
        ),

        "feasibility_adjusted_analytical_information": safe_mean(
            adjusted_analytical
        ),

        "wilson_feasible_count": len(feasible_rows),

        "wilson_feasibility_rate": (
            len(feasible_rows) / len(rows)
            if rows else None
        ),

        "protocol_abort_count": sum(
            int(row["protocol_abort"])
            for row in rows
        ),
    }


# ============================================================
# 7. MAIN EVALUATION
# ============================================================

def run_evaluation(args):
    fingerprints = verify_files()

    conditions = build_conditions(args.conditions)

    print("\nEVALUATION CONFIGURATION")
    print("=" * 60)

    for env in conditions:
        print(
            env.condition_id,
            "p =", env.p_depol,
            "budget =", env.q_budget,
            "gamma =", env.gamma_noise_hat,
        )

    print("Trials per condition:", args.trials)
    print("Signals per trial:", args.signals)

    if args.dry_run:
        print("\nDRY RUN SUCCESSFUL")
        print("No model evaluation or result writing performed.")
        return

    output_dir = Path("results")

    output_stem = (
        f"matched_cgan_qgan_"
        f"{args.conditions}c_"
        f"{args.trials}t_"
        f"{args.signals}s"
    )

    csv_path = output_dir / f"{output_stem}.csv"
    json_path = output_dir / f"{output_stem}.json"

    # Preserve existing experiment results.
    if csv_path.exists() or json_path.exists():
        raise FileExistsError(
            "Output already exists. Refusing to overwrite. "
            "Choose another trials/signals configuration."
        )

    models = load_models()
    all_rows = []

    print("\nSTARTING MATCHED EVALUATION")
    print("=" * 60)

    for condition_index, env in enumerate(conditions):

        environment = {
            "condition_id": env.condition_id,
            "p_depol": env.p_depol,
            "q_budget": env.q_budget,
            "gamma_noise_hat": env.gamma_noise_hat,
        }

        for trial in range(1, args.trials + 1):

            # Same seeds for both model evaluations.
            fixed_seed = (
                43717
                + (1700 + condition_index) * 1000
                + trial
            )

            for model_name, model in models.items():

                random.seed(fixed_seed)
                np.random.seed(fixed_seed)
                torch.manual_seed(fixed_seed)

                with torch.no_grad():
                    result = evaluate_once(
                        model_name,
                        model,
                        environment,
                        1700 + condition_index,
                        trial,
                        args.signals,
                    )

                row = dict(result)

                row["model"] = model_name
                row["condition_id"] = env.condition_id
                row["trial"] = trial
                row["setup_seed"] = fixed_seed

                row["empirical_eve_cmi"] = float(
                    row["eve_info_gain"]
                )

                row["n_calib"] = env.n_calib
                row["k_calib"] = env.k_calib
                row["seed_calib"] = env.seed_calib

                for field in [
                    "empirical_eve_cmi",
                    "physical_information_reference",
                    "test_qber",
                    "wilson_ucb",
                ]:
                    if not math.isfinite(float(row[field])):
                        raise RuntimeError(
                            f"Invalid numerical result: {field}"
                        )

                if not (
                    -1e-6 <= row["empirical_eve_cmi"] <= 1.000001
                ):
                    raise RuntimeError(
                        "Empirical Eve information outside [0,1]"
                    )

                all_rows.append(row)

                print(
                    f"{env.condition_id} | "
                    f"Trial {trial} | "
                    f"{model_name} | "
                    f"QBER={row['test_qber']:.2%} | "
                    f"Wilson="
                    f"{'PASS' if row['statistically_feasible'] else 'FAIL'} | "
                    f"I_emp={row['empirical_eve_cmi']:.5f} | "
                    f"I_ref={row['physical_information_reference']:.5f}",
                    flush=True,
                )

    # ========================================================
    # 8. RESULTS
    # ========================================================

    summaries = {}

    for model_name in models:
        model_rows = [
            row for row in all_rows
            if row["model"] == model_name
        ]

        summaries[model_name] = summarize(model_rows)

    print("\nFINAL COMPARISON")
    print("=" * 60)

    for model_name, stats in summaries.items():
        print("\nMODEL:", model_name)
        print(json.dumps(stats, indent=2))

    # ========================================================
    # 9. SAVE RESULTS
    # ========================================================

    output = {
        "experiment": (
            "Matched Classical CGAN vs Hybrid QGAN V5"
        ),
        "notes": (
            "Recipe-matched comparison; not parameter-matched "
            "or warm-start-matched. No quantum advantage claim. "
            "Empirical CMI is a finite-sample plug-in estimate."
        ),
        "checkpoint_hashes": fingerprints,
        "wilson_design": {
            "n_design": 475,
            "pass_probability": 0.95,
        },
        "conditions": [
            {
                "condition_id": env.condition_id,
                "p_depol": env.p_depol,
                "q_budget": env.q_budget,
                "gamma_noise_hat": env.gamma_noise_hat,
            }
            for env in conditions
        ],
        "trials_per_condition": args.trials,
        "signals_per_trial": args.signals,
        "summary": summaries,
        "rows": all_rows,
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    columns = list(
        dict.fromkeys(
            key
            for row in all_rows
            for key in row.keys()
        )
    )

    with csv_path.open(
        "x", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(all_rows)

    with json_path.open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("\nRESULT FILES CREATED")
    print("CSV:", csv_path)
    print("JSON:", json_path)


# ============================================================
# 10. COMMAND-LINE ARGUMENTS
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate matched Classical CGAN "
            "against Hybrid QGAN V5."
        )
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

    if args.trials < 1:
        parser.error("trials must be positive")

    if args.signals < 10:
        parser.error("signals must be at least 10")

    if not 1 <= args.conditions <= len(CONDITIONS):
        parser.error("conditions must be between 1 and 4")

    run_evaluation(args)
