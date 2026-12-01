"""
Saved mode uses the previously generated research outputs; it DOES NOT run a
new BB84 simulation. Live mode loads two frozen checkpoints and simulates one
paired BB84 trial under a selected recorded channel condition. Neither mode
writes results, retrains models, or changes checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CLASSICAL = "Matched CGAN E10"
QUANTUM = "QGAN V5 E8"
MODELS = (CLASSICAL, QUANTUM)


def load_csv(name: str) -> list[dict[str, str]]:
    path = RESULTS / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def print_header(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def flag(value: str | bool) -> bool:
    return str(value).strip().lower() in ("true", "1", "yes")


def show_saved(condition: str) -> None:
    raw = load_csv("final_bb84_cgan_vs_qgan.csv")
    adjusted = load_csv("final_bb84_cmi_permutation_audit.csv")
    if len(raw) != 160 or len(adjusted) != 160:
        raise ValueError("Expected exactly 160 rows in each final research CSV")

    raw_by_model = defaultdict(list)
    for row in raw:
        raw_by_model[row["model"]].append(row)

    adjusted_by_model = defaultdict(list)
    for row in adjusted:
        adjusted_by_model[row["model"]].append(row)

    print_header("BB84-QGAN FACULTY DEMO — RECORDED RESEARCH RESULTS")
    print("Source: 160 previously completed simulations (NOT a live run)")
    print("Design: 8 channel conditions x 10 trials x 2 policy generators")
    print("Information: simulated Eve basis-conditioned mutual information")

    for name in MODELS:
        rows, fixed = raw_by_model[name], adjusted_by_model[name]
        if len(rows) != 80 or len(fixed) != 80:
            raise ValueError(f"Expected 80 runs for {name}")
        qber = mean(float(r["test_qber"]) for r in rows)
        empirical = mean(float(r["eve_info_gain"]) for r in rows)
        corrected = mean(float(r["bias_adjusted_cmi"]) for r in fixed)
        feasible = sum(flag(r["statistically_feasible"]) for r in rows)
        print(f"\n{name}")
        print(f"  Raw Eve CMI          : {empirical:.6f} bits/sifted bit")
        print(f"  Bias-adjusted CMI    : {corrected:.6f} bits/sifted bit")
        print(f"  Mean test QBER       : {qber:.2%}")
        print(f"  Wilson feasible runs : {feasible}/80")

    c = mean(float(r["bias_adjusted_cmi"]) for r in adjusted_by_model[CLASSICAL])
    q = mean(float(r["bias_adjusted_cmi"]) for r in adjusted_by_model[QUANTUM])
    print(f"\nBias-adjusted QGAN - CGAN difference: {q - c:.6f} bits/sifted bit")
    print(f"Relative difference: {(q / c - 1):+.1%}")

    by_condition = [r for r in raw if r["condition_id"] == condition]
    if len(by_condition) != 20:
        raise ValueError(f"Expected 20 records for {condition}, got {len(by_condition)}")

    print_header(f"EXAMPLE CONDITION — {condition} (10 RECORDED TRIALS PER MODEL)")
    for name in MODELS:
        rows = [r for r in by_condition if r["model"] == name]
        print(f"{name:20} | Eve CMI={mean(float(r['eve_info_gain']) for r in rows):.6f} "
              f"| QBER={mean(float(r['test_qber']) for r in rows):.2%} "
              f"| feasible={sum(flag(r['statistically_feasible']) for r in rows)}/10")
    print("\nCaution: QGAN had higher Eve information but also higher QBER overall.")
    print("This is a simulated, exploratory comparison, not quantum hardware advantage.")
    print("To run the simulator and frozen checkpoints, use: python demo.py --live")


def show_live(condition: str, trial: int, signals: int) -> None:
    # Imported only for live mode: saved mode works without any ML packages.
    import numpy as np
    import torch
    from src.cgan.models import ConditionalGenerator
    from experiments.evaluate_classical_vs_qgan_v5_reference import add_wilson_decoder
    from experiments.evaluate_qgan_v5_vs_v4_reference import load_generator
    from experiments.evaluate_heldout_controlled_reference import evaluate_once

    plan_path = RESULTS / "final_bb84_evaluation_plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(plan_path)
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    conditions = plan["conditions"]
    match = [(i, c) for i, c in enumerate(conditions) if c["condition_id"] == condition]
    if len(match) != 1:
        raise ValueError(f"Condition {condition} not found in the saved evaluation plan")
    index, environment = match[0]

    classical_path = ROOT / "checkpoints/cgan_v5_matched_run1/cgan_v5_matched_epoch_010.pt"
    quantum_path = ROOT / "checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt"
    for path in (classical_path, quantum_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    torch.set_num_threads(1)
    classical_ckpt = torch.load(classical_path, map_location="cpu", weights_only=True)
    quantum_ckpt = torch.load(quantum_path, map_location="cpu", weights_only=True)
    if classical_ckpt.get("epoch") != 10 or quantum_ckpt.get("epoch") != 8:
        raise RuntimeError("Checkpoint epochs do not match the selected E10/E8 models")

    classical = ConditionalGenerator(latent_dim=16, condition_dim=2)
    classical.load_state_dict(classical_ckpt["generator_state_dict"], strict=True)
    classical.eval()
    hybrid = load_generator(quantum_path)
    hybrid.eval()
    models = {
        CLASSICAL: add_wilson_decoder(classical).eval(),
        QUANTUM: add_wilson_decoder(hybrid).eval(),
    }

    print_header(f"LIVE BB84 SIMULATION — {condition}, TRIAL {trial}")
    print("Loaded frozen CGAN E10 and QGAN V5 E8 from local checkpoints")
    print(f"Signals: {signals} | QBER budget: {environment['q_budget']:.2%} "
          f"| depolarizing p: {environment['p_depol']:.3f}")
    print("Reported information below is raw plug-in CMI, not bias-adjusted.")

    # Reuse FINAL01..08 seed schedule; do not overwrite historical output.
    condition_index = 2101 + index
    seed = 43717 + condition_index * 1000 + trial
    rows = []
    for name, model in models.items():
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        with torch.no_grad():
            result = evaluate_once(name, model, environment, condition_index, trial, signals)
        rows.append((name, result))
        family = result.get("attack_family", "unavailable")
        theta = result.get("attack_theta")
        alpha = result.get("attack_alpha")
        parameter = (f"theta={float(theta):.4f} rad" if theta is not None else
                     f"alpha={float(alpha):.4f}" if alpha is not None else "parameter unavailable")
        print(f"\n{name}\n  Attack: {family} ({parameter})"
              f"\n  Eve information (raw CMI): {float(result['eve_info_gain']):.6f} bits/sifted bit"
              f"\n  Test QBER: {float(result['test_qber']):.2%}"
              f"\n  Wilson QBER upper bound: {float(result['wilson_ucb']):.2%}"
              f"\n  Within budget (Wilson): {'YES' if result['statistically_feasible'] else 'NO'}")
    diff = float(rows[1][1]["eve_info_gain"]) - float(rows[0][1]["eve_info_gain"])
    print(f"\nSingle-run QGAN minus CGAN raw Eve CMI: {diff:+.6f} bits/sifted bit")
    print("Single-run results fluctuate; use --saved for the complete 160-run evidence.")
    print("No checkpoints or research result files were modified.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--saved", action="store_true", help="Show verified 160-run results (default)")
    mode.add_argument("--live", action="store_true", help="Load checkpoints and simulate one paired trial")
    parser.add_argument("--condition", choices=[f"FINAL{i:02d}" for i in range(1, 9)], default="FINAL01")
    parser.add_argument("--trial", type=int, choices=range(1, 11), metavar="1..10", default=1)
    parser.add_argument("--signals", type=int, default=2000)
    args = parser.parse_args()
    if args.signals < 100:
        parser.error("--signals must be at least 100")
    if args.live:
        show_live(args.condition, args.trial, args.signals)
    else:
        show_saved(args.condition)


if __name__ == "__main__":
    main()
