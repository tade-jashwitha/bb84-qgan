"""Prospective follow-up: five frozen QGAN/CGAN models on new channel settings.

Copy to experiments/evaluate_qgan_five_model_new_conditions.py.
Run: venv\\Scripts\\python.exe -m experiments.evaluate_qgan_five_model_new_conditions --dry-run

This is a new-condition follow-up chosen AFTER earlier exploratory experiments;
it is not a blinded independent test or proof of quantum advantage.
Historical results and checkpoints are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch


from experiments.evaluate_heldout_controlled_reference import evaluate_once

from experiments.evaluate_qgan_five_model_ablation import (
    CHECKPOINTS,
    model_from_checkpoint,
    sha256,
)

from src.dataset.generator import generate_environmental_condition


def load_models():
    """Load all five frozen models."""
    models = {
        name: model_from_checkpoint(name)
        for name in CHECKPOINTS
    }
    return models

from src.dataset.generator import generate_environmental_condition

DATASET = Path('results/full_training_dataset_v2.json')
PRIOR = Path('results/qgan_5model_ablation_4c_10t_2000s.json')

# Freeze these specifications BEFORE running the experiment. The p/budget
# pairs differ from all 48 original dataset conditions and MATCH01--04.
SPECS = (
    ('NEW01', 0.015, 0.065, 67101),
    ('NEW02', 0.035, 0.085, 67102),
    ('NEW03', 0.055, 0.075, 67103),
    ('NEW04', 0.065, 0.095, 67104),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_and_build_conditions(count):
    for path in (DATASET, PRIOR, *CHECKPOINTS.values()):
        if not path.is_file():
            raise FileNotFoundError(f'Missing prerequisite: {path}')
    dataset = json.loads(DATASET.read_text(encoding='utf-8'))
    prior = json.loads(PRIOR.read_text(encoding='utf-8'))
    if len(prior.get('rows', [])) != 200 or len(prior.get('conditions', [])) != 4:
        raise ValueError('Expected the completed 200-row prior five-model evaluation')
    for name, path in CHECKPOINTS.items():
        actual = sha256(path)
        expected = prior['checkpoint_sha256'][name]
        if actual.lower() != expected.lower():
            raise ValueError(f'Frozen checkpoint changed: {name}')
    previous = set()
    for row in dataset['records']:
        c = row['condition']
        previous.add((round(float(c['p_depol']), 8), round(float(c['q_budget']), 8)))
    for c in prior['conditions']:
        previous.add((round(float(c['p_depol']), 8), round(float(c['q_budget']), 8)))
    conditions = []
    for condition_id, p_depol, budget, cal_seed in SPECS[:count]:
        if (round(p_depol, 8), round(budget, 8)) in previous:
            raise ValueError(f'Condition already evaluated/trained on: {condition_id}')
        env = generate_environmental_condition(
            condition_id=condition_id, p_depol=p_depol, q_budget=budget,
            n_calib=1000, seed_calib=cal_seed, partition='test',
        )
        conditions.append({
            'condition_id': env.condition_id, 'p_depol': float(env.p_depol),
            'q_budget': float(env.q_budget),
            'gamma_noise_hat': float(env.gamma_noise_hat),
            'n_calib': int(env.n_calib), 'k_calib': int(env.k_calib),
            'seed_calib': int(env.seed_calib),
        })
    return prior, conditions


def summarize(rows):
    n = len(rows)
    return {
        'trials': n,
        'mean_empirical_eve_cmi': sum(r['empirical_eve_cmi'] for r in rows)/n,
        'feasibility_adjusted_empirical_cmi': sum(
            r['empirical_eve_cmi'] if r['statistically_feasible'] else 0.0
            for r in rows)/n,
        'mean_test_qber': sum(r['test_qber'] for r in rows)/n,
        'wilson_feasible_count': sum(int(r['statistically_feasible']) for r in rows),
        'abort_count': sum(int(r['protocol_abort']) for r in rows),
        'attack_families': {a: sum(r['attack_family'] == a for r in rows)
                            for a in sorted({r['attack_family'] for r in rows})},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--conditions', type=int, default=1)
    parser.add_argument('--trials', type=int, default=1)
    parser.add_argument('--signals', type=int, default=2000)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not (1 <= args.conditions <= len(SPECS) and args.trials >= 1
            and args.signals >= 50):
        parser.error('Expected 1-4 conditions, positive trials and at least 50 signals')

    prior, conditions = verify_and_build_conditions(args.conditions)
    print('New channel conditions (not among original dataset/MATCH pairs):')
    for c in conditions:
        print(' ', c)
    print('Frozen checkpoints verified against prior 200-run evaluation')
    models = load_models()
    print('All five models loaded:', list(models))
    if args.dry_run:
        print('DRY RUN PASSED: no BB84 simulations or result files written')
        return

    stem = f'qgan_5model_new_conditions_{args.conditions}c_{args.trials}t_{args.signals}s'
    out_json = Path('results') / f'{stem}.json'
    out_csv = Path('results') / f'{stem}.csv'
    if out_json.exists() or out_csv.exists():
        raise FileExistsError(f'Outputs already exist: {out_json} or {out_csv}')
    rows = []
    for i, env in enumerate(conditions):
        condition_index = 2700 + i  # new simulation and latent seed block
        for trial in range(1, args.trials + 1):
            seed = 60717 + condition_index * 1000 + trial
            for name, model in models.items():
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                with torch.no_grad():
                    row = dict(evaluate_once(name, model, env, condition_index,
                                             trial, args.signals))
                row.update({
                    'model': name, 'condition_id': env['condition_id'],
                    'trial': trial, 'setup_seed': seed,
                    'latent_seed': 5000 + condition_index * 1000 + trial,
                    'seed_simulator': 1000 + condition_index * 1000 + trial,
                    'empirical_eve_cmi': float(row['eve_info_gain']),
                    'checkpoint_sha256': prior['checkpoint_sha256'][name],
                })
                for key in ('empirical_eve_cmi', 'test_qber', 'wilson_ucb',
                            'physical_information_reference'):
                    if not math.isfinite(float(row[key])):
                        raise ValueError(f'Nonfinite {key}: {name} {env["condition_id"]}')
                rows.append(row)
                print(f'{env["condition_id"]} T{trial:02d} {name} '
                      f'I={row["empirical_eve_cmi"]:.5f} QBER={row["test_qber"]:.2%} '
                      f'Wilson={"PASS" if row["statistically_feasible"] else "FAIL"}',
                      flush=True)
    expected_n = len(models) * args.conditions * args.trials
    if len(rows) != expected_n:
        raise AssertionError(f'Expected {expected_n} records, got {len(rows)}')
    by_model = {name: summarize([r for r in rows if r['model'] == name])
                for name in models}
    payload = {
        'experiment': 'Prospective new-channel follow-up for five frozen models',
        'limitations': 'Conditions chosen after exploratory MATCH/ablation results. Not a blinded independent test. Same decoder and differing training protocols retained.',
        'conditions': conditions, 'signals_per_trial': args.signals,
        'trials_per_condition': args.trials,
        'source_dataset_sha256': sha256_file(DATASET),
        'source_ablation_sha256': sha256_file(PRIOR),
        'checkpoint_paths': {name: str(path) for name, path in CHECKPOINTS.items()},
        'checkpoint_sha256': prior['checkpoint_sha256'],
        'summary': by_model, 'rows': rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2)
    with out_csv.open('x', encoding='utf-8', newline='') as stream:
        keys = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print('\nFINAL SUMMARY')
    for name, result in by_model.items():
        print(name, json.dumps(result, indent=2))
    print('SAVED:', out_json, 'and', out_csv)


if __name__ == '__main__':
    main()
