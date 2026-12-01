"""Versioned synthetic benign-channel observations with strict target separation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import numpy as np

from from_scratch.bb84.protocol_simulator import BB84Engine
from from_scratch.quantum.noise_models import (
    build_depolarizing_noise_model, build_amplitude_damping_noise_model,
    build_phase_damping_noise_model, build_thermal_relaxation_noise_model,
    build_combined_noise_model, compute_basis_qber_from_density_matrices,
)
from from_scratch.statistics.confidence_intervals import wilson_interval
from from_scratch.reproducibility import read_git_commit

DATASET_VERSION = "1.0.0"
GENERATOR_VERSION = "phase11.1"
FEATURES = ("transmitted_count", "sifted_count", "error_count", "observed_qber",
            "z_sifted_count", "z_error_count", "z_observed_qber", "z_wilson_lcb",
            "z_wilson_ucb", "x_sifted_count", "x_error_count", "x_observed_qber",
            "x_wilson_lcb", "x_wilson_ucb", "wilson_lcb", "wilson_ucb")
TARGET = "ground_truth_expected_qber"
BASE_SEEDS = (1729, 2603, 3911)


@dataclass(frozen=True)
class Scenario:
    group_id: str
    category: str
    parameters: dict[str, float]
    partition: str
    distribution: str


def _profile(category: str, p: dict[str, float]):
    if category == "ideal":
        return build_depolarizing_noise_model(0.0)
    if category == "depolarizing": return build_depolarizing_noise_model(p["p"])
    if category == "amplitude_damping": return build_amplitude_damping_noise_model(p["gamma"])
    if category == "phase_damping": return build_phase_damping_noise_model(p["lambda"])
    if category == "thermal_relaxation":
        return build_thermal_relaxation_noise_model(p["t1"], p["t2"], p["time"], p["p_excited"])
    return build_combined_noise_model(p["depol_p"], p["amp_gamma"], p["phase_lam"])


def _scenarios():
    """Deterministic group grid with disjoint held-out channel configurations."""
    out = []
    for cat in ("ideal", "depolarizing", "amplitude_damping", "phase_damping", "thermal_relaxation", "combined"):
        for i in range(20):
            split = "train" if i < 12 else "validation" if i < 15 else "test" if i < 18 else "heldout_distribution"
            dist = "in_distribution" if i < 18 else "heldout_channel_conditions"
            j = i - 18 if i >= 18 else i
            u = (j + 1) / (14 if i >= 18 else 13)
            if cat == "ideal": params = {}
            elif cat == "depolarizing": params = {"p": min(.34, .01 + .22*u) if i >= 18 else .01 + .14*u}
            elif cat == "amplitude_damping": params = {"gamma": min(.50, .015 + .35*u) if i >= 18 else .015 + .20*u}
            elif cat == "phase_damping": params = {"lambda": min(.55, .015 + .38*u) if i >= 18 else .015 + .22*u}
            elif cat == "thermal_relaxation":
                params = {"t1": 1.0, "t2": .55 if i < 18 else .40, "time": (.02 + .42*u) if i < 18 else (.55+.28*u), "p_excited": .1}
            else:
                scale = .12 + .45*u if i >= 18 else .04 + .22*u
                params = {"depol_p": min(.3, scale*.45), "amp_gamma": min(.4, scale*.65), "phase_lam": min(.45, scale*.55)}
            out.append(Scenario(f"{cat}-g{i:02d}", cat, params, split, dist))
    return out


def _counts(n, k):
    return {"n": int(n), "k": int(k), "qber": float(k/n) if n else None,
            "wilson_lcb": wilson_interval(int(k), int(n)).lcb if n else None,
            "wilson_ucb": wilson_interval(int(k), int(n)).ucb if n else None}


def record_features(record):
    o = record["observed"]
    return [o[k] for k in FEATURES]


def generate_dataset(*, n_signals=(512, 2048, 4096), seeds=BASE_SEEDS):
    """Generate records; three independent named random streams per record seed."""
    if not n_signals or any(isinstance(n, bool) or int(n) < 16 for n in n_signals):
        raise ValueError("n_signals must contain positive integers >=16")
    records = []
    scenarios = _scenarios()
    for scenario in scenarios:
        profile = _profile(scenario.category, scenario.parameters)
        truth = compute_basis_qber_from_density_matrices(profile.kraus_operators)[0]
        for rep, seed in enumerate(seeds):
            root = np.random.SeedSequence([int(seed), int(hashlib.sha256(scenario.group_id.encode()).hexdigest()[:8], 16), rep])
            _, size_rng, seed_rng = root.spawn(3)
            n = int(n_signals[int(size_rng.generate_state(1)[0] % len(n_signals))])
            simulation_seed = int(seed_rng.generate_state(1)[0])
            result = BB84Engine().simulate(n, noise=profile, seed=simulation_seed)
            z = _counts(result.sifted_count_z, result.error_count_z)
            x = _counts(result.sifted_count_x, result.error_count_x)
            all_stats = _counts(result.sifted_key_length, result.error_count)
            sid = hashlib.sha256(f"{DATASET_VERSION}|{scenario.group_id}|{seed}|{rep}".encode()).hexdigest()[:24]
            observed = {
                "transmitted_count": n, "sifted_count": result.sifted_key_length,
                "error_count": result.error_count, "observed_qber": result.qber,
                "z_sifted_count": z["n"], "z_error_count": z["k"], "z_observed_qber": z["qber"],
                "z_wilson_lcb": z["wilson_lcb"], "z_wilson_ucb": z["wilson_ucb"],
                "x_sifted_count": x["n"], "x_error_count": x["k"], "x_observed_qber": x["qber"],
                "x_wilson_lcb": x["wilson_lcb"], "x_wilson_ucb": x["wilson_ucb"],
                "wilson_lcb": all_stats["wilson_lcb"], "wilson_ucb": all_stats["wilson_ucb"],
            }
            records.append({"record_id": sid, "scenario_group_id": scenario.group_id,
                "dataset_version": DATASET_VERSION, "partition": scenario.partition,
                "distribution": scenario.distribution, "simulation_seed": simulation_seed,
                "replicate": rep, "observed": observed,
                "ground_truth": {"channel_category": scenario.category,
                    "noise_parameters": scenario.parameters,
                    TARGET: float(truth)},
                "provenance": {"simulator": "from_scratch.bb84.BB84Engine", "generator_version": GENERATOR_VERSION,
                    "rng_stream_names": ["scenario_replicate_root", "sample_size_selection", "protocol_seed_then_alice_bob_quantum_eve"],
                    "rng_root_seed": int(seed)}})
    validate_dataset(records)
    return records


def validate_dataset(records):
    ids, full_records, vectors, vector_partitions, vector_counts, group_part = set(), set(), set(), {}, {}, {}
    seed_groups = {}
    groups = {p: set() for p in ("train", "validation", "test", "heldout_distribution")}
    for r in records:
        required = {"record_id", "scenario_group_id", "dataset_version", "partition", "distribution", "simulation_seed", "replicate", "observed", "ground_truth", "provenance"}
        if set(r) != required or r["dataset_version"] != DATASET_VERSION: raise ValueError("schema/version mismatch")
        canonical_record=dict(r); canonical_record.pop("record_id",None)
        canonical=json.dumps(canonical_record,sort_keys=True,separators=(",",":"))
        if canonical in full_records: raise ValueError("exact duplicate record")
        full_records.add(canonical)
        if r["record_id"] in ids: raise ValueError("duplicate record_id")
        ids.add(r["record_id"])
        part, group = r["partition"], r["scenario_group_id"]
        if part not in groups: raise ValueError("invalid partition")
        if not isinstance(group,str) or not group or not isinstance(r["record_id"],str): raise ValueError("invalid identifiers")
        if (part=="heldout_distribution") != (r["distribution"]=="heldout_channel_conditions"):
            raise ValueError("partition/distribution metadata mismatch")
        groups[part].add(group)
        if group in group_part and group_part[group] != part: raise ValueError("partition leakage: scenario group split")
        group_part[group] = part
        if isinstance(r["simulation_seed"],bool) or not isinstance(r["simulation_seed"],int) or not 0 <= r["simulation_seed"] < 2**32:
            raise ValueError("invalid simulation seed")
        if r["simulation_seed"] in seed_groups: raise ValueError("shared simulation seed")
        seed_groups[r["simulation_seed"]] = group
        o = r["observed"]
        if set(o) != set(FEATURES): raise ValueError("observed schema mismatch")
        n, k = o["sifted_count"], o["error_count"]
        if not (isinstance(n, int) and isinstance(k, int) and n > 0 and 0 <= k <= n): raise ValueError("invalid observed counts")
        for basis in ("z", "x"):
            bn,bk=o[f"{basis}_sifted_count"],o[f"{basis}_error_count"]
            if not isinstance(bn,int) or not isinstance(bk,int) or bn < 0 or not 0 <= bk <= bn: raise ValueError("invalid basis counts")
        if o["z_sifted_count"] + o["x_sifted_count"] != n or o["z_error_count"] + o["x_error_count"] != k:
            raise ValueError("basis totals do not reconcile")
        nt=o["transmitted_count"]
        if isinstance(nt,bool) or not isinstance(nt,int) or nt < n or nt < 1: raise ValueError("invalid transmitted count")
        if not math.isclose(o["observed_qber"], k/n, abs_tol=1e-12): raise ValueError("inconsistent QBER")
        for prefix,bn,bk in (("z",o["z_sifted_count"],o["z_error_count"]),("x",o["x_sifted_count"],o["x_error_count"])):
            if bn and not math.isclose(o[f"{prefix}_observed_qber"],bk/bn,abs_tol=1e-12): raise ValueError("inconsistent basis QBER")
            if not bn and o[f"{prefix}_observed_qber"] is not None: raise ValueError("basis rate without samples")
            interval=wilson_interval(bk,bn) if bn else None
            for suffix,expected in (("wilson_lcb",interval.lcb if interval else None),("wilson_ucb",interval.ucb if interval else None)):
                if expected is not None and not math.isclose(o[f"{prefix}_{suffix}"],expected,abs_tol=1e-12): raise ValueError("inconsistent basis interval")
        total_interval=wilson_interval(k,n)
        if not math.isclose(o["wilson_lcb"],total_interval.lcb,abs_tol=1e-12) or not math.isclose(o["wilson_ucb"],total_interval.ucb,abs_tol=1e-12):
            raise ValueError("inconsistent overall interval")
        for key in FEATURES:
            value=o[key]
            if value is None or not math.isfinite(float(value)): raise ValueError("missing or nonfinite feature")
            if key.endswith(("qber", "lcb", "ucb")) and not 0 <= value <= 1: raise ValueError("invalid probability")
        truth=r["ground_truth"].get(TARGET)
        if truth is None or not math.isfinite(float(truth)) or not 0 <= truth <= 1: raise ValueError("invalid ground truth")
        if set(r["ground_truth"]) != {"channel_category", "noise_parameters", TARGET}: raise ValueError("ground truth schema mismatch")
        category=r["ground_truth"]["channel_category"]; params=r["ground_truth"]["noise_parameters"]
        expected_params={"ideal":set(),"depolarizing":{"p"},"amplitude_damping":{"gamma"},
            "phase_damping":{"lambda"},"thermal_relaxation":{"t1","t2","time","p_excited"},
            "combined":{"depol_p","amp_gamma","phase_lam"}}
        if category not in expected_params or set(params)!=expected_params[category]: raise ValueError("inconsistent channel parameter metadata")
        if any(not math.isfinite(float(v)) or not 0 <= float(v) <= 1 for k,v in params.items() if k not in ("t1","t2","time")):
            raise ValueError("invalid noise probability")
        if category=="thermal_relaxation" and (not all(math.isfinite(float(params[k])) for k in ("t1","t2","time")) or params["t1"]<=0 or params["t2"]<=0 or params["time"]<0 or params["t2"]>2*params["t1"]+1e-12):
            raise ValueError("invalid thermal parameters")
        exact_truth=compute_basis_qber_from_density_matrices(_profile(category,params).kraus_operators)[0]
        if not math.isclose(float(truth),float(exact_truth),rel_tol=0.0,abs_tol=1e-12): raise ValueError("ground-truth target does not match channel metadata")
        vector=tuple(o[f] for f in FEATURES)
        vectors.add(vector)
        vector_counts[vector] = vector_counts.get(vector, 0) + 1
        vector_partitions.setdefault(vector, set()).add(part)
    # Normalization is fitted later on training rows only; reject metadata that suggests transforms/features are stored.
    if any("normal" in str(k).lower() or "scaler" in str(k).lower() for r in records for k in r): raise ValueError("normalization metadata leakage")
    if any(any(k in FEATURES for k in r["ground_truth"]) for r in records): raise ValueError("target leakage")
    if not all(groups[p] for p in groups): raise ValueError("empty partition")
    if groups["train"] & groups["validation"] or groups["train"] & groups["test"] or groups["validation"] & groups["test"]: raise ValueError("partition group overlap")
    cross_partition_vectors=sum(1 for parts in vector_partitions.values() if len(parts)>1)
    return {"records": len(records), "unique_ids": len(ids), "unique_features": len(vectors),
            "duplicate_feature_vectors": int(sum(n-1 for n in vector_counts.values() if n>1)),
            "cross_partition_feature_vectors": cross_partition_vectors,
            "unique_simulation_seeds": len(seed_groups), "groups_by_partition": {p: len(v) for p,v in groups.items()}}


def sha256_file(path: Path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()


def save_dataset(records, directory):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    data=directory/"defensive_dataset_v1.jsonl"
    with data.open("w",encoding="utf-8",newline="\n") as f:
        for record in records: f.write(json.dumps(record,sort_keys=True,separators=(",",":"))+"\n")
    root=Path(__file__).resolve().parents[2]
    manifest={"dataset_version":DATASET_VERSION,"generator_version":GENERATOR_VERSION,
        "records_file":data.name,"records_sha256":sha256_file(data),"quality":validate_dataset(records),
        "python_version":platform.python_version(),"numpy_version":np.__version__,
        "platform":platform.platform(),"source_git_commit":read_git_commit(root),
        "generator_sha256":sha256_file(Path(__file__).resolve()),
        "quantum_engine_sha256":sha256_file(root/"from_scratch"/"bb84"/"protocol_simulator.py"),
        "noise_models_sha256":sha256_file(root/"from_scratch"/"quantum"/"noise_models.py"),
        "rng_algorithm":"NumPy PCG64 via SeedSequence.spawn; protocol engine streams Alice, Bob, quantum outcome, Eve",
        "rng_stream_names":["scenario_replicate_root","sample_size_selection","protocol_seed_then_alice_bob_quantum_eve"],
        "feature_names":list(FEATURES),"target":TARGET,"n_signals":sorted(set(r["observed"]["transmitted_count"] for r in records)),
        "base_seeds":sorted(set(r["provenance"]["rng_root_seed"] for r in records)),
        "partition_rule":"deterministic whole scenario groups; first 12 train, next 3 validation, next 3 test, final 2 held-out channel-condition groups per category"}
    manifest["config_sha256"]=hashlib.sha256(json.dumps({"version":DATASET_VERSION,"features":FEATURES,"target":TARGET,
        "scenarios":[asdict(s) for s in _scenarios()],"sample_sizes":manifest["n_signals"],"root_seeds":manifest["base_seeds"]},sort_keys=True).encode()).hexdigest()
    (directory/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return manifest
