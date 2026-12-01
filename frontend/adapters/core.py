"""Narrow adapters: call production functions; never duplicate their algorithms."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
import re
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "results/defensive_v1/defensive_dataset_v1.jsonl"
MANIFEST = ROOT / "results/defensive_v1/manifest.json"
BASELINES = ROOT / "results/defensive_v1/baseline_results.json"
COMPATIBILITY = ROOT / "results/defensive_assessment_v1/compatibility.json"


def read_json(path: Path) -> Any:
    """Read only fixed repository-owned files; no UI path is accepted."""
    allowed={MANIFEST,BASELINES,COMPATIBILITY}
    if path not in allowed:
        raise ValueError("frontend JSON reader only permits fixed research artifacts")
    value=json.loads(path.read_text(encoding="utf-8"))
    if path==BASELINES:
        raw=path.read_bytes().replace(b"\r\n",b"\n")
        blob=hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
        if blob!="69f2f8ee1d432a821895ff5aeab5d3ac13e940c5":
            raise ValueError("frozen Phase 11 baseline results do not match the recorded Git object")
    if path==COMPATIBILITY and value.get("valid_assessments")!=value.get("dataset_records"):
        raise ValueError("Phase 13 compatibility result counts are inconsistent")
    return value


def defensive_records() -> list[dict[str, Any]]:
    manifest=read_json(MANIFEST)
    raw=DATASET.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=manifest.get("records_sha256"):
        raise ValueError("frozen Phase 11 dataset SHA-256 does not match its manifest")
    records=[json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if len(records)!=manifest.get("quality",{}).get("records"):
        raise ValueError("Phase 11 dataset record count does not match its manifest")
    required={"dataset_version","distribution","ground_truth","observed","partition","provenance","record_id","scenario_group_id","replicate","simulation_seed"}
    if any(not isinstance(row,dict) or set(row)!=required for row in records):
        raise ValueError("Phase 11 dataset contains a record with an unexpected schema")
    return records


def verify_artifacts() -> dict[str, Any]:
    report=(ROOT/"docs/DEVELOPMENT_HISTORY.md").read_text(encoding="utf-8")
    section=report[report.index("The two available checkpoints"):]
    rows=re.findall(r"^\| `([^`]+)` \| `?([0-9A-Fa-f]{64})`? \|$",section,re.M)
    frozen=[]
    for relative,expected in rows:
        path=ROOT/relative
        if not path.is_file(): continue
        actual=hashlib.sha256(path.read_bytes()).hexdigest().upper()
        frozen.append({"path":relative,"matches":actual==expected.upper()})
    manifest=read_json(MANIFEST)
    dataset_hash=hashlib.sha256(DATASET.read_bytes()).hexdigest()
    # Git's autocrlf clean filter canonicalizes repository text to LF before hashing.
    baseline=BASELINES.read_bytes().replace(b"\r\n",b"\n")
    baseline_blob=hashlib.sha1(f"blob {len(baseline)}\0".encode()+baseline).hexdigest()
    baseline_expected="69f2f8ee1d432a821895ff5aeab5d3ac13e940c5"
    return {"frozen_artifacts":frozen,"frozen_expected_count":15,
        "frozen_match_count":sum(item["matches"] for item in frozen),
        "dataset_sha256":dataset_hash,"dataset_matches_manifest":dataset_hash==manifest["records_sha256"],
        "baseline_results_git_blob":baseline_blob,
        "baseline_results_match_start_commit":baseline_blob==baseline_expected}


def finite_key_demo() -> dict[str, Any]:
    from contextlib import redirect_stdout
    from io import StringIO
    from from_scratch.finite_key_education.cli import main
    output = StringIO()
    with redirect_stdout(output):
        code = main(["demo"])
    if code:
        raise RuntimeError("finite-key educational demo failed")
    return json.loads(output.getvalue())


def defensive_assessment(*, transmitted: int, sifted: int, compared: int,
                         errors: int, confidence: float, limit: float | None,
                         x_counts: tuple[int, int] | None = None,
                         z_counts: tuple[int, int] | None = None) -> dict[str, Any]:
    from from_scratch.defensive_assessment.engine import assess_observation
    from from_scratch.defensive_assessment.schema import parse_observation
    raw: dict[str, Any] = {
        "schema_version": "1.0", "transmitted_count": transmitted,
        "sifted_count": sifted, "compared_bits": compared,
        "observed_error_count": errors, "confidence_level": confidence,
        "provenance": "local educational UI input; user supplied",
        "mode": "observation",
    }
    if limit is not None:
        raw["reliability_limit"] = limit
    if x_counts is not None and z_counts is not None:
        raw["basis_counts"] = {
            "X": {"compared_bits": x_counts[0], "error_count": x_counts[1]},
            "Z": {"compared_bits": z_counts[0], "error_count": z_counts[1]},
        }
    return assess_observation(parse_observation(raw))


def benign_bb84(signals: int, seed: int, noise_name: str,
                noise_strength: float) -> dict[str, Any]:
    from from_scratch.bb84.protocol_simulator import BB84Engine
    from from_scratch.quantum.noise_models import (
        build_amplitude_damping_noise_model, build_depolarizing_noise_model,
        build_phase_damping_noise_model, get_identity_kraus, ManualNoiseProfile,
    )
    if noise_name == "Identity":
        profile = ManualNoiseProfile("identity", {}, tuple(get_identity_kraus()), 0.0, 0.0, 0.0)
    elif noise_name == "Depolarizing":
        profile = build_depolarizing_noise_model(noise_strength)
    elif noise_name == "Amplitude damping":
        profile = build_amplitude_damping_noise_model(noise_strength)
    else:
        profile = build_phase_damping_noise_model(noise_strength)
    result = BB84Engine(seed=seed).simulate(signals, noise=profile)
    return {
        "num_signals": result.num_signals,
        "sifted_key_length": result.sifted_key_length,
        "sifting_efficiency": result.sifting_efficiency,
        "qber": result.qber, "error_count": result.error_count,
        "qber_z": result.qber_z, "error_count_z": result.error_count_z,
        "sifted_count_z": result.sifted_count_z,
        "qber_x": result.qber_x, "error_count_x": result.error_count_x,
        "sifted_count_x": result.sifted_count_x,
        "alice_bits": result.alice_bits.tolist(), "alice_bases": result.alice_bases.tolist(),
        "bob_bases": result.bob_bases.tolist(), "bob_bits": result.bob_measured_bits.tolist(),
        "sifted_indices": result.sifted_indices.tolist(),
        "noise_type": result.noise_type,
    }


def fixed_models() -> dict[str, Any]:
    """Deterministic, fresh synthetic forward passes; no training or checkpoints."""
    from from_scratch.models.classical_conditional_generator import ConditionalGenerator
    from from_scratch.models.conditional_discriminator import ConditionalDiscriminator
    from from_scratch.models.hybrid_quantum_generator import ConditionalQuantumGenerator
    z = np.linspace(-0.75, 0.75, 16, dtype=np.float64)[None, :]
    c = np.array([[0.08, 0.02]], dtype=np.float64)
    cgan = ConditionalGenerator(seed=41, dtype=np.float64).eval()
    c_out, c_trace = cgan.forward(z, c, return_intermediates=True)
    qgan = ConditionalQuantumGenerator(seed=42, dtype=np.float64).eval()
    q_out, q_trace = qgan.forward(z, c, return_intermediates=True, return_trace=True)
    disc = ConditionalDiscriminator(seed=43, dtype=np.float64).eval()
    c_logit, c_disc_trace = disc.forward(c_out["masked_policy"], c,
                                           return_intermediates=True)
    q_logit, q_disc_trace = disc.forward(q_out["masked_policy"], c,
                                           return_intermediates=True)
    return {
        "cgan": {"model": cgan, "output": c_out, "trace": c_trace},
        "qgan": {"model": qgan, "output": q_out, "trace": q_trace},
        "discriminator": {"model": disc, "cgan_logit": c_logit,
                          "qgan_logit": q_logit, "trace": c_disc_trace},
        "input_z": z, "condition": c,
    }


def training_example() -> dict[str, Any]:
    """Run the small disposable fixed synthetic step from Phase 7's demo."""
    from from_scratch.models.classical_conditional_generator import ConditionalGenerator
    from from_scratch.models.conditional_discriminator import ConditionalDiscriminator
    from from_scratch.models.hybrid_quantum_generator import ConditionalQuantumGenerator
    from from_scratch.training.adam_optimizer import AdamOptimizer
    from from_scratch.training.synthetic_training_step import direct_parameters, controlled_v5_step
    rng = np.random.default_rng(2026)
    real = rng.uniform(.05, .95, (2, 5))
    condition = np.array([[.08, .02], [.09, .025]], dtype=np.float64)
    latent = rng.normal(size=(2, 3))
    target = np.array([[.05], [.06]], dtype=np.float64)
    generator = ConditionalGenerator(latent_dim=3, condition_dim=2,
        hidden_dims=(5, 4), dropout=0, dtype=np.float64, seed=11)
    discriminator = ConditionalDiscriminator(policy_dim=5, condition_dim=2,
        hidden_dims=(5, 3), dropout=0, dtype=np.float64, seed=17)
    optimizer_g = AdamOptimizer(direct_parameters(generator, "generator"), lr=2e-4)
    optimizer_d = AdamOptimizer(direct_parameters(discriminator, "discriminator"), lr=2e-4)
    gp = direct_parameters(generator, "generator")
    before = {key: value.copy() for key, value in gp.items()}
    result = controlled_v5_step(generator, discriminator, optimizer_g, optimizer_d,
        real, condition, latent, qber_target=target,
        uniform=np.array([[.2, .7], [.8, .3]]), max_grad_norm=1.0)
    changed = [key for key, value in gp.items()
               if not np.array_equal(before[key], value)]
    name = changed[0] if changed else next(iter(generator.parameters))
    return {
        "result": result,
        "parameter_name": name,
        "parameter_before": float(before[name].reshape(-1)[0]),
        "parameter_after": float(gp[name].reshape(-1)[0]),
        "adam": optimizer_g.state_dict(),
    }
