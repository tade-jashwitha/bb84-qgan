# Phase 13 — Defensive quantum communication assessment engine

**Branch:** research-enhancement-v2
**Starting commit:** a7b2a9ac0866cc1b090938d7e3aaea76545f6a48
**Worktree:** C:\Users\lenovo\BB84_QGAN_Publication\.research-worktrees\research-enhancement-v2
**Scope:** isolated descriptive assessment API, local JSON CLI, compatibility validation, tests, documentation. No finite-key theorem implementation, frontend, attack tooling, model training, or live communications integration.

## Preparation and preservation

The requested branch and starting commit were verified with a clean worktree. Phase 10, 11, and 12 reports and relevant dataset, baseline, limitation, theorem, and mathematical-guide documents were reviewed. The original main checkout was not modified by implementation.

Before implementation:

- All 15 frozen Phase 1 dataset/checkpoint/result artifacts matched the hashes in docs/from_scratch/PHASE_1_REPORT.md.
- Phase 11’s 360-row JSONL digest matched its manifest: bc87d99433362ae83d2ad8494725b02562ae8be81596f63e465cf67e1aef23b7.
- Phase 11 baseline results were read from their frozen file and remain unchanged.

The Phase 11 finding is preserved: test MAE was 0.08156 for the constant prior, 0.00605 for direct observed QBER, 0.00704 for ridge, and 0.04297 for the NumPy MLP. This module uses direct observed QBER and no learned predictor.

## Implemented architecture

The independent package from_scratch/defensive_assessment contains:

- schema.py: frozen typed records, strict version 1.0 validation, JSON parsing.
- engine.py: direct QBER, sifting efficiency, Wilson uncertainty, optional basis statistics, classification, and machine-readable security limitations.
- cli.py and __main__.py: fixed synthetic demo and local JSON assessment.
- experiments/evaluate_phase13_assessment.py: read-only evaluation against Phase 11; writes only results/defensive_assessment_v1/compatibility.json.

The new package does not import GANs or attack modules and has no device/network integration. It reuses the project’s verified Wilson routine.

## Schema and classification

Mandatory inputs: schema version, transmitted/sifted/compared/error counts, supported confidence level, non-empty provenance, and simulation/observation mode. Optional inputs are exact X/Z basis counts and a finite application reliability limit. Unknown or invalid fields fail validation. Compared counts and errors must not exceed their parent totals; basis totals must exactly reconcile.

Zero compared bits gives null QBER and interval, never a manufactured zero estimate. Positive observations with zero errors give QBER zero and a nonzero upper interval endpoint. Supported confidence values are 0.90, 0.95, 0.99, and 0.999. No reliability threshold is supplied by default. A 30-bit minimum is a documented, configurable descriptive classification floor only.

Statuses use the Wilson interval: insufficient observations below the configured count floor; within limit when the interval upper endpoint is at or below the supplied limit; elevated observed disturbance when the lower endpoint is above it; inconclusive when the interval overlaps it or no limit is supplied. Invalid inputs produce a validation error and no assessment. These statuses are application comparisons, not threat or security decisions.

Basis rates are descriptive. When both bases have data, the Z-minus-X contrast interval uses Bonferroni-adjusted Wilson intervals. It is not automatically a phase-error bound and cannot identify an adversary.

## Mathematics and security boundary

The code computes QBER k/n and sifting efficiency sifted/transmitted. Confidence intervals use the project-owned Wilson score implementation and its normal quantile function. Interval width is upper minus lower; descriptive plug-in standard error is sqrt(q(1-q)/n). Formula-to-code mappings and domains are recorded in DEFENSIVE_ASSESSMENT_MATHEMATICS.md.

Each report explicitly states that this is not finite-key security certification, that current simulator assumptions are not established for the selected theorem, that Wilson intervals are not composable security bounds, that no secure final key length is established, and that expert review remains necessary. Phase 12’s TLGR theorem remains a conditional planning target and is not implemented.

## CLI

    python -m from_scratch.defensive_assessment demo
    python -m from_scratch.defensive_assessment assess path\to\observations.json

The demo emits fixed synthetic within-limit, inconclusive, and insufficient examples. assess accepts one JSON object or an array. JSON output is sorted and stable. Validation errors go to stderr and return exit code 2. Full schema and example are in DEFENSIVE_ASSESSMENT_API.md.

## Phase 11 compatibility evaluation

The evaluator did not read hidden channel parameters or target values for fitting/tuning and did not modify the original benchmark:

- 360 valid assessments; 0 invalid.
- Direct QBER ratio equality: exact on all 360, maximum difference 0.
- Wilson endpoints: exact agreement with Phase 11 stored values, maximum difference 0 (tolerance 1e-12).
- Mean interval widths at transmitted counts 512/2,048/4,096: 0.05487/0.02571/0.01774 over 118/109/133 records.
- Fixed illustrative reliability limit 0.05: 157 within, 60 inconclusive, 143 elevated, 0 insufficient.
- Fixed illustrative reliability limit 0.10: 230 within, 65 inconclusive, 65 elevated, 0 insufficient.
- Runtime: 0.0695 seconds for the assessment pass, about 0.000193 seconds per record, on this environment.

The two limits are only sensitivity examples and were fixed without tuning against dataset outcomes. These synthetic compatibility results do not demonstrate deployment coverage or external generalization. Detailed machine-readable output is results/defensive_assessment_v1/compatibility.json.

## Tests and dependency checks

- Original repository tests: 217 passed, 0 failed.
- Preserved Phase 1–9 from-scratch worktree: 139 passed, 0 failed.
- Phase 11 focused tests: 10 passed, 0 failed, run separately.
- New Phase 13 tests: 19 passed, 0 failed.
- The Phase 13 test AST-scans its production namespace and found no PyTorch, PennyLane, Qiskit, SciPy, or scikit-learn imports. The package uses Python standard-library validation/serialization and project-owned mathematical statistics; no ML model is used.

These suite counts are reported separately; the 10 Phase 11 tests were not counted inside the preserved Phase 9 result.

## Artifact integrity and documentation

After implementation, all 15 frozen original artifact hashes were rechecked and matched. The Phase 11 dataset digest still matches its manifest, and original Phase 11 dataset/results remain unchanged. The original main checkout retains its pre-existing user edits; no Phase 13 source or documentation was written there.

Documentation added:

- PHASE_13_REPORT.md
- DEFENSIVE_ASSESSMENT_ARCHITECTURE.md
- DEFENSIVE_ASSESSMENT_MATHEMATICS.md
- DEFENSIVE_ASSESSMENT_API.md
- DEFENSIVE_ASSESSMENT_VALIDATION.md
- DEFENSIVE_ASSESSMENT_LIMITATIONS.md
- FRONTEND_INTEGRATION_CONTRACT.md

## Limitations and Phase 14 prerequisites

The engine assesses counts from a supplied record under a descriptive binomial model. It does not validate provenance, calibration, stationarity, detector/source behavior, or adversarial protocol adaptivity. It has no reconciliation, authentication, privacy amplification, phase-error proof, finite-key output, or operational key-release role. The Phase 11 data are synthetic and from one simulator.

Before Phase 14, first determine whether a meaningful research question remains after this direct statistical assessment. Any quantum-vs-classical benchmark requires a predeclared task, independent untouched data, matched classical baselines, and evidence that simpler statistics are inadequate. No benchmark should be conducted merely to add model complexity.

## Completion

Phase 13 implementation and required validations are complete. The verified local commit is recorded in the completion message. No push or merge was performed; work stops here.
