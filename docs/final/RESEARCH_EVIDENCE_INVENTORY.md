# Research evidence inventory

| Evidence class | What is supported | Source and configuration | Limit |
|---|---|---|---|
| Mathematical implementation correctness | Tested gates, states, channels, statistics, network operations, loss/gradient/optimizer paths in stated domains | Phase 9 `VALIDATION_RESULTS.md`, 139 from-scratch tests | Fixture/source-contract correctness, not arbitrary-domain verification |
| Reference numerical parity | Per-operation errors/tolerances against Torch, PennyLane, Qiskit/Aer and SciPy fixtures | Phase 9 validation table, dtype and fixture stated per row | Tolerance and implementation-specific; not independent scientific validation |
| Checkpoint-backed forward equivalence | Available cGAN E10 and physical QGAN E8 forward paths on mapped fixed batches | Phase 5/6/9 parity records and frozen checkpoint hashes | Does not establish missing checkpoint lineage or historical training reconstruction |
| Controlled gradients and optimizer | Manual VJPs, supported parameter shifts, BCE/MSE, clipping, Adam updates on fixed fixtures | Phase 7B/9 reports; Adam six-update comparison | Parameter-shift rule limited to supported occurrence pattern; Torch optimizer-state import not validated |
| Synthetic reproducibility | Seeded fixed pipeline exact repeat and new JSON+NPZ model/Adam state round-trip | `python -m from_scratch verify`, Phase 8/9 | Synthetic disposable model, not research training replay |
| Historical generative experiment | Stored cGAN/QGAN trials and ablation as reported in Phase 10 | Frozen CSV/JSON, 8 conditions × 10 trials for primary stored comparison | Simulated, narrow conditions; model/checkpoint lineage gaps; no QML advantage claim |
| Independent defensive benchmark | 360 records, 120 groups, 6 benign categories; test and heldout-condition MAE | Phase11 JSONL and baseline JSON; manifest; generator `phase11.1`; seeds 1729/2603/3911 | Heldout conditions remain within designed simulator support, not external device/site data |
| Conditional finite-key arithmetic | Formula arithmetic for a fixed synthetic input schema | Phase14 evaluator, TLGR 2012 Supp. Note 1 Thm 2 S3/S4 | No protocol transcript, assumption verification, key extraction, or certification |
| Unsupported claims | No proof of QKD security, external operational monitoring, quantum advantage, or physical generalization | Explicit limitations documents | Must remain stated as not established |

## Phase 11 exact score record

Target: simulator-computed expected mean benign-channel QBER; score: mean absolute error in probability units, not percent. Primary test split: 54 records / 18 whole scenario groups. Held-out-condition split: 36 records / 12 whole groups.

| Method | Test MAE | Held-out-condition MAE |
|---|---:|---:|
| Training-mean constant prior | 0.08156 | 0.07453 |
| Direct observed QBER | **0.00605** | **0.00550** |
| Ridge regression | 0.00704 | 0.00604 |
| NumPy MLP (3-seed mean) | 0.04297 | 0.03676 |

The exact source is `results/defensive_v1/baseline_results.json`; it records MAE/RMSE/bias, group bootstrap intervals, seed-specific MLP details, counts and runtime. The direct statistic beats learned baselines. No resplitting or model tuning was done in Phase 16.

## Original generative evidence

The Phase 10 audit describes the stored primary comparison: cGAN E10 mean empirical Eve-information 0.0444647 and QBER 0.031588, 80/80 simulator trials labeled feasible; QGAN V5 E8 mean empirical Eve-information 0.0668932 and QBER 0.040189, 78/80 feasible, across eight conditions and ten trials per condition. The paired condition-level bootstrap interval and sign-flip result appear in Phase 10. These are empirical simulator quantities under that saved protocol; feasibility is not a cryptographic guarantee. The ablation is small and not fully controlled.

## Reproducibility provenance

Dataset SHA-256: `bc87d99433362ae83d2ad8494725b02562ae8be81596f63e465cf67e1aef23b7`; source manifest: `results/defensive_v1/manifest.json`. Frozen-file expected/current matches and baseline Git object are checked by the Phase 15 adapter verifier and reported in Phase 16. Units/configuration and uncertainty are detailed in Phase 11 report and baseline JSON; do not convert MAE fractions into percentages without multiplying by 100 and labeling the unit.
