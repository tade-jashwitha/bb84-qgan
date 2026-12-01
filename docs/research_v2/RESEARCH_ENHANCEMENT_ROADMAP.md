# Research enhancement roadmap

This roadmap is a proposal from the Phase 10 audit. It revises the initial order so the proof-based security work is not postponed behind optional QML complexity. Phase 14 is conditional: if a nontrivial defensive task or adequate data does not exist, do not build a quantum benchmark merely to fill a phase.

## Phase 10 — Research gap and reproducibility audit — complete

- **Objective:** distinguish implemented facts from unsupported claims and define a defensible next question.
- **Justification:** a stable mathematical implementation exists, but historical lineage and independent performance reproduction do not.
- **Prerequisites:** completed Phase 9 commit and read-only access to source, artifacts, reports, and publication records.
- **Deliverables:** the twelve documents in this directory; source-verified architecture, read-only data findings, literature review, finite-key and defensive proposals.
- **Evaluation metrics:** report-level accuracy; 15/15 frozen checkpoint/result hashes; no changed source or research artifacts.
- **Acceptance criteria:** all claims labelled as verified, limited, or proposed; no quantum-advantage or security-proof overclaim.
- **Risks/limits:** manuscript not present; finite-key assumptions and external data remain unresolved.
- **Dependencies:** Phase 9.
- **Relative effort:** Small; completed in this worktree.

## Phase 11 — Independent defensive data and statistical baselines

- **Objective:** specify and acquire a versioned dataset for reliability assessment, independent of the current attack-policy grid.
- **Scientific justification:** current data are simulated, versions overlap, and the held-out split contains only four condition groups.
- **Prerequisites:** an approved defensive threat model, observation schema, data governance/consent, protocol and calibration definitions.
- **Deliverables:** data card, immutable versioned records, group-split manifest, transparent binomial/threshold baseline, and at least one tuned classical baseline.
- **Evaluation metrics:** sample and condition coverage; missingness; calibration error; independent-group performance; sensitivity at fixed false-alarm rate; interval coverage; Brier score and false alarms per duration.
- **Acceptance criteria:** no session/device/configuration crosses splits; tuning never sees the final external split; all records have source/version provenance; claims explicitly state whether data are simulated or physical.
- **Risks/limits:** rare-event prevalence, simulator-to-device shift, calibration drift, and authorization for physical data. A synthetic-only dataset remains synthetic evidence.
- **Dependencies:** Phase 10 and a selected protocol profile.
- **Relative effort:** Medium to Large, depending on access to independent measurements.

## Phase 12 — Published finite-key analysis

- **Objective:** compute a proof-specific finite-key bound for a fully specified BB84 protocol.
- **Scientific justification:** QBER feasibility is not key security; a defensible cryptographic result requires a published theorem and all its terms.
- **Prerequisites:** exact source/detector model, basis probabilities and key basis, raw per-basis counts, parameter-estimation sampling rules, error-correction leakage, authentication and epsilon allocation.
- **Deliverables:** theorem-linked implementation, machine-readable assumptions/security parameters, independent reference cases, fail-closed abort behavior.
- **Evaluation metrics:** agreement with published examples or an independently reviewed implementation; finite-size penalty; bound behavior on zero-error, small-sample, and boundary cases; correctness of epsilon composition.
- **Acceptance criteria:** an expert confirms theorem applicability; every assumption is surfaced; missing data or violated assumptions return not-assessed/abort; no generic formula is substituted for the selected proof.
- **Risks/limits:** the current simulator lacks loss, realistic detectors, a public reconciliation transcript, and privacy amplification. Some finite samples may yield zero key.
- **Dependencies:** protocol specification from Phase 11; can begin independently once the protocol is fixed.
- **Relative effort:** Large.

## Phase 13 — Defensive channel reliability assessment

- **Objective:** provide a conservative monitor for channel reliability and statistical anomalies using authorized observations.
- **Scientific justification:** this is the direct defensive question and can be answered with transparent statistics before QML.
- **Prerequisites:** Phase 11 dataset and baselines; Phase 12 output is required only for any separate key-security panel.
- **Deliverables:** typed assessment API, confidence and data-quality checks, temporal-change baseline if streaming, calibrated status/abstention, audit trail.
- **Evaluation metrics:** sensitivity at declared false-alarm rate; calibration; false alarms per duration; detection delay; OOD/abstention coverage; robustness under shifts.
- **Acceptance criteria:** no “secure” result from QBER alone; unsupported conditions abstain; model never identifies or configures an attack; compare with threshold and classical baselines on untouched groups.
- **Risks/limits:** a statistical anomaly is not proof of eavesdropping; nonstationary channels and adversarial adaptation can break learned calibration.
- **Dependencies:** Phases 11 and 12 for proof-backed integration; statistical-only mode may be developed after Phase 11.
- **Relative effort:** Medium to Large.

## Phase 14 — Conditional quantum-versus-classical defensive benchmark

- **Objective:** test whether a hybrid quantum model adds value on one specific defensive prediction task.
- **Scientific justification:** current two-qubit QGAN evidence does not establish quantum advantage, and simpler classical baselines have not been ruled out for this new task.
- **Prerequisites:** Phase 11 and Phase 13 show a stable, meaningful task that is not solved adequately by the statistical and classical baselines; an untouched independent dataset; a preregistered comparison plan.
- **Deliverables:** matched data/feature access; several training seeds; tuned classical baselines; circuit-free/classical-surrogate ablations; documented simulation/hardware resource accounting.
- **Evaluation metrics:** task-specific generalization and calibrated uncertainty, with paired confidence intervals; parameter count, training budget, runtime, measurement or simulation cost, and hardware noise where applicable.
- **Acceptance criteria:** conclude with advantage, parity, or classical win based on a predeclared criterion; no advantage claim from parameter count or one leaderboard score. If no task survives the gate, cancel this phase and document the no-go.
- **Risks/limits:** small data, classically simulable circuits, test leakage, hyperparameter imbalance, and hardware cost.
- **Dependencies:** Phase 13 and Phase 11.
- **Relative effort:** Large to Extra Large; conditional.

## Phase 15 — Interactive research dashboard

- **Objective:** present simulation, observed reliability, uncertainty, finite-key assumptions, and limitations clearly.
- **Scientific justification:** visualization can improve review and education after the API and outputs are stable.
- **Prerequisites:** stable typed interfaces from Phases 12–13 and immutable artifact behavior.
- **Deliverables:** separate Streamlit demonstration app first; optional React + FastAPI only if multi-user/API needs justify it.
- **Evaluation metrics:** correctness against source calculations; accessible labels; response time; clear abstention and assumption display; usability feedback.
- **Acceptance criteria:** UI imports no dependencies into the NumPy core; no silent training, artifact writes, or attack optimization; every security view reports its proof assumptions or says not assessed.
- **Risks/limits:** visual simplification may overstate confidence; hosted deployment adds authentication and data-protection duties.
- **Dependencies:** stable Phase 13 API and Phase 12 proof contract.
- **Relative effort:** Medium for Streamlit; Large for React + FastAPI.

## Phase 16 — Independent scientific evaluation and manuscript revision

- **Objective:** evaluate the final defensive question on untouched data and prepare an accurate manuscript.
- **Scientific justification:** publication claims should follow the results and their uncertainty, not precede them.
- **Prerequisites:** manuscript supplied by its author; completed protocol, data, proof, baseline, and benchmark decisions; independent review.
- **Deliverables:** reproducible analysis package, artifact manifest, limitations, reviewed manuscript, and publication-ready figures.
- **Evaluation metrics:** preregistered endpoints, independent-site or simulator replication, uncertainty and effect-size reporting, and complete resource accounting.
- **Acceptance criteria:** all claims trace to an artifact and protocol; negative/null results are reported; no quantum advantage/security claim exceeds evidence; independent reviewers can rerun documented analyses.
- **Risks/limits:** the current repository contains no manuscript file, and independent physical data may not be available.
- **Dependencies:** relevant outputs from Phases 11–14; UI is optional.
- **Relative effort:** Extra Large.

## Recommended priority

1. Define the defensive observation schema and independent data before selecting a learner.
2. Establish simple statistical thresholds and calibrated classical baselines.
3. Select and review the finite-key theorem before reporting key security.
4. Build an abstaining defensive monitor from those outputs.
5. Only then decide whether a quantum benchmark answers a real remaining question.
6. Build the dashboard after the result contract stabilizes; revise the manuscript last.