# Phase 10 report: research gaps and reproducibility

Audit date: 2026-11-30

## Outcome

Phase 9 is present at commit 4a70b6010f62f9726bc8b86714b782f8e3d4a345. Its worktree was clean at the start of this phase. This work is isolated on branch research-enhancement-v2 in a separate worktree at C:\Users\lenovo\AppData\Local\Temp\BB84_QGAN_research-enhancement-v2. The completed from-scratch branch was not changed.

The Phase 10 work is an evidence review and proposal. It changes no source, paper, trained checkpoint, dataset, or saved experimental result. It adds the twelve documents listed below. No training, new simulation result generation, attack-policy optimization, or test suite run was performed.

## Verified repository facts

- The original README describes the project as a simulated study of conditional GAN policy optimization in BB84 and identifies the manuscript as in preparation. No manuscript PDF, DOCX, TeX source, or bibliography file is present in the checked repository, so its claims cannot be reviewed line by line.
- The source implements a 16-latent plus 2-condition classical generator with two 128-wide blocks and three output heads; its generator has 20,101 trainable parameters. The hybrid generator has separate classical encoders, a two-qubit statevector circuit, two variational layers, 14 logical gate operations, four analytic probabilities, and a 437-parameter readout-backed model. The discriminator maps seven inputs through 128 and 64 hidden units to one logit with spectral normalization.
- The saved comparison uses eight conditions, ten trials per condition, and 2,000 transmitted pulses per trial. The JSON records 80 trials per model. The cGAN E10 has mean empirical Eve information 0.0444647 and mean QBER 0.031588, with 80/80 trials marked feasible. The QGAN V5 E8 has mean empirical Eve information 0.0668932 and mean QBER 0.040189, with 78/80 trials marked feasible. These are results for the stated simulated setting; they are not defensive-security or quantum-advantage evidence.
- The paired JSON reports a mean QGAN-minus-cGAN information difference of 0.0224285, a condition-level bootstrap 95% interval of [0.0126174, 0.0348264], and sign-flip p=0.0078125 over eight condition-level differences. The separate permutation analysis calls its bias adjustment exploratory and explicitly says it is not an unbiased information estimator.
- The five-model ablation is small and not fully controlled: four conditions, ten trials each, and mixed checkpoints/training protocols. Its no-entanglement model is nearly tied with the entangled V5 result on that exploratory set, and it starts from an entangled V4 warm start. This does not establish that entanglement is unnecessary in general; it does mean the current evidence does not show it is necessary here.
- Read-only SHA-256 verification matched all 15 checkpoint/result artifacts listed in the Phase 1 manifest. The paper is not among those artifacts.

## Principal research gaps

1. No independent physical QKD or external-site dataset is present.
2. Dataset versions are not independent: all 1,152 v1 sample IDs recur in v2. They must not be pooled or presented as two replications.
3. Existing evaluation is narrow and condition-level: eight paired conditions, one primary checkpoint per architecture, and one training seed in the matched training scripts.
4. The QGAN is an exact, two-qubit, classically simulated circuit. It was not run on quantum hardware and its inference is slower in the stored CPU benchmark.
5. Existing Wilson feasibility is not a finite-key security proof. The repository does not implement error correction, its leakage accounting, privacy amplification, or a composable key-length bound.
6. The completed Phase 9 review establishes mathematical and implementation parity on stated fixtures; complete historical training-lineage reconstruction and independent research-performance reproduction remain unestablished.

## Evidence boundary

| Statement | Status |
|---|---|
| The source-specific formulas and manual implementation match reference calculations on documented fixtures | Verified in Phase 9 reports and tests |
| Available cGAN E10 and physical QGAN E8 forward paths have checkpoint-backed parity with their framework references | Verified for documented batches and tolerances |
| Manual gradients and optimizer updates match references on controlled fixtures | Verified for supported paths |
| The original historical training run can be resumed exactly from available checkpoints | Not established |
| The QGAN has an advantage over classical learning or hardware | Not established |
| The current simulated QBER feasibility label means a key is cryptographically secure | False; no finite-key proof or key distillation is implemented |
| An independent defensive monitor or dashboard exists | Proposed only in these documents |

## Documents created

- RESEARCH_GAP_ANALYSIS.md
- SCIENTIFIC_NOVELTY_ASSESSMENT.md
- REPRODUCIBILITY_AUDIT.md
- DATASET_QUALITY_AUDIT.md
- EXISTING_ARCHITECTURE_ASSESSMENT.md
- LITERATURE_REVIEW.md
- DEFENSIVE_SECURITY_PROPOSAL.md
- FINITE_KEY_ANALYSIS_PROPOSAL.md
- PROPOSED_SYSTEM_ARCHITECTURE.md
- FRONTEND_ARCHITECTURE_PROPOSAL.md
- RESEARCH_ENHANCEMENT_ROADMAP.md

## Completion decision

Phase 10 is complete as a read-only research audit and planning phase. The documents separate observed facts, interpretations, and proposals. No new empirical claim has been made. The manuscript gap and reproducibility limits are explicit. Stop here; Phase 11 requires separate authorization.