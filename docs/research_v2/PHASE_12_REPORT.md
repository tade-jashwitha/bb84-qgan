# Phase 12 — Finite-key security theorem selection and mathematical review

**Branch:** research-enhancement-v2
**Starting commit:** 207ce54f87f95ecf2097ff841489af4de038d8b3
**Scope:** literature review, conditional theorem selection, applicability analysis, and documentation only. No security module, dataset change, retraining, benchmark, push, or merge.

## Repository and preservation checks

At Phase 12 start, the permanent research worktree was on branch research-enhancement-v2 at the Phase 11 commit above, with a clean working tree. The preserved Phase 9 commit is 4a70b6010f62f9726bc8b86714b782f8e3d4a345 in its separate worktree. The original main checkout was left untouched; its previously reported modified CGAN files and untracked complete_hardcoded_pipeline.py remain outside this work.

Phase 10 and Phase 11 reports and associated Phase 11 dataset, baseline, evaluation-protocol, quality, specification, and limitation documentation were reviewed. The dataset and 15 frozen research artifacts were not edited. Phase 11 findings are retained: 360 records across 120 groups, six benign categories, 216/54/54 train/validation/test, 36 held-out-condition records, and 16 features. Test MAE: constant prior 0.08156; direct observed QBER 0.00605; ridge 0.00704; NumPy MLP 0.04297. The direct statistical estimator remains best. The dataset and evaluation protocol were not manipulated to favor a neural result.

## Literature and theorem decision

The primary candidate is Tomamichel, Lim, Gisin, and Renner (2012), “Tight finite-key analysis for quantum cryptography,” Supplementary Note 1, Theorem 2, Eqs. (S3)–(S4). It is selected conditionally for a future ideal, single-photon, mutually unbiased qubit BB84 protocol with authenticated public communication and the paper’s asymmetric basis/sampling, error-correction, verification, and universal2 privacy-amplification steps.

Hayashi and Tsurumaru (2012), “Concise and tight security analysis of the Bennett–Brassard 1984 protocol with finite key lengths,” was reviewed as a serious alternative, including protocol assumptions, phase-error sampling, and exact Proposition 2/Theorem 3. It is not combined with the selected theorem. Tomamichel and Renner (2011) supports the smooth-entropic uncertainty relation; Tomamichel and Leverrier (2017) is an explanatory proof reference only.

The selection is a planning target because its entropy formulation distinguishes sample observations from the complementary-basis phase-error bound and makes finite sampling, leakage, and security budgets explicit. It is not presently implementable against the current protocol. Existing outputs do not satisfy all theorem assumptions or represent general adversarial side information. No security claim or key length is calculated.

## Applicability gaps

The current implementation lacks session-level asymmetric basis selection; explicit accepted X-key and Z-sample records and random sampling rules; detection and abort semantics tied to those records; a public information-reconciliation transcript with a justified leakage bound; universal2 correctness verification; universal2 privacy amplification; authentication protocol and failure budget; and a defined composable session transcript. The idealized channel simulator does not demonstrate that a real source meets ideal single-photon assumptions. Phase 11 is synthetic benign-channel data and cannot serve as an adversarial parameter-estimation sample.

QBER estimates, Wilson intervals, and empirical information measurements remain diagnostics for their stated purposes. They are not a complete QKD proof, smooth min-entropy estimate, or security certificate.

## Quantum benchmark decision

Further quantum benchmarking is deferred. Phase 11 shows the directly observed statistical estimator outperforming learned baselines on the stated split. The existing two-qubit classically simulated QGAN results do not establish quantum advantage. No meaningful unanswered quantum research question was identified to justify additional benchmarking in this phase. No data or evaluation protocol was changed.

## Future implementation plan (not implemented)

1. Specify source assumptions, states, basis probabilities, detection/sifting, sample selection, and abort rules.
2. Produce session-level key/sample counts and errors matching the theorem’s definitions and sampling assumptions.
3. Specify reconciliation, conservatively count public leakage, and define universal2 verification and privacy amplification.
4. Specify classical authentication and separately compose its failure probability and resource cost.
5. Implement only the cited theorem, with domain checks and no mixing of Hayashi–Tsurumaru equations.
6. Obtain independent mathematical review and validate against published examples before any security statement.

## Phase 12 artifacts

- [Finite-key theorem review](FINITE_KEY_THEOREM_REVIEW.md): candidate comparison, selection, assumptions, applicability, bibliography.
- [Finite-key mathematical guide](FINITE_KEY_MATHEMATICAL_GUIDE.md): equation-by-equation explanation for undergraduate readers.
- This report: phase outcome and scope.
