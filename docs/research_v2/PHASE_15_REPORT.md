# Phase 15 — Interactive Research Laboratory Frontend

## Outcome

Added `frontend/`, a local Streamlit application named **BB84-QGAN — Quantum Communication Research Laboratory**. Its interface is a teaching tool and evidence browser; it does not connect to hardware, transmit user input, accept paths/commands, read checkpoints, run original research training, or make security decisions. The original NumPy package remains independent of Streamlit and plotting libraries.

The Phase 15 prompt attachment ended mid-sentence at the instruction “Do not claim visual verification if browser checks”. Its remaining text, if any, was not available. The implementation completes all visible requirements and reports validation according to the checks actually performed.

## Architecture and design

- `frontend/app.py` defines grouped multipage Streamlit navigation.
- `frontend/pages/` holds the 11 educational and research-evidence pages.
- `frontend/adapters/core.py` provides fixed repository-owned read-only artifact access and thin calls to the existing BB84, model, Phase 13, and Phase 14 implementations.
- `frontend/components/` holds shared styles/presentation helpers and source-derived responsive architecture diagrams.
- `frontend/tests/` exercises adapters, artifact boundaries, app startup, navigation, page rendering and interactive controls.
- `frontend/requirements.txt` contains Streamlit and Matplotlib only; the verified local environment used Streamlit 1.65.0 and Matplotlib 3.11.2. It does not change mathematical-core dependencies. Built-in Streamlit charts are used; Plotly is not required.
- `frontend/.streamlit/config.toml` sets the dark teal/indigo palette. Streamlit’s responsive columns, containers and tables provide narrow-screen reflow. This was not tested in an actual browser or at physical desktop/mobile viewport sizes.

Run locally from the repository root:

```powershell
python -m pip install -r frontend/requirements.txt
Set-Location frontend
python -m streamlit run app.py --server.address 127.0.0.1
```

The real Streamlit server was started using this loopback bind; `/_stcore/health` and `/` returned HTTP 200. No client browser was used.

The app derives the current source commit using the project-owned `read_git_commit` helper. Recorded regression counts are labeled as recorded; loading the UI does not execute the whole suite.

## Page inventory

1. **Research overview:** objective, architecture flow, Phase 11 counts, prior regression report, live read-only hashes, source commit, and limitations.
2. **Gates, states & entanglement:** actual I/X/Y/Z/H/RX/RY/RZ/CNOT matrices and statevector functions, adjustable phase/rotation examples, amplitudes, Born probabilities, density matrices, a Bell state, mixed state, partial trace, reduced-state Bloch sphere, and probability normalization.
3. **Noise & BB84:** seeded benign Alice/Bob communication through `BB84Engine`; ordinary identity/depolarizing/amplitude/phase noise; Kraus explorer for those plus thermal and combined maps; populations, coherences, output matrix, trace, and completeness checks.
4. **Statistical mathematics:** source Wilson calculation, direct QBER and descriptive standard error, binary entropy, editable joint-table mutual information, project plug-in conditional mutual information on fixed toy labels, and fixed synthetic Student-t/Wilcoxon examples.
5. **GAN, QGAN & discriminator:** fresh deterministic synthetic forward calls through actual NumPy model classes; instantiated widths and parameter counts; source-returned QGAN operation list, angles, four analytic probabilities and trace statevectors; discriminator logit and sigmoid interpretation.
6. **Manual training mathematics:** fixed two-row synthetic values passed to existing Phase 7 `controlled_v5_step`, BCE/MSE functions and parameter-shift implementation; gradient clipping and Adam moment examples; no research checkpoint/model is loaded or trained.
7. **Defensive dataset & baselines:** actual JSONL records, manifest, baseline result file, partitions, channel/sample-size/QBER/interval-width summaries, quality audit, test and held-out metrics, per-seed MLP results and available bootstrap intervals.
8. **Communication assessment:** validated count-only form is parsed with Phase 13 `parse_observation` and assessed by `assess_observation`; interval, QBER, sifting efficiency, optional basis details, user-supplied limit, missing data and security boundaries are displayed.
9. **Finite-key theorem demo:** executes the Phase 14 fixed demo through its documented CLI and reads the report; shows TLGR S3/S4 components, selected allocation and current evidence gaps. It does not feed Phase 13 values to the evaluator.
10. **Validation & reproducibility:** parity source excerpt, Phase 13 compatibility record, regression counts, and live verification of frozen and Phase 11 artifacts.
11. **Study guide & viva:** undergraduate-oriented formula overview, linked verified references, faculty walkthrough and questions.

## Data and security boundaries

Baseline metric rows and supporting intervals come directly from `results/defensive_v1/baseline_results.json`. The displayed 0.00605 direct-QBER test MAE and 0.04297 three-seed MLP mean are rendered from that source file; the UI preserves that the direct estimator performed best for this task. Dataset rows come from the frozen Phase 11 JSONL. The adapter exposes no user-selected filesystem path, and reads only fixed project-owned paths. Phase 13 status, null behavior and limitations are preserved. Phase 14 always retains `certified=false` and `expert_review_status=not_performed`.

Architecture diagrams use HTML-escaped layer labels derived from instantiated model shapes. No data-driven metrics are fabricated. The 3D Bloch sphere uses Matplotlib only for visualization; state evolution comes from the project quantum functions. Streamlit charts provide native interactive plots where possible.

## Tests and verification

- `python -m unittest frontend.tests.test_frontend_adapters -v`: **6 passed**. Covers read-only dataset/results, 15/15 frozen hashes, Phase 11 manifest and baseline blob integrity, Phase 13/14 integration boundaries, seeded benign BB84, model parameter counts, 14 source-derived QGAN operations, disposable synthetic optimizer update, dependency separation and fixed-path rejection.
- `python -m unittest frontend.tests.test_app_smoke -v`: **2 passed**. Streamlit AppTest exercised app startup, all 11 page navigations/renderings, BB84 simulation button, finite-key demo button, and assessment form submission.
- Final regression rerun: original checkout **217 passed**; preserved Phase 9 worktree **139 passed**; Phase 11 focused **10 passed**; Phase 13 focused **19 passed**; Phase 14 focused **7 passed**. Together with the two Phase 15 frontend test modules, that is **400 separately reported passing tests**; focused Phase suites were not double-counted inside the broad runs.
- No real browser automation or screenshot review was available. Streamlit AppTest is a functional render/navigation smoke test, not visual QA. Desktop/mobile viewport appearance remains unverified.

The local artifact verifier matches 15/15 frozen Phase 1 checkpoint/result SHA-256 values, matches the Phase 11 dataset SHA-256 to its manifest, and matches the Phase 11 baseline result Git blob ID to the Phase 14 starting commit. The original main checkout retains its same five tracked edits and one untracked user script; the preserved Phase 9 worktree remains clean. All artifact verification is read-only.

## Remaining limits

The UI does not upgrade simulator or learned-model output to QKD security. It contains no real device interface, privacy amplification, reconciliation, or authentication implementation. The finite-key theorem remains conditional and inapplicable to the current evidence. Fixed synthetic model forward values are not checkpoint-backed research results. Responsive rendering follows Streamlit primitives but needs human browser review at target desktop and mobile sizes before presentation use.
