# BB84-QGAN — Quantum Communication Research Laboratory

Local Streamlit teaching and research-evidence interface. It calls the existing `from_scratch` NumPy functions through narrow adapters; it does not reimplement the quantum, statistical, QGAN, defensive-assessment, or finite-key algorithms. It is not a QKD device interface and does not produce a secure key.

## Run

From the repository root with Python and NumPy installed:

```powershell
python -m pip install -r frontend/requirements.txt
Set-Location frontend
python -m streamlit run app.py --server.address 127.0.0.1
```

The application reads fixed, repository-owned JSON/JSONL records and reports. It accepts only numeric educational form values, does not allow paths or shell commands, sends no user input over a network, does not load checkpoints, and never runs original research training. The manual optimizer page executes one disposable two-row synthetic update using Phase 7 functions. The documented command binds to loopback; it is not exposed on a LAN interface.

## Architecture

`app.py` defines grouped Streamlit navigation. `pages/` contains presentation only; `adapters/core.py` provides fixed-path read-only artifact loaders and validates interactive observations through the Phase 13 schema before calling the Phase 13 engine. The finite-key page invokes the documented Phase 14 CLI demo and reads its JSON output. Mathematical core dependencies remain Python plus NumPy; Streamlit and Matplotlib are isolated here. Streamlit-native charts avoid an unnecessary plotting dependency.

The original evidence and result files are never written. Results shown as recorded artifacts carry their source path and run metadata. Recorded test totals are explicitly identified as prior verification rather than a test run made by launching the frontend. Browser-level visual acceptance remains a separate check; desktop/small viewport behavior relies on Streamlit's responsive layout.

See the consolidated [project architecture](../docs/PROJECT_ARCHITECTURE.md), [validation and compliance reference](../docs/VALIDATION_AND_COMPLIANCE.md), and [research limitations](../docs/RESEARCH_AND_REPRODUCIBILITY.md) for page mappings, integrity behavior, test evidence, and scope.

## Frontend checks

From the repository root:

```powershell
python -m unittest frontend.tests.test_frontend_adapters -v
python -m unittest frontend.tests.test_app_smoke -v
```

These checks validate the fixed artifact adapters and use Streamlit AppTest for startup, navigation, rendering and selected page actions. They are not browser screenshot or viewport tests.
