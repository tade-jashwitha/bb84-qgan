# Getting Started

This consolidated reference replaces multiple development-era documents. Original local copies are preserved in the organization worktree but are not included as separate public files.


## Complete execution guide

Run commands from the repository root with the virtual environment active. Synthetic demos do not load trained research checkpoints.

| Goal | Command |
|---|---|
| List package commands | `python -m from_scratch --help` |
| Quantum state, gate, noise, benign BB84 | `python -m from_scratch.demo` |
| Wilson/statistics/dataset | `python -m from_scratch.demo_phase4` |
| Classical cGAN forward | `python -m from_scratch classical-demo` |
| Two-qubit hybrid QGAN forward | `python -m from_scratch quantum-demo` |
| Disposable manual optimizer/loss demo | `python -m from_scratch training-demo` |
| Integrated fixed-seed pipeline | `python -m from_scratch demo --seed 2026 --precision float64` |
| Determinism and disposable checkpoint/Adam round-trip | `python -m from_scratch verify` |
| Defensive count-observation examples | `python -m from_scratch.defensive_assessment demo` |
| Conditional finite-key example | `python -m from_scratch.finite_key_education demo` |
| Run full UI locally | `Set-Location frontend; python -m streamlit run app.py --server.address 127.0.0.1` |
| Frontend tests | `python -m unittest frontend.tests.test_frontend_adapters frontend.tests.test_app_smoke -v` |
| Original repository tests | `python -m unittest discover -s tests -p 'test_*.py' -q` |

All generated demo parameters and results are illustrative, not trained-model metrics. `verify` uses a temporary disposable format and cleans it up. The finite-key result is conditional and uncertified. Do not run old research training scripts as part of a faculty demonstration; they are not needed for these commands.


## Complete installation guide

### Supported setup

Use Python 3.11 or a compatible later Python and install the root `requirements.txt` for original research workflows. The from-scratch demonstrations require Python and NumPy. Install frontend-only packages separately from `frontend/requirements.txt` when using Streamlit. Optional reference frameworks listed in project dependencies are not needed to run the NumPy demonstration package.

```powershell
git clone <repository-url>
cd bb84-qgan
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r frontend/requirements.txt
```

If only the mathematical core is required, install NumPy in a fresh virtual environment instead of the full research requirements. Do not install into the system interpreter when a venv is available.

### Integrity and quick check

```powershell
python --version
python -c "import numpy; print(numpy.__version__)"
python -m from_scratch --help
python -m from_scratch demo --seed 2026 --precision float64
python -m unittest frontend.tests.test_frontend_adapters frontend.tests.test_app_smoke -q
```

Reproducible dataset and frozen-file expectations are described in `results/defensive_v1/manifest.json`, `docs/DEVELOPMENT_HISTORY.md`, and `docs/RESEARCH_AND_REPRODUCIBILITY.md`. Do not modify these frozen results while setting up a demonstration.

### Frontend setup

```powershell
python -m pip install -r frontend/requirements.txt
Set-Location frontend
python -m streamlit run app.py --server.address 127.0.0.1
```

The command binds to loopback. Browser review remains a manual presentation prerequisite; the AppTest suite is not screenshot validation. Full original research training may require framework/GPU support and is outside the verified NumPy quick start. No credentials or service tokens are required for the local educational UI.


## BB84-QGAN from-scratch implementation

This directory is the entry point for the framework-independent mathematical implementation and its evidence.

### Start here

1. [User guide](GETTING_STARTED.md) — install/run requirements and the commands.
2. [Final implementation report](PROJECT_ARCHITECTURE.md) — project scope and completion decision.
3. [Final architecture](PROJECT_ARCHITECTURE.md) — model dimensions, actual gate sequence, and data/gradient flow.
4. [Formula-to-code map](MATHEMATICAL_REFERENCE.md) — equations, implementation functions, tests, and references.
5. [Validation results](VALIDATION_AND_COMPLIANCE.md) — numerical parity, statistical comparisons, test counts, environments.
6. [Limitations and reproducibility](RESEARCH_AND_REPRODUCIBILITY.md) — checkpoint lineage and claims the evidence does not establish.
7. [Faculty demonstration guide](FACULTY_GUIDE.md) and [viva questions](FACULTY_GUIDE.md).
8. [Production API inventory](PROJECT_ARCHITECTURE.md) — AST-derived list of production package modules, public functions, and classes.

### Phase reports

[Phase 1](DEVELOPMENT_HISTORY.md) · [Phase 2](DEVELOPMENT_HISTORY.md) · [Phase 3](DEVELOPMENT_HISTORY.md) · [Phase 4](DEVELOPMENT_HISTORY.md) · [Phase 5](DEVELOPMENT_HISTORY.md) · [Phase 6](DEVELOPMENT_HISTORY.md) · [Phase 7A/7B](DEVELOPMENT_HISTORY.md) · [Phase 8](DEVELOPMENT_HISTORY.md) · [Phase 9](DEVELOPMENT_HISTORY.md)

The original research paper and frozen experimental evidence are outside this documentation set and were not edited.


## Phase 8 user guide

Run commands from the repository root with Python 3.11+ and NumPy installed. No project dependency file was changed for Phase 8.

```powershell
python -m from_scratch --help
python -m from_scratch demo --seed 2026
python -m from_scratch demo --seed 2026 --precision float64
python -m from_scratch quantum-demo
python -m from_scratch classical-demo
python -m from_scratch training-demo
python -m from_scratch verify
python -m from_scratch checkpoint-inspect PATH_TO_NUMPY_CHECKPOINT
```

`demo` takes fixed synthetic BB84 bits/bases and performs one controlled disposable V5 update. It only emits a calculated JSON summary; it does not write checkpoints. `verify` runs the integrated demo twice, verifies exact same-seed repeatability and writes a temporary mathematical checkpoint under the system temporary directory, then removes it. The other `*-demo` commands preserve the Phase 4–7 demonstrations. `checkpoint-inspect` accepts only the package's JSON + NPZ checkpoint format.

For programmatic use, construct `PipelineConfig`, optionally replace its nested dataclasses, and call `run_demo(config)`. `pipeline_config_to_dict` / `pipeline_config_from_dict` provide strict JSON-compatible configuration round trips. Configuration accepts `raw` or `identity` condition inputs on the original generator path; other normalization modes remain analysis-only.

The legacy research `.pt` checkpoints are not NumPy checkpoints. Inspect their metadata in read-only mode using `python tools/from_scratch/inspect_reference_checkpoints.py CHECKPOINT_PATH`. That optional tool requires PyTorch and uses `weights_only=True`; it prints a descriptor and does not convert or alter the input.
