# Complete installation guide

## Supported setup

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

## Integrity and quick check

```powershell
python --version
python -c "import numpy; print(numpy.__version__)"
python -m from_scratch --help
python -m from_scratch demo --seed 2026 --precision float64
python -m unittest frontend.tests.test_frontend_adapters frontend.tests.test_app_smoke -q
```

Reproducible dataset and frozen-file expectations are described in `results/defensive_v1/manifest.json`, `docs/from_scratch/PHASE_1_REPORT.md`, and `docs/research_v2/PHASE_11_REPORT.md`. Do not modify these frozen results while setting up a demonstration.

## Frontend setup

```powershell
python -m pip install -r frontend/requirements.txt
Set-Location frontend
python -m streamlit run app.py --server.address 127.0.0.1
```

The command binds to loopback. Browser review remains a manual presentation prerequisite; the AppTest suite is not screenshot validation. Full original research training may require framework/GPU support and is outside the verified NumPy quick start. No credentials or service tokens are required for the local educational UI.
