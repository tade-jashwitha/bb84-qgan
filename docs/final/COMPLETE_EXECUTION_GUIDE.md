# Complete execution guide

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
