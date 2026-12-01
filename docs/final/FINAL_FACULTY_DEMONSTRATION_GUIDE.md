# Faculty demonstration workflow

## Before the session

Create a Python 3.11+ virtual environment; install root requirements and `frontend/requirements.txt`. Run the integrated demo, `verify`, and the frontend tests once. Start Streamlit on `127.0.0.1` and perform the outstanding manual browser checklist. Avoid running training jobs. Keep the project caveats slide visible.

## 20-minute order

1. **Research question (2 min):** simulated BB84 information/disturbance and whether a hybrid generator can be evaluated reproducibly. Clarify no physical device or advantage claim.
2. **Architecture (2 min):** original framework research, NumPy reimplementation, defensive benchmark, conditional finite-key education, frontend are distinct components.
3. **Quantum mechanics (2 min):** `python -m from_scratch.demo`; point out H/rotations, Born probabilities, density/Kraus trace checks.
4. **BB84 and statistics (2 min):** show benign seeded run and Wilson interval. Explain QBER is observed error fraction.
5. **Classical/hybrid models (3 min):** `python -m from_scratch classical-demo`; `python -m from_scratch quantum-demo`; name two qubits, classical simulator, 14 ordered operations in supported source circuit.
6. **Manual training (2 min):** `python -m from_scratch training-demo`; explain affine operations, loss gradients, parameter-shift on supported rotations, clipping and Adam. The update is disposable synthetic state.
7. **Defensive evidence (3 min):** show Phase 11 JSON-backed result chart. Direct QBER beats the MLP and ridge on test and held-out-condition simulator groups. Do not hide the neural result.
8. **Finite-key (1 min):** run `python -m from_scratch.finite_key_education demo`; say conditional arithmetic only, no security certificate or key.
9. **Frontend and validation (2 min):** navigate pages after browser review. Separate software checks from research claims.
10. **Limitations / questions (1 min):** simulation only, no QKD expert review or advantage, historical lineage gaps.

## Useful commands

```powershell
python -m from_scratch demo --seed 2026 --precision float64
python -m from_scratch verify
python -m unittest frontend.tests.test_frontend_adapters frontend.tests.test_app_smoke -q
Set-Location frontend
python -m streamlit run app.py --server.address 127.0.0.1
```

For short and detailed answers use [Viva questions](COMPLETE_PROJECT_VIVA_QUESTIONS.md). Cite exact source paths and recorded test fixtures, not demo outputs as study results.
