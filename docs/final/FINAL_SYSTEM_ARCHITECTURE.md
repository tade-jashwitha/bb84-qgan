# Final system architecture

## Layered view

```mermaid
flowchart TD
  A[Original research code and frozen evidence] --> B[From-scratch Python and NumPy mathematics]
  B --> C[Fixed synthetic demos and reproducibility pipeline]
  B --> D[Phase 13 observation parser and defensive assessment]
  E[Phase 11 JSONL and baseline JSON] --> F[Read-only frontend adapters]
  D --> F
  G[Phase 14 conditional finite-key evaluator] --> F
  B --> F
  F --> H[11-page local Streamlit laboratory]
```

The diagram shows data and call boundaries, not a single runtime or security protocol. The original research package and the framework-independent implementation coexist; they are not interchangeable checkpoints or training histories.

## Components and boundaries

| Component | Implementation | Inputs/outputs | Boundary |
|---|---|---|---|
| Original research | Existing Qiskit/PennyLane/Torch code, frozen files | Research configurations, trained checkpoints, historical CSV/JSON | Historical findings; do not retrain or infer lineage that is absent |
| Mathematical core | `from_scratch/` Python + NumPy | Fixed arrays, states, protocol parameters; numerical outputs | Source-specific supported domain, not a universal quantum/statistics library |
| Defensive task | `from_scratch/defensive/`, Phase 11 JSONL and baseline | Benign channel counts and Wilson features; expected simulator QBER estimate | Synthetic channel support only |
| Assessment | `from_scratch/defensive_assessment/` | Validated numeric count observation; explanation/status | Does not infer an adversary or certify security |
| Finite-key education | `from_scratch/finite_key_education/` | Explicit theorem-profile fields and synthetic demo | TLGR assumptions unverified; `certified=false` |
| Frontend | `frontend/app.py`, `pages/`, `adapters/` | Read-only repository evidence and fixed educational controls | Local visualization; no checkpoint loading, training, arbitrary path/command, live QKD or cryptographic key |

## Core paths

Quantum gate and state/density calculations are in `from_scratch/quantum/`; Kraus channels and noise composition are in the same package. BB84 preparation, sampling and sifting live under `from_scratch/bb84/`. Project-owned statistics and Wilson calculations are under `from_scratch/statistics/`; schemas, normalization and batches under `from_scratch/dataset/`. Classical and hybrid models are in `from_scratch/models/`; explicit backward, quantum parameter shift, losses, clipping and Adam are in `from_scratch/training/`. The repeatable composition and safe JSON+NPZ checkpoint are `pipeline.py` and `checkpoint.py`.

Frontend pages are: overview; gates/states; noise/BB84; statistics; GAN architectures; manual training math; defensive dataset/baselines; assessment; finite-key education; validation/reproducibility; study guide/viva. Adapter code maps controls to existing functions rather than rewriting them.

## Runtime dependency boundary

The mathematical production package uses Python standard library and NumPy. Torch/PennyLane/Qiskit/SciPy/scikit-learn are framework/reference dependencies for original research or validation tests, not the package's production inference path. Streamlit and Matplotlib are isolated in `frontend/requirements.txt`. A NumPy dependency is present; the project is not library-free.
