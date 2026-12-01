# Frontend architecture proposal

## Dashboard goals

A future research and teaching dashboard can show:
- Alice and Bob's prepare/measure/sift flow;
- the source-verified two-qubit gate sequence and state probabilities;
- simulated channel noise, observed QBER, denominators, and confidence intervals;
- defensive reliability status with an explanation and abstention reason;
- mathematical verification summaries and phase-specific tolerances;
- research limitations and the distinction between simulation and physical QKD;
- a finite-key panel only when a selected proof and all assumptions are satisfied.

The current model outputs and saved research results must be labeled as simulated research evidence, not as security status.

## Options

| Option | Strengths | Trade-offs | Good fit |
|---|---|---|---|
| Streamlit | Fast Python-native prototype; direct access to existing NumPy objects; low setup cost; easy tables and plots | Less control over complex interaction/state, shared-session behavior, and polished reusable components; Python process owns the whole UI | Single-user faculty demonstration or local research prototype |
| React + FastAPI | Rich interactive UI; clear typed API boundary; independently testable frontend; backend can own calculations and validation | More code, deployment, authentication, API versioning, and maintenance; frontend and backend require separate operational care | Multi-user hosted tool or a long-lived application with several clients |

## Recommendation

Start with Streamlit for the first demonstration dashboard, in a separate app folder and separate optional dependency environment. Keep the computation in the stable NumPy package and call documented functions through a small presentation adapter. If concurrent users, a public API, or a second client becomes a requirement, move the same typed backend contract behind FastAPI and use React for the interactive client.

Do not import Streamlit, React tooling, or FastAPI into the mathematical core. The UI must not change model configurations, run training, write checkpoints, or launch attack optimization. Use explicit user actions for simulations, show deterministic seed and environment metadata, and keep saved artifacts read-only by default.

## Suggested screen layout

1. **Protocol flow:** Alice, channel, Bob, basis match, and sample counts; animate only the educational simulation.
2. **Quantum view:** gate list, statevector/probability bars, and basis ordering with a clear “exact simulator” label.
3. **Reliability:** QBER and confidence interval with numerator, denominator, calibration timestamp, and trend status.
4. **Security analysis:** selected proof name/version, assumptions satisfied/failed, finite-key bound, or “not assessed.”
5. **Evidence and limits:** mathematical parity fixture results, dataset/checkpoint provenance, and an always-visible simulation-only warning.

A dashboard should present evidence and uncertainty; it must not turn a research score into a deployable security decision.