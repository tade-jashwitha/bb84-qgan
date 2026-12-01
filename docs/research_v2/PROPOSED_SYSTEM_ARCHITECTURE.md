# Proposed BB84-QGAN 2.0 system architecture

This is a conceptual proposal only. The Phase 9 mathematical implementation remains the stable foundation. New defensive and security-analysis components are separate modules with explicit input contracts.

## Editable Mermaid architecture

```mermaid
flowchart LR
  subgraph CORE[Stable NumPy core]
    QENG[Quantum math engine]
    BB84[BB84 protocol simulator]
    STATS[Statistical analysis]
  end

  subgraph RESEARCH[Research-only comparison lane]
    CGAN[Preserved cGAN]
    QGAN[Preserved two-qubit QGAN]
    SIMDATA[Versioned simulation datasets]
    EVAL[Evaluation and reproducibility harness]
    SIMDATA --> EVAL
    CGAN --> EVAL
    QGAN --> EVAL
  end

  subgraph DEFENSE[Independent defensive lane]
    OBS[Authorized session observations]
    UNC[Uncertainty and data-quality checks]
    MON[Channel reliability assessment]
    FIN[Published finite-key theorem adapter]
    STATUS[Conservative status or abstention]
    OBS --> UNC
    UNC --> MON
    UNC --> FIN
    MON --> STATUS
    FIN --> STATUS
  end

  QENG --> BB84
  BB84 --> STATS
  BB84 --> OBS
  STATS --> UNC
  EVAL --> DASH[Visualization dashboard]
  STATUS --> DASH
  STATS --> DASH
  CORE --> DASH
```

The research lane has no path into the defensive status or key-release decision. The finite-key adapter is not an ML classifier and must implement one selected published proof with explicit assumptions.

## Component contracts

| Component | Purpose | Inputs | Outputs |
|---|---|---|---|
| Existing quantum math engine | Stable NumPy gates, states, channels, and statistics used by documented tests | Explicit mathematical inputs and configurations | States, probabilities, channel results, numerical checks |
| Existing BB84 simulator | Reproduce the source-specific idealized protocol for research or education | Protocol settings, fixed seeds, simulated conditions | Per-session observations and explicit simulator provenance |
| Statistical analysis | Summarize observed counts and uncertainty | Counts, denominators, confidence level | Rates, intervals, tests, and limitations |
| Preserved cGAN/QGAN research models | Retain the original comparison for reproducibility and education | Existing model inputs and saved weights | Research outputs only, labeled as simulated policy outputs |
| Defensive channel assessment | Detect reliability changes and issue conservative status | Authorized telemetry, calibration, counts, baseline | Alert/review/abort/inconclusive status with reasons |
| Uncertainty layer | Prevent overconfident reporting and expose low support | Counts, calibration errors, model support | Intervals, coverage, abstention and out-of-domain flags |
| Finite-key adapter | Apply a specific established proof when assumptions match | Protocol profile, basis counts, errors, leakage, epsilon budget | Theorem-specific key bound or not-assessed/abort |
| Evaluation and reproducibility | Evaluate baselines without contamination and record provenance | Versioned data, splits, seeds, configs, model hashes | Metrics, uncertainty, compute use, manifest |
| Dashboard | Explain a run without affecting its computation | Typed results from each lane | Visual flow, gate/state outputs, plots, status and caveats |

## Separation rules

- Keep the mathematical core installable with its existing Python/NumPy dependencies. Put any UI, API, ML monitoring, or finite-key implementation dependencies in separate packages or optional environments.
- Preserve the original research generators for historical analysis. Do not connect them to the defensive assessment path.
- Keep a simulated teaching mode distinct from an observed-session assessment mode.
- Display the confidence interval and sample count beside every QBER value. Display finite-key assumptions and output separately.
- Make “unknown,” “not supported,” and “insufficient data” normal result states rather than defaulting to “safe.”
- Record the exact data/model/code versions and random seeds for reproducibility.