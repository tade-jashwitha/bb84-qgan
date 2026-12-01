# Phase 11 defensive synthetic dataset specification

## Purpose and boundary

Dataset `bb84-defensive-channel-v1` (schema version **1.0.0**) supports a narrow defensive task: estimate the expected mean QBER of an ordinary, benign channel from Alice/Bob's finite observed BB84 counts. All records are simulated with the repository's verified NumPy quantum channel and BB84 engine. No attack model, policy label, intervention, or attack-optimization target is used. This is a synthetic methods benchmark, not a deployment data set.

The scalar target is the exact channel-map expectation

\[
q_* = (q_Z+q_X)/2,
\]

where each basis error probability is calculated by applying the configured Kraus map to the two BB84 states in that basis and averaging their error probabilities with unbiased encoded bits. This target is hidden ground truth. The observed estimate is \(\hat q=k/n\), where \(k\) errors are counted among \(n\) sifted bits. The descriptive Wilson interval is

\[
\frac{\hat q+z^2/(2n)\ \pm\ z\sqrt{\hat q(1-\hat q)/n+z^2/(4n^2)}}{1+z^2/n},\quad z=1.9599639845,
\]

clipped to [0,1]. It describes binomial sampling uncertainty under this simulator and is not a finite-key or composable-security bound.

## Record schema

Each JSONL record has exactly these fields:

| Field | Meaning | Learner use |
|---|---|---|
| `record_id` | SHA-256-derived unique identifier | Excluded |
| `scenario_group_id` | Deterministic channel-configuration group | Excluded; split unit |
| `dataset_version` | `1.0.0` | Excluded |
| `partition` | `train`, `validation`, `test`, or `heldout_distribution` | Split control only |
| `distribution` | In-range or held-out channel-condition designation | Evaluation only |
| `simulation_seed`, `replicate` | Independent run provenance | Excluded |
| `observed` | Transmitted/sifted/error counts, overall and basis-specific rates, Wilson limits | **Permitted features** |
| `ground_truth.channel_category` | Ideal, depolarizing, amplitude damping, phase damping, thermal relaxation, or combined ordinary noise | Evaluation only |
| `ground_truth.noise_parameters` | Hidden Kraus channel parameters | Evaluation only; never features |
| `ground_truth.ground_truth_expected_qber` | \(q_*\) prediction target | Target only |
| `provenance` | Generator, version, named stream and root-seed metadata | Excluded |

The ordered 16 permitted features are `transmitted_count`, `sifted_count`, `error_count`, `observed_qber`, then for Z and X separately the sifted/error counts, observed QBER, and Wilson lower/upper limits, followed by the overall Wilson lower/upper limits. No scenario IDs, category, channel parameter, target, seed, or partition are model inputs. Counts are retained so the denominator remains auditable. A basis rate is null only when its denominator is zero; the configured minimum sample size prevents that in the generated benchmark.

## Scenario coverage and split

The configuration uses 20 deterministic groups per category across six categories (ideal plus five ordinary noise families). Parameters are sampled on a fixed design grid, not from a real-world prior. The first 12 groups per family are training groups; next 3 are validation; next 3 test; final 2 are stronger-noise held-out groups. Each group is simulated with three independent root seeds and a sample size chosen from 512, 2,048, and 4,096 transmitted signals. This yields 120 groups and 360 intended records. The in-range test evaluates unseen configurations within the same simulator/family support; the held-out set evaluates modest noise-strength shift. It does not represent an external simulator, site, device, or unseen channel family.

The deterministic partition rule is applied before model fitting. No scenario group crosses partitions. The final two parameter configurations per family are kept for a held-out channel-condition evaluation; they are disjoint configurations within the designed parameter support, not a claimed stronger-noise extrapolation or external validation source. Observational feature-vector ties are separately counted: different independent finite runs can naturally yield identical sufficient-statistic vectors, particularly at zero or low error rates. They are not cloned records; record IDs and simulation seeds remain unique. The tie count and any cross-partition tie count are disclosed.

## Reproduction

From the research worktree root, run:

```powershell
python experiments/run_phase11_defensive.py --pilot
python experiments/run_phase11_defensive.py
python experiments/run_phase11_defensive.py --verify-reproducibility
```

The pilot uses one seed and 128 signals for all 120 groups to check code-path and schema behavior. The final command uses the frozen configuration in `from_scratch/defensive/dataset.py`; it writes only to `results/defensive_v1/`. The verification command regenerates the full configuration in memory and compares its canonical JSONL SHA-256 with the saved manifest without overwriting the data. `manifest.json` records dataset, configuration, and source SHA-256 values, software versions, record count, sample sizes, root seeds, and split rule. JSONL serialization is key-sorted and deterministic. Independently verify the saved file with `Get-FileHash -Algorithm SHA256 results/defensive_v1/defensive_dataset_v1.jsonl`.

The NumPy engine samples protocol bits, bases, and outcomes with independent spawned streams; each scenario/replicate has a distinct deterministic seed. The model normalization statistics are fit on the training partition only. The original research datasets, checkpoints, and results are not inputs or outputs of this generator.

## Interpretation limits

The channel category is hidden metadata, not a prediction target in Phase 11. QBER is a scalar summary and cannot identify a unique physical cause. Low QBER, a narrow interval, or a successful estimate does not prove that no adversary is present or that a QKD key is secure. The BB84 simulator omits realistic source/detector behavior, loss, calibration drift, finite-key proof terms, and physical-device data.
