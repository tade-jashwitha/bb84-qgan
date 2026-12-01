# Phase 11 defensive dataset quality report

## Dataset and provenance

`results/defensive_v1/defensive_dataset_v1.jsonl` is version 1.0.0, generated only from benign channel models in the NumPy quantum engine. It contains 360 records across 120 deterministic channel-configuration groups and six channel categories. Each group has three independent simulation seeds. Transmitted signal counts are 512, 2,048, or 4,096. Partitions contain 216 train, 54 validation, 54 test, and 36 held-out-condition records (72/18/18/12 groups respectively).

## Automated integrity checks

The generator validation checks exact-record duplication, duplicate IDs, duplicate observed-feature vectors, shared simulation seeds, scenario-group partition overlap, invalid/missing fields, nonfinite values, probability and count ranges, basis-total reconciliation, metadata/version consistency, and input/target separation. The manifest stores record/config SHA-256, source commit, Python/NumPy versions, RNG method, seed schedule, sample sizes, and partition rule.

The generated data have 360 unique record IDs and 360 unique simulation seeds, and no exact duplicate records. One pair of records shares an identical 16-value observed feature vector (359 unique vectors); these are independent runs with different seeds and group IDs, not copied observations. No feature-vector tie crosses partitions. All 120 scenario groups stay within one split. There are no missing/nonfinite features, invalid probability/count values, or unreconciled basis counts. Hidden category, channel parameters, IDs, seeds, partitions, and expected-QBER target do not enter the 16 model features.

Normalization is fitted only from training features; validation data select only MLP epochs; test data are read once after selection. Statistical intervals, raw observations, and hidden simulation truth remain separate in the serialized record.

## Duplicate and leakage interpretation

Finite sufficient statistics are discrete, so independent simulator runs can occasionally produce identical feature vectors. The record ID, scenario group, seed, and full record remain distinct; the vector tie count is reported rather than inflated into extra synthetic copies. Cross-partition ties are checked separately and were zero. Legacy dataset v1/v2 overlap identified by Phase 10 is not imported, concatenated, or altered.

## Limits

Passing these software checks verifies internal consistency and separation of train/validation/test scenario configurations. It does not establish simulator independence, representativeness of physical channels, or external validation. The held-out-condition set uses configurations within the same designed parameter support and simulator.
