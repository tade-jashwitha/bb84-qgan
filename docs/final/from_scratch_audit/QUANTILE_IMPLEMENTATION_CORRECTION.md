# Quantile implementation correction

**Base audit:** `77383fd79accb90ed3188ea66e2ec938ff1d3587`
**Scope:** minimal replacement of the two NumPy quantile calculations in the Phase 11 evaluation path.

## Original conventions and call sites

Both original calls used NumPy `quantile` defaults: `method="linear"`, `axis=None` (flatten), and `keepdims=False`.

- `from_scratch/defensive/baselines.py`: seven signed-error percentiles at `q = [0, .05, .25, .5, .75, .95, 1]`.
- The same evaluator: the group-bootstrap 95% percentile interval at `q = .025` and `.975`.

The input vectors are one-dimensional float arrays in normal production use. Bootstrap values come from the existing seeded `rng.choice` procedure; that resampling implementation is unchanged.

## Explicit algorithm and supported domain

The implementation is `linear_quantile` in `from_scratch/statistics/quantiles.py`. Sort the flattened samples into `x[0] <= ... <= x[n-1]`. For probability `q`, compute:

```text
h = (n - 1) * q
j = floor(h)
gamma = h - j
Q(q) = x[j] + gamma * (x[j + 1] - x[j])  when j < n - 1
Q(1) = x[n - 1]
```

When `gamma >= 0.5`, the implementation evaluates the algebraically equivalent upper-end form `x[j+1] - (1-gamma)*(x[j+1]-x[j])`, matching NumPy's interpolation strategy and reducing rounding loss. If the two indices coincide, it returns that order statistic. A one-sample input returns that value for every valid `q`.

Supported values are nonempty, finite, real numeric samples of any shape (flattened, matching default `axis=None`). `q` must be a finite scalar or one-dimensional sequence within `[0, 1]`. Scalar `q` returns a Python float; sequence `q` returns a float64 array. Empty, complex, nonfinite, nonnumeric samples and out-of-domain or multidimensional `q` are rejected. NumPy is used for basic array conversion, shape/value checks, and output array construction; sorting and quantile interpolation are project code.

## Reference tests and numerical comparison

`tests/from_scratch/test_quantiles.py` contains eight isolated tests. It compares with the original `np.quantile` using `rtol=0` and `atol=1e-15` for boundary and interior probabilities, repeated and all-equal values, a one-element sample, multidimensional flattening, and deterministic random samples from sizes 1 through 1000. The tests also cover invalid probabilities and invalid supported-domain cases. Both implementations reject out-of-range, NaN, and infinite quantile probabilities. For an empty sample, NumPy 2.4.6 raises `IndexError` while this API raises its documented `ValueError`; both reject it. Complex/nonfinite values and multidimensional `q` are outside the new helper's domain and rejected explicitly.

Result: **8/8 quantile reference tests passed**.

## Existing defensive result consistency

Without fitting or retraining any model, the direct-observation QBER estimator was recalculated from the frozen Phase 11 records for train, validation, test, and held-out partitions. The updated evaluation function reproduced all 26 metric fields in each partition from `baseline_results.json` within absolute tolerance `1e-14`, with zero mismatches. This includes the seven signed-error order statistics and the seeded group-bootstrap percentile interval.

The ridge and MLP models were not rerun or retrained. Their frozen summaries and all research artifacts remain byte-for-byte unchanged; their changed metric post-processing is covered by the isolated quantile oracle tests.

## Integrity and regression validation

The correction is complete only with these checks recorded in the final audit:

- Six deduplicated existing regression groups: 400 passed.
- New quantile reference tests: 8 passed.
- Combined total: **408 passed**, with the new tests reported separately and counted once.
- Frozen artifact hashes: 15/15 match.
- Phase 11 dataset digest matches its manifest; baseline-results Git blob matches the recorded start-commit blob.

No historical `src/` implementation, dataset, baseline-results file, checkpoint, model architecture, or training procedure was changed. No push or merge was performed.
