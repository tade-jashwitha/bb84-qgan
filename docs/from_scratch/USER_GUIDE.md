# Phase 8 user guide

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
