"""Read-only descriptor for legacy PyTorch checkpoints (not imported by package)."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def describe(path: Path) -> dict:
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("Reference inspection requires optional PyTorch in the tool environment") from exc
    path = path.resolve(strict=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError("This read-only tool requires a PyTorch version supporting weights_only=True") from exc
    if not isinstance(payload, dict):
        raise ValueError("Expected a tensor-only checkpoint mapping")
    tensors = {}
    for section in ("generator_state_dict", "discriminator_state_dict"):
        state = payload.get(section)
        if isinstance(state, dict):
            tensors[section] = {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                                for name, value in state.items() if hasattr(value, "shape")}
    optimizers = {}
    for section in ("optimizer_g_state_dict", "optimizer_d_state_dict"):
        state = payload.get(section)
        if isinstance(state, dict):
            groups = state.get("param_groups", [])
            optimizers[section] = {
                "state_entry_count": len(state.get("state", {})),
                "groups": [{k: group.get(k) for k in ("lr", "betas", "eps", "weight_decay", "amsgrad")}
                           for group in groups],
            }
    return {"path": str(path), "sha256": digest, "top_level_keys": sorted(payload),
            "epoch": payload.get("epoch"), "metadata": payload.get("metadata", {}),
            "tensor_state": tensors, "optimizer_state": optimizers}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps([describe(path) for path in args.paths], indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
