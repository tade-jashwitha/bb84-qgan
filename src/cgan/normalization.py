"""Environmental condition normalizer for BB84 cGAN policy learning.

Provides:
- `ConditionNormalizer`: Fits normalization parameters strictly on the training partition
  (Conditions C01–C16) and applies consistent forward/inverse transformations across
  training, validation, testing, and runtime inference.
- Supported modes:
  - 'raw' / 'identity': Identity pass-through (100% backward compatible with legacy checkpoints).
  - 'zscore': Standardization (c - mean) / std.
  - 'minmax': Scaling to [0.0, 1.0].
"""

import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import torch

from src.dataset.schema import DatasetRecord, EnvironmentalCondition


# Precomputed training partition statistics across Conditions C01–C16 (768 records)
TRAIN_C01_C16_Q_BUDGET_MEAN = 0.08000000000000000
TRAIN_C01_C16_Q_BUDGET_STD = 0.021213203435596427
TRAIN_C01_C16_Q_BUDGET_MIN = 0.05000000000000000
TRAIN_C01_C16_Q_BUDGET_MAX = 0.11000000000000000

TRAIN_C01_C16_GAMMA_HAT_MEAN = 0.01362500000000000
TRAIN_C01_C16_GAMMA_HAT_STD = 0.010833613779344410
TRAIN_C01_C16_GAMMA_HAT_MIN = 0.00000000000000000
TRAIN_C01_C16_GAMMA_HAT_MAX = 0.03600000000000000


class ConditionNormalizer:
    """Normalizer for observable condition vectors c = [Q_budget, gamma_noise_hat].

    Ensures zero data leakage by fitting exclusively on the training partition (C01–C16).
    """

    SUPPORTED_MODES = {"raw", "identity", "zscore", "minmax"}

    def __init__(
        self,
        mode: str = "raw",
        mean: Optional[Sequence[float]] = None,
        std: Optional[Sequence[float]] = None,
        min_val: Optional[Sequence[float]] = None,
        max_val: Optional[Sequence[float]] = None,
    ):
        """Initialize ConditionNormalizer.

        Args:
            mode: Normalization strategy ('raw', 'identity', 'zscore', 'minmax').
            mean: Sequence of [q_budget_mean, gamma_hat_mean].
            std: Sequence of [q_budget_std, gamma_hat_std].
            min_val: Sequence of [q_budget_min, gamma_hat_min].
            max_val: Sequence of [q_budget_max, gamma_hat_max].
        """
        mode_norm = str(mode).strip().lower()
        if mode_norm not in self.SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported normalization mode: '{mode}'. Must be one of {sorted(self.SUPPORTED_MODES)}"
            )

        self.mode = "raw" if mode_norm == "identity" else mode_norm

        # Set default precomputed statistics if not provided
        self.mean = list(mean) if mean is not None else [
            TRAIN_C01_C16_Q_BUDGET_MEAN,
            TRAIN_C01_C16_GAMMA_HAT_MEAN,
        ]
        self.std = list(std) if std is not None else [
            TRAIN_C01_C16_Q_BUDGET_STD,
            TRAIN_C01_C16_GAMMA_HAT_STD,
        ]
        self.min_val = list(min_val) if min_val is not None else [
            TRAIN_C01_C16_Q_BUDGET_MIN,
            TRAIN_C01_C16_GAMMA_HAT_MIN,
        ]
        self.max_val = list(max_val) if max_val is not None else [
            TRAIN_C01_C16_Q_BUDGET_MAX,
            TRAIN_C01_C16_GAMMA_HAT_MAX,
        ]

        # Guard against zero division
        self.std = [max(1e-6, s) for s in self.std]
        self.range = [max(1e-6, mx - mn) for mn, mx in zip(self.min_val, self.max_val)]

    @classmethod
    def fit_from_training_records(
        cls,
        records: Sequence[DatasetRecord],
        mode: str = "zscore",
    ) -> "ConditionNormalizer":
        """Fit normalization parameters strictly on records where partition == 'train'.

        Args:
            records: Sequence of DatasetRecord instances.
            mode: Target normalization mode ('zscore', 'minmax', or 'raw').

        Returns:
            ConditionNormalizer: Fitted normalizer.
        """
        train_records = [
            r for r in records
            if getattr(r.condition, "partition", None) == "train"
        ]
        if len(train_records) == 0:
            raise ValueError("Cannot fit normalizer: zero training records found (partition == 'train').")

        # Extract (Q_budget, gamma_hat) strictly from training records
        q_vals = [r.condition.q_budget for r in train_records]
        g_vals = [r.condition.gamma_noise_hat for r in train_records]

        mean_q = float(np.mean(q_vals))
        std_q = float(np.std(q_vals))
        min_q = float(np.min(q_vals))
        max_q = float(np.max(q_vals))

        mean_g = float(np.mean(g_vals))
        std_g = float(np.std(g_vals))
        min_g = float(np.min(g_vals))
        max_g = float(np.max(g_vals))

        return cls(
            mode=mode,
            mean=[mean_q, mean_g],
            std=[std_q, std_g],
            min_val=[min_q, min_g],
            max_val=[max_q, max_g],
        )

    def transform(
        self,
        c: Union[torch.Tensor, np.ndarray, Sequence[float]],
    ) -> torch.Tensor:
        """Apply condition normalization.

        Args:
            c: Condition tensor/array of shape (..., 2) with [Q_budget, gamma_noise_hat].

        Returns:
            torch.Tensor: Normalized condition tensor of same shape.
        """
        is_tensor = isinstance(c, torch.Tensor)
        device = c.device if is_tensor else None
        dtype = c.dtype if is_tensor else torch.float32

        if not is_tensor:
            c_tensor = torch.tensor(c, dtype=dtype)
        else:
            c_tensor = c

        if self.mode == "raw":
            return c_tensor

        mean_t = torch.tensor(self.mean, dtype=c_tensor.dtype, device=c_tensor.device)
        std_t = torch.tensor(self.std, dtype=c_tensor.dtype, device=c_tensor.device)
        min_t = torch.tensor(self.min_val, dtype=c_tensor.dtype, device=c_tensor.device)
        range_t = torch.tensor(self.range, dtype=c_tensor.dtype, device=c_tensor.device)

        if self.mode == "zscore":
            return (c_tensor - mean_t) / std_t
        elif self.mode == "minmax":
            return (c_tensor - min_t) / range_t
        else:
            return c_tensor

    def inverse_transform(
        self,
        c_norm: Union[torch.Tensor, np.ndarray, Sequence[float]],
    ) -> torch.Tensor:
        """Revert normalized condition back to physical observable scale.

        Args:
            c_norm: Normalized condition tensor of shape (..., 2).

        Returns:
            torch.Tensor: Physical condition tensor [Q_budget, gamma_noise_hat].
        """
        is_tensor = isinstance(c_norm, torch.Tensor)
        if not is_tensor:
            c_tensor = torch.tensor(c_norm, dtype=torch.float32)
        else:
            c_tensor = c_norm

        if self.mode == "raw":
            return c_tensor

        mean_t = torch.tensor(self.mean, dtype=c_tensor.dtype, device=c_tensor.device)
        std_t = torch.tensor(self.std, dtype=c_tensor.dtype, device=c_tensor.device)
        min_t = torch.tensor(self.min_val, dtype=c_tensor.dtype, device=c_tensor.device)
        range_t = torch.tensor(self.range, dtype=c_tensor.dtype, device=c_tensor.device)

        if self.mode == "zscore":
            return (c_tensor * std_t) + mean_t
        elif self.mode == "minmax":
            return (c_tensor * range_t) + min_t
        else:
            return c_tensor

    def to_dict(self) -> Dict[str, Any]:
        """Serialize normalizer configuration."""
        return {
            "mode": self.mode,
            "mean": self.mean,
            "std": self.std,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "range": self.range,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConditionNormalizer":
        """Reconstruct normalizer from dictionary."""
        return cls(
            mode=data["mode"],
            mean=data.get("mean"),
            std=data.get("std"),
            min_val=data.get("min_val"),
            max_val=data.get("max_val"),
        )

    def save_json(self, path: str) -> None:
        """Save normalizer configuration to a JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path: str) -> "ConditionNormalizer":
        """Load normalizer from a JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
