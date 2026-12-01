"""Independent defensive channel-characterization benchmark (synthetic only)."""

from .dataset import DATASET_VERSION, FEATURES, generate_dataset, validate_dataset
from .baselines import fit_baselines, evaluate_regression

__all__ = ["DATASET_VERSION", "FEATURES", "generate_dataset", "validate_dataset",
           "fit_baselines", "evaluate_regression"]
