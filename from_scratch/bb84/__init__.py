"""From-scratch BB84 protocol simulation, implemented with Python and NumPy."""
from from_scratch.bb84.alice import Alice, generate_random_bits, generate_random_bases, prepare_bb84_state, prepare_bb84_density
from from_scratch.bb84.bob import born_probabilities, measure_state, reconcile_bases, error_statistics
from from_scratch.bb84.attacks import InterceptResendModel, FuchsPeresBrandtModel, ControlledRotationModel
from from_scratch.bb84.engine import BB84SimulationResult, BB84Engine
from from_scratch.bb84.metrics import binary_entropy, conditional_mutual_information

__all__ = ["Alice", "generate_random_bits", "generate_random_bases", "prepare_bb84_state",
           "prepare_bb84_density", "born_probabilities", "measure_state", "reconcile_bases",
           "error_statistics", "InterceptResendModel", "FuchsPeresBrandtModel",
           "ControlledRotationModel", "BB84SimulationResult", "BB84Engine",
           "binary_entropy", "conditional_mutual_information"]
