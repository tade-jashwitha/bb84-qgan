"""From-scratch BB84 protocol simulation, implemented with Python and NumPy."""
from from_scratch.bb84.state_preparation import Alice, generate_random_bits, generate_random_bases, prepare_bb84_state, prepare_bb84_density
from from_scratch.bb84.measurement import born_probabilities, measure_state, reconcile_bases, error_statistics
from from_scratch.bb84.eavesdropping_models import InterceptResendModel, FuchsPeresBrandtModel, ControlledRotationModel
from from_scratch.bb84.protocol_simulator import BB84SimulationResult, BB84Engine
from from_scratch.bb84.protocol_metrics import binary_entropy, conditional_mutual_information

__all__ = ["Alice", "generate_random_bits", "generate_random_bases", "prepare_bb84_state",
           "prepare_bb84_density", "born_probabilities", "measure_state", "reconcile_bases",
           "error_statistics", "InterceptResendModel", "FuchsPeresBrandtModel",
           "ControlledRotationModel", "BB84SimulationResult", "BB84Engine",
           "binary_entropy", "conditional_mutual_information"]
