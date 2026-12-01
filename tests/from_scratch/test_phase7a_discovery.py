"""Expose Phase 7A's legacy plain-function checks to unittest discovery."""
import importlib.util
from pathlib import Path
import unittest

_path = Path(__file__).with_name("test_training_manual.py")
_spec = importlib.util.spec_from_file_location("phase7a_plain_checks", _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


class Phase7ADiscoveredTests(unittest.TestCase):
    """Each method invokes one existing check without duplicating its logic."""
    def test_linear_and_layernorm_vjps_finite_difference(self):
        _module.test_linear_and_layernorm_vjps_finite_difference()

    def test_losses_and_softmax_vjp(self):
        _module.test_losses_and_softmax_vjp()

    def test_adam_and_clipping(self):
        _module.test_adam_and_clipping()

    def test_v5_physical_gradients_finite_difference(self):
        _module.test_v5_physical_gradients_finite_difference()

    def test_generator_backward_returns_all_parameters(self):
        _module.test_generator_backward_returns_all_parameters()

    def test_hybrid_qgan_parameter_shift_matches_finite_difference(self):
        _module.test_hybrid_qgan_parameter_shift_matches_finite_difference()
