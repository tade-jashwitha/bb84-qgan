import math
import unittest

import numpy as np

from from_scratch.math.linear_algebra import is_positive_semidefinite_2x2, matrix_trace
from from_scratch.quantum.density import (
    evolve_density,
    measurement_probabilities,
    mixed_state_density,
    partial_trace,
    pure_state_density,
    validate_density,
)
from from_scratch.quantum.gates import H, X
from from_scratch.quantum.statevector import apply_single_qubit_gate, zero_state


class DensityTests(unittest.TestCase):
    def test_pure_and_mixed_density_construction(self):
        zero, one = np.array([1, 0], complex), np.array([0, 1], complex)
        np.testing.assert_array_equal(pure_state_density(zero), [[1, 0], [0, 0]])
        rho = mixed_state_density([zero, one], [0.5, 0.5])
        np.testing.assert_allclose(rho, np.eye(2) / 2, atol=1e-14)
        validate_density(rho)

    def test_unitary_density_evolution(self):
        rho = pure_state_density(zero_state(1))
        evolved = evolve_density(rho, H)
        expected = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
        np.testing.assert_allclose(evolved, expected, atol=1e-14)
        np.testing.assert_allclose(evolve_density(evolved, H), rho, atol=1e-14)

    def test_trace_hermiticity_and_measurement_probabilities(self):
        psi = apply_single_qubit_gate(zero_state(1), H, 0)
        rho = pure_state_density(psi)
        self.assertAlmostEqual(matrix_trace(rho).real, 1.0, places=14)
        np.testing.assert_allclose(rho, rho.conj().T, atol=1e-14)
        np.testing.assert_allclose(measurement_probabilities(rho), [0.5, 0.5], atol=1e-14)

    def test_partial_trace_product_state(self):
        # |0>_q0 tensor |1>_q1 has global index 2 under q0-LSB ordering.
        rho = pure_state_density(np.array([0, 0, 1, 0], dtype=complex))
        reduced_q0 = partial_trace(rho, 2, trace_out=[1])
        reduced_q1 = partial_trace(rho, 2, trace_out=[0])
        np.testing.assert_array_equal(reduced_q0, [[1, 0], [0, 0]])
        np.testing.assert_array_equal(reduced_q1, [[0, 0], [0, 1]])

    def test_partial_trace_entangled_bell_state(self):
        bell = np.array([1, 0, 0, 1], dtype=complex) / math.sqrt(2)
        reduced = partial_trace(pure_state_density(bell), 2, trace_out=[1])
        np.testing.assert_allclose(reduced, np.eye(2) / 2, atol=1e-14)
        self.assertAlmostEqual(matrix_trace(reduced).real, 1.0, places=14)

    def test_closed_form_two_by_two_positivity(self):
        self.assertTrue(is_positive_semidefinite_2x2(np.diag([0.25, 0.75])))
        self.assertFalse(is_positive_semidefinite_2x2(np.diag([-0.1, 1.1])))
        self.assertFalse(is_positive_semidefinite_2x2(np.array([[0, 1], [0, 1]], complex)))

    def test_validation_rejects_invalid_density_inputs(self):
        with self.assertRaises(ValueError):
            validate_density(np.array([[0.5, 0.1], [0, 0.5]], complex))
        with self.assertRaises(ValueError):
            validate_density(np.diag([0.4, 0.4]))
        with self.assertRaises(ValueError):
            validate_density(np.diag([-0.1, 1.1]))
        with self.assertRaises(ValueError):
            partial_trace(np.eye(4), 2, [0, 0])
        with self.assertRaises(ValueError):
            evolve_density(np.eye(2), X)


if __name__ == "__main__":
    unittest.main()
