import math
import unittest

import numpy as np

from from_scratch.quantum.gates import CNOT, H, I, RX, RY, RZ, X
from from_scratch.quantum.statevector import (
    apply_single_qubit_gate,
    apply_two_qubit_gate,
    computational_basis_state,
    measure,
    probabilities,
    tensor_product,
    validate_statevector,
    zero_state,
)


class StatevectorTests(unittest.TestCase):
    def test_x_flips_zero_and_h_creates_diagonal_state(self):
        zero = computational_basis_state(0, 1)
        np.testing.assert_allclose(apply_single_qubit_gate(zero, X, 0), [0, 1], atol=1e-14)
        plus = apply_single_qubit_gate(zero, H, 0)
        np.testing.assert_allclose(plus, np.array([1, 1]) / math.sqrt(2), atol=1e-14)

    def test_hadamard_squared_is_identity_and_norm_is_preserved(self):
        rng = np.random.default_rng(120)
        psi = rng.normal(size=8) + 1j * rng.normal(size=8)
        psi = psi / np.sqrt(np.vdot(psi, psi).real)
        out = apply_single_qubit_gate(apply_single_qubit_gate(psi, H, 2), H, 2)
        np.testing.assert_allclose(out, psi, atol=1e-14)
        self.assertAlmostEqual(np.vdot(out, out).real, 1.0, places=14)

    def test_rotation_identity_action(self):
        psi = tensor_product([computational_basis_state(1, 1), computational_basis_state(0, 1)])
        for rotation in (RX, RY, RZ):
            np.testing.assert_allclose(apply_single_qubit_gate(psi, rotation(0.0), 1), psi, atol=1e-14)

    def test_bell_state_and_measurement_probabilities(self):
        state = apply_two_qubit_gate(apply_single_qubit_gate(zero_state(2), H, 0), CNOT, (0, 1))
        expected = np.array([1, 0, 0, 1], dtype=np.complex128) / math.sqrt(2)
        np.testing.assert_allclose(state, expected, atol=1e-14)
        np.testing.assert_allclose(probabilities(state), [0.5, 0, 0, 0.5], atol=1e-14)
        self.assertAlmostEqual(float(sum(probabilities(state))), 1.0, places=14)

    def test_seeded_measurement_and_collapse(self):
        plus = apply_single_qubit_gate(zero_state(1), H, 0)
        outcome_a, collapsed_a = measure(plus, np.random.default_rng(18))
        outcome_b, collapsed_b = measure(plus, np.random.default_rng(18))
        self.assertEqual(outcome_a, outcome_b)
        np.testing.assert_array_equal(collapsed_a, collapsed_b)
        np.testing.assert_array_equal(collapsed_a, computational_basis_state(outcome_a, 1))
        self.assertAlmostEqual(np.vdot(collapsed_a, collapsed_a).real, 1.0)

    def test_seeded_sampling_has_expected_distribution(self):
        psi = np.array([0.5, math.sqrt(0.75)], dtype=np.complex128)
        rng = np.random.default_rng(997)
        draws = np.array([measure(psi, rng, collapse=False)[0] for _ in range(12000)])
        # Six binomial standard deviations tolerate ordinary sampling variation.
        observed = float(np.mean(draws == 1))
        self.assertLess(abs(observed - 0.75), 6 * math.sqrt(0.75 * 0.25 / len(draws)))

    def test_wire_ordering_for_two_qubit_gate(self):
        # q0 is the low-order bit: |01> is index 1, so control q0 flips target q1.
        state = computational_basis_state(1, 2)
        actual = apply_two_qubit_gate(state, CNOT, (0, 1))
        np.testing.assert_array_equal(actual, computational_basis_state(3, 2))
        # Reversing the ordered wires makes q1 the control and leaves this state alone.
        np.testing.assert_array_equal(apply_two_qubit_gate(state, CNOT, (1, 0)), state)

    def test_global_phase_equivalence(self):
        psi = apply_single_qubit_gate(zero_state(1), H, 0)
        phase = np.exp(0.713j)
        self.assertTrue(np.allclose(abs(np.vdot(psi, phase * psi)), 1.0, atol=1e-14))
        np.testing.assert_allclose(probabilities(psi), probabilities(phase * psi), atol=1e-14)

    def test_invalid_states_gates_and_wires_rejected(self):
        for state in (np.array([1, 1], complex), np.array([np.nan, 0], complex)):
            with self.assertRaises(ValueError):
                validate_statevector(state)
        with self.assertRaises(ValueError):
            apply_single_qubit_gate(zero_state(1), np.ones((2, 2)), 0)
        with self.assertRaises(ValueError):
            apply_single_qubit_gate(zero_state(1), I, 1)
        with self.assertRaises(ValueError):
            apply_two_qubit_gate(zero_state(2), CNOT, (0, 0))
        with self.assertRaises(ValueError):
            computational_basis_state(4, 2)


if __name__ == "__main__":
    unittest.main()
