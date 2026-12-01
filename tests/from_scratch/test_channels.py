import unittest

import numpy as np

from from_scratch.math.linear_algebra import is_positive_semidefinite, matrix_trace
from from_scratch.quantum.channels import (
    apply_channel_sequence,
    apply_kraus_channel,
    channel_trace_preserving,
    compose_kraus_channels,
    identity_kraus,
    validate_channel_output,
    verify_kraus_completeness,
)
from from_scratch.quantum.density import partial_trace, pure_state_density
from from_scratch.quantum.gates import CNOT, H
from from_scratch.quantum.noise_models import (
    get_amplitude_damping_kraus,
    get_depolarizing_kraus,
    get_phase_damping_kraus,
)
from from_scratch.quantum.statevector import apply_single_qubit_gate, apply_two_qubit_gate, zero_state


class ChannelTests(unittest.TestCase):
    def test_kraus_completeness_and_identity_channel(self):
        for kraus in (identity_kraus(), get_depolarizing_kraus(0.71),
                      get_amplitude_damping_kraus(0.41), get_phase_damping_kraus(0.62)):
            self.assertTrue(verify_kraus_completeness(kraus))
            self.assertTrue(channel_trace_preserving(kraus))
        psi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
        rho = pure_state_density(psi)
        np.testing.assert_allclose(apply_kraus_channel(rho, identity_kraus()), rho, atol=1e-14)

    def test_trace_hermiticity_positivity_and_probabilities(self):
        rng = np.random.default_rng(9021)
        psi = rng.normal(size=2) + 1j * rng.normal(size=2)
        psi /= np.sqrt(np.vdot(psi, psi).real)
        rho = pure_state_density(psi)
        for kraus in (get_depolarizing_kraus(0.32), get_amplitude_damping_kraus(0.48),
                      get_phase_damping_kraus(0.22)):
            output = apply_kraus_channel(rho, kraus)
            self.assertAlmostEqual(matrix_trace(output).real, 1.0, places=12)
            report = validate_channel_output(output)
            self.assertTrue(all(report.values()))

    def test_local_channel_on_entangled_bell_state(self):
        bell = apply_two_qubit_gate(apply_single_qubit_gate(zero_state(2), H, 0), CNOT, (0, 1))
        rho = pure_state_density(bell)
        output = apply_kraus_channel(rho, get_amplitude_damping_kraus(1.0), wires=[0])
        # Full damping of q0 maps (|00>+|11>)/sqrt(2) to 1/2(|00><00|+|10><10|).
        expected = np.diag([0.5, 0.0, 0.5, 0.0]).astype(complex)
        np.testing.assert_allclose(output, expected, atol=1e-14)
        self.assertTrue(all(validate_channel_output(output).values()))
        np.testing.assert_allclose(partial_trace(output, 2, [0]), np.eye(2) / 2, atol=1e-14)

    def test_two_qubit_local_operator_ordering(self):
        # Damping q1 of |10> (global index 2) must produce |00>.
        rho = pure_state_density(np.array([0, 0, 1, 0], complex))
        output = apply_kraus_channel(rho, get_amplitude_damping_kraus(1.0), wires=[1])
        np.testing.assert_allclose(output, np.diag([1, 0, 0, 0]), atol=1e-14)

    def test_sequential_and_composed_channels_match(self):
        rho = np.array([[0.41, 0.2 + 0.1j], [0.2 - 0.1j, 0.59]], complex)
        first = get_depolarizing_kraus(0.22)
        second = get_amplitude_damping_kraus(0.36)
        third = get_phase_damping_kraus(0.51)
        sequential = apply_channel_sequence(rho, [first, second, third])
        composed = apply_kraus_channel(rho, compose_kraus_channels([first, second, third]))
        np.testing.assert_allclose(sequential, composed, atol=1e-14)

    def test_kraus_and_input_validation(self):
        rho = np.eye(2, dtype=complex) / 2
        self.assertFalse(verify_kraus_completeness([np.eye(2) * 0.5]))
        with self.assertRaises(ValueError): apply_kraus_channel(np.eye(2), identity_kraus())
        with self.assertRaises(ValueError): apply_kraus_channel(np.diag([1.1, -0.1]), identity_kraus())
        with self.assertRaises(ValueError): apply_kraus_channel(rho, [np.eye(3)])
        with self.assertRaises(ValueError): apply_kraus_channel(np.eye(4) / 4, identity_kraus(), wires=[0, 0])

    def test_psd_validation_dimension_limit_is_explicit(self):
        self.assertTrue(is_positive_semidefinite(np.eye(4) / 4))
        self.assertFalse(is_positive_semidefinite(np.diag([0.5, 0.5, 0.5, -0.5])))
        with self.assertRaises(NotImplementedError): is_positive_semidefinite(np.eye(8) / 8)


if __name__ == "__main__":
    unittest.main()
