"""Qiskit/Aer-only reference comparisons, isolated from the NumPy production core."""

import unittest

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Kraus, Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    amplitude_damping_error,
    depolarizing_error,
    phase_damping_error,
    thermal_relaxation_error,
)
from src.channel.noise_models import (
    predict_amplitude_damping_qber as reference_amplitude_qber,
    predict_depolarizing_qber as reference_depolarizing_qber,
    predict_phase_damping_qber as reference_phase_qber,
    predict_thermal_relaxation_qber as reference_thermal_qber,
)

from from_scratch.math.linear_algebra import matrix_trace
from from_scratch.quantum.channels import apply_kraus_channel, compose_kraus_channels
from from_scratch.quantum.density import pure_state_density
from from_scratch.quantum.noise_models import (
    build_combined_noise_model,
    predict_amplitude_damping_qber,
    predict_depolarizing_qber,
    predict_phase_damping_qber,
    predict_thermal_relaxation_qber,
    get_amplitude_damping_kraus,
    get_depolarizing_kraus,
    get_phase_damping_kraus,
    get_thermal_relaxation_kraus,
)
from from_scratch.quantum.statevector import apply_single_qubit_gate, apply_two_qubit_gate, zero_state
from from_scratch.quantum.gates import CNOT, H


def apply_reference(rho, error):
    output = np.zeros_like(rho, dtype=np.complex128)
    for operator in Kraus(error).data:
        output += operator @ rho @ operator.conj().T
    return output


def reference_inputs(seed=84):
    states = [
        np.array([1, 0], complex), np.array([0, 1], complex),
        np.array([1, 1], complex) / np.sqrt(2),
        np.array([1, -1], complex) / np.sqrt(2),
    ]
    rng = np.random.default_rng(seed)
    for _ in range(4):
        psi = rng.normal(size=2) + 1j * rng.normal(size=2)
        states.append(psi / np.sqrt(np.vdot(psi, psi).real))
    mixed = []
    for _ in range(3):
        vectors = []
        for _ in range(3):
            psi = rng.normal(size=2) + 1j * rng.normal(size=2)
            vectors.append(psi / np.sqrt(np.vdot(psi, psi).real))
        weights = rng.random(3); weights /= sum(weights)
        mixed.append(sum((w * pure_state_density(v) for w, v in zip(weights, vectors)),
                         np.zeros((2, 2), complex)))
    return [pure_state_density(state) for state in states] + mixed


class NoiseReferenceParityTests(unittest.TestCase):
    max_errors = {}

    def assert_channel_matches(self, name, manual_ops, reference_error, inputs):
        maximum = 0.0
        for rho in inputs:
            actual = apply_kraus_channel(rho, manual_ops)
            expected = apply_reference(rho, reference_error)
            error = float(np.max(np.abs(actual - expected)))
            maximum = max(maximum, error)
            np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(np.diag(actual).real, np.diag(expected).real,
                                       atol=1e-10, rtol=1e-10)
            self.assertAlmostEqual(matrix_trace(actual).real, 1.0, places=10)
        self.max_errors[name] = max(self.max_errors.get(name, 0.0), maximum)

    def test_depolarizing_parity_multiple_parameters_and_states(self):
        inputs = reference_inputs()
        for p in (0.0, 0.02, 0.23, 1.0):
            self.assert_channel_matches(f"depolarizing_p={p}", get_depolarizing_kraus(p),
                                        depolarizing_error(p, 1), inputs)

    def test_amplitude_damping_parity_multiple_parameters_and_states(self):
        inputs = reference_inputs(109)
        for gamma in (0.0, 0.17, 0.62, 1.0):
            self.assert_channel_matches(f"amplitude_gamma={gamma}",
                                        get_amplitude_damping_kraus(gamma),
                                        amplitude_damping_error(gamma), inputs)

    def test_phase_damping_parity_multiple_parameters_and_states(self):
        inputs = reference_inputs(551)
        for lam in (0.0, 0.13, 0.71, 1.0):
            self.assert_channel_matches(f"phase_lambda={lam}", get_phase_damping_kraus(lam),
                                        phase_damping_error(lam), inputs)

    def test_thermal_parity_t2_regimes_equilibrium_and_boundaries(self):
        t1, time = 50e-6, 14e-6
        inputs = reference_inputs(991)
        cases = [(0.45 * t1, 0.0), (t1, 0.21), (1.4 * t1, 0.72), (2.0 * t1, 1.0)]
        for t2, q in cases:
            reference = thermal_relaxation_error(t1, t2, time, excited_state_population=q)
            manual = get_thermal_relaxation_kraus(t1, t2, time, q)
            self.assert_channel_matches(f"thermal_t2_{t2/t1}_q_{q}", manual, reference, inputs)
        self.assert_channel_matches("thermal_zero_time",
                                    get_thermal_relaxation_kraus(t1, 0.8 * t1, 0.0),
                                    thermal_relaxation_error(t1, 0.8 * t1, 0.0), inputs)

    def test_combined_channel_composition_parity(self):
        p, gamma, lam = 0.27, 0.39, 0.52
        reference = depolarizing_error(p, 1).compose(amplitude_damping_error(gamma))
        reference = reference.compose(phase_damping_error(lam))
        manual_profile = build_combined_noise_model(p, gamma, lam)
        self.assert_channel_matches("combined_depol_then_amplitude_then_phase",
                                    manual_profile.kraus_operators, reference,
                                    reference_inputs(876))
        exact_composition = compose_kraus_channels([
            get_depolarizing_kraus(p), get_amplitude_damping_kraus(gamma),
            get_phase_damping_kraus(lam),
        ])
        for rho in reference_inputs(37):
            np.testing.assert_allclose(apply_kraus_channel(rho, exact_composition),
                                       apply_reference(rho, reference), atol=1e-10, rtol=1e-10)

    def test_theoretical_qber_formula_parity(self):
        for p in (0.0, 0.04, 0.31, 1.0):
            np.testing.assert_allclose(predict_depolarizing_qber(p), reference_depolarizing_qber(p), atol=1e-14)
        for gamma in (0.0, 0.16, 0.73, 1.0):
            np.testing.assert_allclose(predict_amplitude_damping_qber(gamma),
                                       reference_amplitude_qber(gamma), atol=1e-14)
        for lam in (0.0, 0.2, 0.8, 1.0):
            np.testing.assert_allclose(predict_phase_damping_qber(lam), reference_phase_qber(lam), atol=1e-14)
        for t1, t2, time in ((50e-6, 30e-6, 4e-6), (50e-6, 70e-6, 9e-6),
                             (50e-6, 100e-6, 16e-6)):
            np.testing.assert_allclose(predict_thermal_relaxation_qber(t1, t2, time),
                                       reference_thermal_qber(t1, t2, time), atol=1e-14)

    def test_aer_noisy_simulator_density_matrix(self):
        p = 0.19
        psi = np.array([np.cos(0.31), np.exp(0.4j) * np.sin(0.31)], complex)
        rho = pure_state_density(psi)
        noise = NoiseModel()
        noise.add_all_qubit_quantum_error(depolarizing_error(p, 1), ["id"])
        circuit = QuantumCircuit(1)
        # RZ(phi) RY(theta)|0> agrees with psi up to a global phase.
        circuit.ry(2 * 0.31, 0)
        circuit.rz(0.4, 0)
        circuit.id(0)
        circuit.save_density_matrix()
        result = AerSimulator(method="density_matrix", noise_model=noise).run(circuit).result()
        aer_density = np.asarray(result.data(0)["density_matrix"], dtype=np.complex128)
        manual_density = apply_kraus_channel(rho, get_depolarizing_kraus(p))
        np.testing.assert_allclose(manual_density, aer_density, atol=1e-10, rtol=1e-10)
        self.max_errors["Aer depolarizing density save"] = float(np.max(np.abs(manual_density-aer_density)))

    def test_aer_kraus_instruction_on_entangled_local_qubit(self):
        t1, t2, time, q = 43e-6, 67e-6, 9e-6, 0.18
        bell = apply_two_qubit_gate(apply_single_qubit_gate(zero_state(2), H, 0), CNOT, (0, 1))
        rho = pure_state_density(bell)
        circuit = QuantumCircuit(2)
        circuit.h(0)
        circuit.cx(0, 1)
        circuit.append(Kraus(thermal_relaxation_error(t1, t2, time, q)).to_instruction(), [0])
        circuit.save_density_matrix()
        aer_density = np.asarray(AerSimulator(method="density_matrix").run(circuit).result()
                                 .data(0)["density_matrix"], dtype=np.complex128)
        manual_density = apply_kraus_channel(rho, get_thermal_relaxation_kraus(t1,t2,time,q), wires=[0])
        np.testing.assert_allclose(manual_density, aer_density, atol=1e-10, rtol=1e-10)
        self.max_errors["Aer local thermal on Bell state"] = float(np.max(np.abs(manual_density-aer_density)))


if __name__ == "__main__":
    unittest.main()
