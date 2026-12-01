"""Optional framework comparisons; no reference dependency enters from_scratch."""

import math
import unittest

import numpy as np
from qiskit.quantum_info import DensityMatrix, Operator, Statevector, partial_trace as qiskit_partial_trace

from from_scratch.quantum.density import partial_trace
from from_scratch.quantum.gates import CNOT, H, I, RX, RY, RZ, X, Y, Z
from from_scratch.quantum.statevector import apply_single_qubit_gate, apply_two_qubit_gate


def equivalent_up_to_global_phase(left, right, atol=1e-10):
    overlap = np.vdot(left, right)
    if abs(overlap) < atol:
        return False
    aligned = right * np.exp(-1j * np.angle(overlap))
    return bool(np.allclose(left, aligned, atol=atol, rtol=atol))


class QiskitParityTests(unittest.TestCase):
    atol = 1e-10

    def test_every_supported_gate_on_random_state(self):
        rng = np.random.default_rng(3301)
        psi = rng.normal(size=4) + 1j * rng.normal(size=4)
        psi = psi / np.linalg.norm(psi)
        gates = [I, X, Y, Z, H, RX(-1.31), RY(0.27), RZ(2.7)]
        max_error = 0.0
        for gate in gates:
            for wire in range(2):
                manual = apply_single_qubit_gate(psi, gate, wire)
                reference = Statevector(psi).evolve(Operator(gate), qargs=[wire]).data
                self.assertTrue(equivalent_up_to_global_phase(manual, reference, self.atol))
                max_error = max(max_error, float(np.max(np.abs(manual - reference))))
        manual = apply_two_qubit_gate(psi, CNOT, (0, 1))
        reference = Statevector(psi).evolve(Operator(CNOT), qargs=[0, 1]).data
        self.assertTrue(equivalent_up_to_global_phase(manual, reference, self.atol))
        self.__class__.max_gate_error = max(max_error, float(np.max(np.abs(manual - reference))))

    def test_random_gate_sequences_and_probabilities(self):
        rng = np.random.default_rng(902)
        for _ in range(12):
            psi = rng.normal(size=8) + 1j * rng.normal(size=8)
            psi = psi / np.linalg.norm(psi)
            reference = Statevector(psi)
            manual = psi.copy()
            for step in range(10):
                wire = int(rng.integers(0, 3))
                angle = float(rng.uniform(-math.pi, math.pi))
                gate = (RX, RY, RZ)[step % 3](angle)
                manual = apply_single_qubit_gate(manual, gate, wire)
                reference = reference.evolve(Operator(gate), qargs=[wire])
                if step % 2 == 0:
                    pair = (wire, (wire + 1) % 3)
                    manual = apply_two_qubit_gate(manual, CNOT, pair)
                    reference = reference.evolve(Operator(CNOT), qargs=list(pair))
            self.assertTrue(equivalent_up_to_global_phase(manual, reference.data, self.atol))
            np.testing.assert_allclose(np.abs(manual) ** 2, reference.probabilities(),
                                       atol=self.atol, rtol=self.atol)

    def test_reduced_density_matrix_parity(self):
        rng = np.random.default_rng(2025)
        psi = rng.normal(size=8) + 1j * rng.normal(size=8)
        psi /= np.linalg.norm(psi)
        rho = np.outer(psi, psi.conj())
        manual = partial_trace(rho, 3, trace_out=[0, 2])
        reference = qiskit_partial_trace(DensityMatrix(rho), [0, 2]).data
        np.testing.assert_allclose(manual, reference, atol=self.atol, rtol=self.atol)


class PennyLaneParityTests(unittest.TestCase):
    def test_rotation_and_entangling_sequence(self):
        import pennylane as qml

        device = qml.device("default.qubit", wires=2)
        theta, phi = 0.731, -1.17

        @qml.qnode(device)
        def reference():
            qml.Hadamard(wires=1)  # wire 1 is q0 in this explicit comparison.
            qml.RY(theta, wires=0)
            qml.CNOT(wires=[1, 0])
            qml.RZ(phi, wires=1)
            return qml.state()

        # PennyLane's state vector here follows the device's ordered wire convention;
        # these q0/q1 choices produce the same returned amplitude order as our adapter.
        manual = np.array([1, 0, 0, 0], dtype=np.complex128)
        manual = apply_single_qubit_gate(manual, H, 0)
        manual = apply_single_qubit_gate(manual, RY(theta), 1)
        manual = apply_two_qubit_gate(manual, CNOT, (0, 1))
        manual = apply_single_qubit_gate(manual, RZ(phi), 0)
        self.assertTrue(equivalent_up_to_global_phase(manual, reference(), atol=1e-10))


if __name__ == "__main__":
    unittest.main()
