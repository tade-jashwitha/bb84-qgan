import math
import unittest

import numpy as np

from from_scratch.quantum.gates import CNOT, H, I, RX, RY, RZ, X, Y, Z


class GateTests(unittest.TestCase):
    def test_pauli_and_fixed_gate_matrices(self):
        self.assertEqual(I.dtype, np.complex128)
        np.testing.assert_allclose(X @ np.array([1, 0]), [0, 1], atol=1e-14)
        np.testing.assert_allclose(H @ np.array([1, 0]), np.array([1, 1]) / math.sqrt(2), atol=1e-14)
        for gate in (I, X, Y, Z, H, CNOT):
            np.testing.assert_allclose(gate.conj().T @ gate, np.eye(gate.shape[0]), atol=1e-14)

    def test_rotations_are_unitary_and_periodic(self):
        for gate_factory in (RX, RY, RZ):
            for angle in (-math.pi, -0.3, 0.0, 0.91, math.pi):
                gate = gate_factory(angle)
                np.testing.assert_allclose(gate.conj().T @ gate, np.eye(2), atol=1e-14)
                np.testing.assert_allclose(gate_factory(0) @ gate, gate, atol=1e-14)
            np.testing.assert_allclose(gate_factory(0), I, atol=1e-14)
            np.testing.assert_allclose(gate_factory(0.37) @ gate_factory(-0.37), I, atol=1e-14)

    def test_invalid_angles_rejected(self):
        for theta in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                RX(theta)
        with self.assertRaises(TypeError):
            RY(True)


if __name__ == "__main__":
    unittest.main()
