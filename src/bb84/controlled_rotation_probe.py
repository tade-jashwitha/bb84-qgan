"""Z-basis information-bearing controlled-rotation probe."""

import math
import numpy as np

from src.bb84.attacks import FuchsPeresBrandtProbe


class ControlledRotationProbe(FuchsPeresBrandtProbe):
    """A two-qubit, Z-basis information-bearing BB84 probe.

    Uses a carrier-controlled ancilla rotation.

    This is not an optimal Fuchs-Peres-Brandt attack.
    """

    def __init__(self, theta_E=0.2):
        theta = float(theta_E)

        if not 0.0 <= theta <= math.pi / 2:
            raise ValueError(
                "theta_E must be between 0 and pi/2"
            )

        super().__init__(theta_E=theta)

        c = math.cos(theta)
        s = math.sin(theta)

        # Qiskit basis ordering: |ancilla, carrier>.
        self.unitary_matrix = np.array([
            [1, 0, 0, 0],
            [0, c, 0, -s],
            [0, 0, 1, 0],
            [0, s, 0, c],
        ], dtype=np.complex128)

        # Keep the engine's existing probe branch usable.
        try:
            self.name = "Controlled-Rotation Probe"
        except AttributeError:
            pass

    def theoretical_disturbance(self):
        """Mean matched-basis QBER for uniform BB84 bases."""
        return float(
            (1.0 - math.cos(self.theta_E)) / 4.0
        )

    def theoretical_information_gain(self):
        """Achievable Helstrom information per sifted bit.

        Assumes equally likely BB84 bases, public basis
        announcement and optimal Z-basis ancilla measurement.
        X-basis ancilla information is zero.
        """
        p_error = (1.0 - math.sin(self.theta_E)) / 2.0

        if p_error <= 0.0 or p_error >= 1.0:
            entropy = 0.0
        else:
            entropy = (
                -p_error * math.log2(p_error)
                -(1.0 - p_error) * math.log2(1.0 - p_error)
            )

        return float(0.5 * (1.0 - entropy))
