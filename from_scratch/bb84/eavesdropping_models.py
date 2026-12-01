"""Existing synthetic Eve models in explicit NumPy quantum mathematics."""
from __future__ import annotations

import math
import numpy as np

from from_scratch.quantum.statevector import tensor_product, apply_two_qubit_gate
from from_scratch.quantum.density import pure_state_density


class InterceptResendModel:
    """Existing PIR model: intercept with alpha; choose Z with probability beta."""
    def __init__(self, alpha=1.0, beta=0.5):
        if not np.isfinite(alpha) or not 0 <= alpha <= 1: raise ValueError("alpha must be in [0,1]")
        if not np.isfinite(beta) or not 0 <= beta <= 1: raise ValueError("beta must be in [0,1]")
        self.alpha, self.beta = float(alpha), float(beta)
        self.name = f"InterceptResend(alpha={alpha:.3f}, beta={beta:.3f})"

    @staticmethod
    def theoretical_qber_by_basis(alpha, beta):
        return 0.5 * alpha * (1-beta), 0.5 * alpha * beta

    def theoretical_information_gain(self):
        from from_scratch.bb84.protocol_metrics import binary_entropy
        pz, px = 0.5 - 0.5*self.alpha*self.beta, 0.5 - 0.5*self.alpha*(1-self.beta)
        return 0.5 * ((1-binary_entropy(pz)) + (1-binary_entropy(px)))


def build_probe_unitary(theta_E):
    theta = float(theta_E)
    if not np.isfinite(theta) or not 0 <= theta <= math.pi/2: raise ValueError("theta_E must be in [0, pi/2]")
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c,0,0,-s],[0,c,s,0],[0,-s,c,0],[s,0,0,c]], dtype=np.complex128)


class FuchsPeresBrandtModel:
    def __init__(self, theta_E=0.0):
        self.theta_E = float(theta_E)
        self.unitary_matrix = build_probe_unitary(theta_E)
        self.name = f"FuchsPeresBrandtProbe(theta_E={theta_E:.4f} rad)"

    def theoretical_disturbance(self): return float(np.sin(self.theta_E)**2)
    def theoretical_information_gain(self):
        from from_scratch.bb84.protocol_metrics import theoretical_probe_information
        return theoretical_probe_information(self.theta_E)


class ControlledRotationModel(FuchsPeresBrandtModel):
    """Existing carrier-controlled ancilla rotation; preserves source definitions."""
    def __init__(self, theta_E=0.2):
        super().__init__(theta_E)
        c, s = math.cos(self.theta_E), math.sin(self.theta_E)
        self.unitary_matrix = np.array([[1,0,0,0],[0,c,0,-s],[0,0,1,0],[0,s,0,c]], dtype=np.complex128)
        self.name = "Controlled-Rotation Probe"

    def theoretical_disturbance(self): return float((1-math.cos(self.theta_E))/4)
    def theoretical_information_gain(self):
        p = (1-math.sin(self.theta_E))/2
        from from_scratch.bb84.protocol_metrics import binary_entropy
        return float(0.5*(1-binary_entropy(p)))


def probe_joint_density(carrier_state, model):
    joint = tensor_product([np.array([1,0], complex), carrier_state])
    output = apply_two_qubit_gate(joint, model.unitary_matrix, (0,1))
    return pure_state_density(output)


def controlled_rotation_eve_basis(model):
    """Helstrom basis from the two Z-conditioned reduced probe states."""
    # The existing CR unitary gives rho_E|0=diag(1,0) and
    # rho_E|1=diag(cos(theta)^2,sin(theta)^2). Their difference is
    # diag(sin(theta)^2,-sin(theta)^2), so the Helstrom basis is exactly Z.
    # At theta=0 the states are identical and this basis is still valid.
    return np.eye(2, dtype=np.complex128)
