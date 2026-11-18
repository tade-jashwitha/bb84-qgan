
import math

import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalQuantumGeneratorV4NoEntanglement(nn.Module):
    """
    Condition-sensitive hybrid quantum-classical
    generator for adaptive BB84 attack policies.
    """

    def __init__(
        self,
        latent_dim=16,
        n_qubits=2,
        n_layers=2
    ):
        super().__init__()

        if n_qubits != 2:
            raise ValueError(
                "V4 currently supports exactly 2 qubits."
            )

        self.latent_dim = latent_dim
        self.condition_dim = 2
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # Normalize observable conditions:
        # [QBER budget, estimated noise]

        self.register_buffer(
            "condition_center",
            torch.tensor([0.08, 0.02])
        )

        self.register_buffer(
            "condition_scale",
            torch.tensor([0.03, 0.02])
        )

        # Separate encoders for latent and condition inputs

        self.latent_encoder = nn.Linear(
            latent_dim,
            n_qubits
        )

        self.condition_encoder = nn.Linear(
            2,
            n_qubits
        )

        # Trainable quantum parameters

        self.weights = nn.Parameter(
            0.1 * torch.randn(
                n_layers,
                n_qubits,
                2
            )
        )

        # Quantum probabilities (4)
        # + normalized conditions (2)

        self.readout = nn.Sequential(
            nn.Linear(6, 32),
            nn.Tanh(),
            nn.Linear(32, 5)
        )

        device = qml.device(
            "default.qubit",
            wires=n_qubits
        )

        @qml.qnode(
            device,
            interface="torch",
            diff_method="best"
        )
        def circuit(z_angles, condition_angles, weights):

            for wire in range(n_qubits):

                qml.RY(
                    z_angles[wire],
                    wires=wire
                )

                qml.RX(
                    condition_angles[wire],
                    wires=wire
                )

            for layer in range(n_layers):

                for wire in range(n_qubits):

                    qml.RY(
                        weights[layer, wire, 0],
                        wires=wire
                    )

                    qml.RZ(
                        weights[layer, wire, 1],
                        wires=wire
                    )

                # CNOT removed for no-entanglement ablation

            return qml.probs(
                wires=[0, 1]
            )

        self.circuit = circuit

    def normalized_conditions(self, c):

        return (
            (c - self.condition_center)
            / self.condition_scale
        ).clamp(-4.0, 4.0)

    def quantum_features(self, z, c):

        if (
            z.ndim != 2
            or z.shape[1] != self.latent_dim
        ):
            raise ValueError(
                "Invalid latent input shape."
            )

        if c.shape != (z.shape[0], 2):
            raise ValueError(
                "Invalid condition input shape."
            )

        c_scaled = self.normalized_conditions(c)

        z_angles = math.pi * torch.tanh(
            self.latent_encoder(z)
        )

        c_angles = math.pi * torch.tanh(
            self.condition_encoder(c_scaled)
        )

        probabilities = torch.stack([
            self.circuit(
                z_row,
                c_row,
                self.weights
            )
            for z_row, c_row in zip(
                z_angles,
                c_angles
            )
        ]).to(dtype=z.dtype)

        return probabilities, c_scaled

    def forward(self, z, c):

        probabilities, c_scaled = (
            self.quantum_features(z, c)
        )

        features = torch.cat(
            [probabilities, c_scaled],
            dim=1
        )

        outputs = self.readout(features)

        family_weights = F.softmax(
            outputs[:, :2],
            dim=1
        )

        alpha = torch.sigmoid(
            outputs[:, 2:3]
        )

        beta = torch.sigmoid(
            outputs[:, 3:4]
        )

        theta_norm = torch.sigmoid(
            outputs[:, 4:5]
        )

        w_pir = family_weights[:, 0:1]
        w_probe = family_weights[:, 1:2]

        masked_policy = torch.cat(
            [
                w_pir,
                w_probe,
                w_pir * alpha,
                w_pir * beta,
                w_probe * theta_norm
            ],
            dim=1
        )

        return {
            "masked_policy": masked_policy,
            "family_weights": family_weights,
            "alpha": alpha,
            "beta": beta,
            "theta_norm": theta_norm,
            "theta_E_rad": (
                math.pi / 4
            ) * theta_norm
        }


if __name__ == "__main__":

    torch.manual_seed(42)

    generator = ConditionalQuantumGeneratorV4NoEntanglement()

    z = torch.randn(2, 16)

    conditions = torch.tensor(
        [
            [0.05, 0.008],
            [0.11, 0.016]
        ],
        dtype=torch.float32
    )

    result = generator(z, conditions)

    loss = result["masked_policy"].square().mean()

    loss.backward()

    print("V4 Generator Test")
    print(
        "Policy shape:",
        result["masked_policy"].shape
    )
    print(
        "Quantum gradient available:",
        generator.weights.grad is not None
    )
    print("Test completed!")
