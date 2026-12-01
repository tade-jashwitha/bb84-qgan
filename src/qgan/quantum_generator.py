
import pennylane as qml
import numpy as np


class QuantumGenerator:
    """Simple parameterized quantum generator."""

    def __init__(self, n_qubits=2, n_layers=2):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.device = qml.device(
            "default.qubit", wires=n_qubits
        )

        @qml.qnode(self.device)
        def circuit(weights, inputs):
            for i in range(n_qubits):
                qml.RY(inputs[i], wires=i)

            for layer in range(n_layers):
                for i in range(n_qubits):
                    qml.RY(weights[layer, i], wires=i)
                    qml.RZ(weights[layer, i], wires=i)

                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])

            return qml.probs(
                wires=range(n_qubits)
            )

        self.circuit = circuit
        self.weights = np.random.uniform(
            0, 2 * np.pi, (n_layers, n_qubits)
        )

    def generate(self, inputs):
        inputs = np.asarray(inputs, dtype=float)

        if inputs.shape != (self.n_qubits,):
            raise ValueError(
                f"Expected {self.n_qubits} inputs"
            )

        return self.circuit(self.weights, inputs)


if __name__ == "__main__":
    generator = QuantumGenerator()

    output = generator.generate([0.2, 0.5])

    print("Quantum Generator Output:")
    print(output)
    print("Total probability:", np.sum(output))








import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConditionalQuantumGenerator(nn.Module):
    """Trainable hybrid quantum-classical BB84 policy generator."""

    def __init__(self, latent_dim=16, n_qubits=2, n_layers=2):
        super().__init__()

        if n_qubits != 2:
            raise ValueError("This prototype uses exactly 2 qubits.")

        self.latent_dim = latent_dim
        self.condition_dim = 2

        self.encoder = nn.Linear(latent_dim + 2, n_qubits)

        self.weights = nn.Parameter(
            0.1 * torch.randn(n_layers, n_qubits, 2)
        )

        self.readout = nn.Linear(4, 5)

        device = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(device, interface="torch", diff_method="best")
        def circuit(angles, weights):
            for i in range(n_qubits):
                qml.RY(angles[i], wires=i)

            for layer in range(n_layers):
                for i in range(n_qubits):
                    qml.RY(weights[layer, i, 0], wires=i)
                    qml.RZ(weights[layer, i, 1], wires=i)

                qml.CNOT(wires=[0, 1])

            return qml.probs(wires=[0, 1])

        self.circuit = circuit

    def forward(self, z, c):
        if z.ndim != 2 or z.shape[1] != self.latent_dim:
            raise ValueError("Invalid latent input shape.")
        if c.shape != (z.shape[0], 2):
            raise ValueError("Invalid condition input shape.")

        x = torch.cat([z, c], dim=1)
        angles = math.pi * torch.tanh(self.encoder(x))

        probabilities = torch.stack([
            self.circuit(row, self.weights)
            for row in angles
        ]).to(dtype=z.dtype)

        outputs = self.readout(probabilities)

        family_weights = F.softmax(outputs[:, :2], dim=1)
        alpha = torch.sigmoid(outputs[:, 2:3])
        beta = torch.sigmoid(outputs[:, 3:4])
        theta_norm = torch.sigmoid(outputs[:, 4:5])

        w_pir = family_weights[:, 0:1]
        w_probe = family_weights[:, 1:2]

        masked_policy = torch.cat([
            w_pir,
            w_probe,
            w_pir * alpha,
            w_pir * beta,
            w_probe * theta_norm
        ], dim=1)

        return {
            "masked_policy": masked_policy,
            "family_weights": family_weights,
            "alpha": alpha,
            "beta": beta,
            "theta_norm": theta_norm,
            "theta_E_rad": (math.pi / 4) * theta_norm
        }


def test_trainable_generator():
    model = ConditionalQuantumGenerator()

    z = torch.randn(2, 16)
    c = torch.tensor([
        [0.08, 0.02],
        [0.10, 0.05]
    ], dtype=torch.float32)

    result = model(z, c)

    loss = result["masked_policy"].square().mean()
    loss.backward()

    print("Masked policy shape:", result["masked_policy"].shape)
    print("Loss:", loss.item())
    print("Quantum gradient:", model.weights.grad)
    print(
        "Gradient valid:",
        model.weights.grad is not None
        and torch.isfinite(model.weights.grad).all().item()
    )


if __name__ == "__main__":
    test_trainable_generator()
