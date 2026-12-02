# ============================================================
# BB84-QGAN: Hybrid Quantum-Classical Generator (Version 4)
# ============================================================
#
# Architecture:
#   Latent vector (16) + Condition vector (2)
#                       |
#              Classical Encoders
#                       |
#              Four Rotation Angles
#                       |
#         Parameterized Quantum Circuit
#          (2 Qubits and 14 Gates)
#                       |
#            Four Quantum Probabilities
#                       |
#          Concatenate with Conditions
#                       |
#           Classical Readout (6-32-5)
#                       |
#           Five-Dimensional Output
#
# Total trainable parameters: 437
# ============================================================


# Import mathematical functions and constants such as pi.
import math

# PennyLane provides quantum circuit simulation.
import pennylane as qml

# PyTorch provides tensor operations and automatic differentiation.
import torch

# Neural network layers and trainable parameters.
import torch.nn as nn

# Neural network functions such as Softmax.
import torch.nn.functional as F


class ConditionalQuantumGeneratorV4(nn.Module):
    """
    Condition-sensitive hybrid quantum-classical
    generator for adaptive BB84 attack policies.

    Combines classical neural networks with a
    parameterized two-qubit quantum circuit.
    """

    def __init__(
        self,
        latent_dim=16,
        n_qubits=2,
        n_layers=2
    ):

        # Initialize the parent PyTorch neural network class.
        super().__init__()

        # This architecture is specifically designed for two qubits.
        # Two qubits produce 2^2 = 4 computational-basis probabilities.
        # The classical readout expects these four probabilities.
        if n_qubits != 2:
            raise ValueError(
                "V4 currently supports exactly 2 qubits."
            )

        # Store architectural hyperparameters.
        self.latent_dim = latent_dim
        self.condition_dim = 2
        self.n_qubits = n_qubits
        self.n_layers = n_layers

        # ====================================================
        # SECTION 1: CONDITION NORMALIZATION
        # ====================================================
        #
        # The condition vector contains two numerical features:
        # c = [QBER budget, estimated background noise]
        #
        # Normalization formula:
        #
        # c_scaled = (c - center) / scale
        #
        # register_buffer() stores fixed model constants.
        # Buffers are saved in the model state but are not
        # updated by the optimizer.

        self.register_buffer(
            "condition_center",
            torch.tensor([0.08, 0.02])
        )

        self.register_buffer(
            "condition_scale",
            torch.tensor([0.03, 0.02])
        )

        # ====================================================
        # SECTION 2: CLASSICAL INPUT ENCODERS
        # ====================================================
        #
        # Quantum rotation gates require angles as inputs.
        # Therefore, classical numerical features must first
        # be converted into suitable rotation angles.
        #
        # Two separate encoders are used:
        #   Latent encoder:    16 -> 2
        #   Condition encoder:  2 -> 2

        # Latent encoder transforms 16 random features into
        # two intermediate values for RY rotation encoding.
        #
        # Trainable parameters:
        # (16 * 2) + 2 biases = 34

        self.latent_encoder = nn.Linear(
            latent_dim,
            n_qubits
        )

        # Condition encoder transforms two condition features
        # into two intermediate values for RX rotation encoding.
        #
        # Trainable parameters:
        # (2 * 2) + 2 biases = 6

        self.condition_encoder = nn.Linear(
            2,
            n_qubits
        )

        # Total classical encoder parameters:
        # 34 + 6 = 40

        # ====================================================
        # SECTION 3: TRAINABLE QUANTUM PARAMETERS
        # ====================================================
        #
        # Weight tensor dimensions:
        #
        #   (number of layers, number of qubits, rotations)
        #
        # Each qubit contains two parameterized rotations
        # in every variational layer:
        #
        #   Index 0 -> RY rotation
        #   Index 1 -> RZ rotation
        #
        # Default tensor shape = (2, 2, 2)
        #
        # Total stored variational parameters:
        # 2 layers * 2 qubits * 2 rotations = 8

        # torch.randn() generates standard normal random values.
        # Multiplication by 0.1 gives small initial rotation angles.
        #
        # nn.Parameter() registers the tensor as trainable.

        self.weights = nn.Parameter(
            0.1 * torch.randn(
                n_layers,
                n_qubits,
                2
            )
        )

        # ====================================================
        # SECTION 4: CLASSICAL PROBABILITY READOUT
        # ====================================================
        #
        # The quantum circuit produces four probabilities:
        #
        #   [P(00), P(01), P(10), P(11)]
        #
        # These probabilities are concatenated with the two
        # normalized condition features.
        #
        # Total readout inputs = 4 + 2 = 6
        #
        # Readout architecture:
        #
        #   6 -> 32 -> 5

        self.readout = nn.Sequential(

            # First Linear transformation:
            # y = W1*x + b1
            #
            # Parameters = (6 * 32) + 32 = 224
            nn.Linear(6, 32),

            # Tanh introduces nonlinearity.
            # Its mathematical output range is (-1, 1).
            nn.Tanh(),

            # Second Linear transformation:
            # y = W2*h + b2
            #
            # Parameters = (32 * 5) + 5 = 165
            nn.Linear(32, 5)
        )

        # Total classical readout parameters:
        # 224 + 165 = 389
        #
        # Total generator parameters:
        # Encoders + Quantum weights + Readout
        # 40 + 8 + 389 = 437

        # ====================================================
        # SECTION 5: QUANTUM SIMULATION DEVICE
        # ====================================================

        # Create a PennyLane statevector simulator.
        #
        # default.qubit simulates quantum operations on
        # classical hardware, not physical quantum hardware.

        device = qml.device(
            "default.qubit",
            wires=n_qubits
        )

        # QNode connects the quantum circuit function
        # to the PennyLane simulation device.
        #
        # interface="torch":
        # Integrates the quantum circuit with PyTorch.
        #
        # diff_method="best":
        # Allows PennyLane to select a supported
        # differentiation method automatically.

        @qml.qnode(
            device,
            interface="torch",
            diff_method="best"
        )
        def circuit(z_angles, condition_angles, weights):
            """
            Two-qubit parameterized quantum circuit.

            Default architecture:
                Input encoding       = 4 gates
                Variational layer 1  = 5 gates
                Variational layer 2  = 5 gates

            Total gate operations    = 14

            Returns:
                Four computational-basis probabilities.
            """

            # ================================================
            # STAGE 1: QUANTUM INPUT ENCODING
            # ================================================
            #
            # Both qubits initially start in |0>.
            #
            # Combined initial state:
            #
            # |psi_initial> = |00>
            #
            # Each qubit receives:
            #   One RY gate for latent encoding.
            #   One RX gate for condition encoding.

            for wire in range(n_qubits):

                # RY rotates the quantum state around
                # the Y-axis of the Bloch sphere.
                #
                # Mathematical representation:
                #
                # RY(t) = [[cos(t/2), -sin(t/2)],
                #          [sin(t/2),  cos(t/2)]]
                #
                # RY introduces latent information into
                # the quantum state through angle encoding.

                qml.RY(
                    z_angles[wire],
                    wires=wire
                )

                # RX rotates the state around the X-axis.
                #
                # Mathematical representation:
                #
                # RX(t) = [[cos(t/2), -i*sin(t/2)],
                #          [-i*sin(t/2), cos(t/2)]]
                #
                # RX introduces condition information
                # into the quantum state.

                qml.RX(
                    condition_angles[wire],
                    wires=wire
                )

            # Total input encoding gates:
            # 2 RY + 2 RX = 4 gates

            # ================================================
            # STAGE 2: VARIATIONAL QUANTUM LAYERS
            # ================================================
            #
            # Variational layers perform successive
            # parameterized quantum transformations.
            #
            # Each layer contains:
            #   2 RY gates
            #   2 RZ gates
            #   1 CNOT gate
            #
            # Total = 5 gates per layer

            for layer in range(n_layers):

                # Apply trainable rotations to each qubit.
                for wire in range(n_qubits):

                    # Trainable RY rotation.
                    #
                    # weights[layer, wire, 0] selects
                    # the RY angle for the selected
                    # layer and qubit.

                    qml.RY(
                        weights[layer, wire, 0],
                        wires=wire
                    )

                    # Trainable RZ rotation.
                    #
                    # RZ rotates the quantum state around
                    # the Z-axis of the Bloch sphere.
                    #
                    # RZ(t) = [[exp(-i*t/2), 0],
                    #          [0, exp(i*t/2)]]
                    #
                    # It changes relative quantum phases,
                    # which can affect later interference.
                    #
                    # weights[layer, wire, 1] selects
                    # the RZ rotation parameter.

                    qml.RZ(
                        weights[layer, wire, 1],
                        wires=wire
                    )

                # CNOT is a two-qubit controlled-NOT gate.
                #
                # Qubit 0 -> Control qubit
                # Qubit 1 -> Target qubit
                #
                # It enables joint quantum transformations
                # and potential entanglement between qubits.
                #
                # CNOT has no trainable rotation parameter.

                qml.CNOT(
                    wires=[0, 1]
                )

            # Total default quantum gate count:
            #
            # Encoding:  4 gates
            # Layer 1:   5 gates
            # Layer 2:   5 gates
            #
            # Total: 4 + 5 + 5 = 14 gates
            #
            # Gate distribution:
            # RY   = 6
            # RX   = 2
            # RZ   = 4
            # CNOT = 2

            # Note:
            # The final layer's two RZ rotations do not
            # change the final computational-basis
            # probabilities because only CNOT follows them.
            # They are retained in the original architecture.

            # ================================================
            # STAGE 3: QUANTUM PROBABILITY OUTPUT
            # ================================================
            #
            # The final state contains four amplitudes:
            #
            # |psi> = a00|00> + a01|01>
            #       + a10|10> + a11|11>
            #
            # Born's rule converts amplitudes into
            # probabilities:
            #
            # P(i) = |a_i|^2
            #
            # Output:
            # [P(00), P(01), P(10), P(11)]
            #
            # All probabilities sum to one.
            #
            # With the default analytic simulator setting,
            # these are calculated probabilities rather
            # than randomly sampled measurement outcomes.

            return qml.probs(
                wires=[0, 1]
            )

        # Store the QNode as a generator attribute.
        self.circuit = circuit

    # ========================================================
    # SECTION 6: NORMALIZE CONDITION FEATURES
    # ========================================================

    def normalized_conditions(self, c):
        """
        Normalize the two condition features using
        fixed center and scale constants.

        Input shape:  (B, 2)
        Output shape: (B, 2)

        B represents the batch size.
        """

        # Mathematical formula:
        #
        # c_scaled = clip((c - center) / scale, -4, 4)
        #
        # Subtracting the center shifts the input.
        # Dividing by the scale adjusts its magnitude.
        # Clipping prevents extremely large scaled values.

        return (
            (c - self.condition_center)
            / self.condition_scale
        ).clamp(-4.0, 4.0)

    # ========================================================
    # SECTION 7: QUANTUM FEATURE EXTRACTION
    # ========================================================

    def quantum_features(self, z, c):
        """
        Converts classical inputs into quantum rotation
        angles and executes the quantum circuit.

        Inputs:
            z: Latent vector      (B, 16)
            c: Condition vector   (B, 2)

        Returns:
            probabilities:        (B, 4)
            c_scaled:             (B, 2)
        """

        # Validate the latent input.
        #
        # z must be a two-dimensional tensor containing
        # latent_dim features for each sample.

        if (
            z.ndim != 2
            or z.shape[1] != self.latent_dim
        ):
            raise ValueError(
                "Invalid latent input shape."
            )

        # Validate the condition input.
        #
        # Every latent sample must have exactly two
        # corresponding condition features.

        if c.shape != (z.shape[0], 2):
            raise ValueError(
                "Invalid condition input shape."
            )

        # Normalize the condition vector.
        c_scaled = self.normalized_conditions(c)

        # Encode latent features into two rotation angles.
        #
        # Mathematical formula:
        #
        # phi_z = pi * tanh(W_z*z + b_z)
        #
        # Linear layer: 16 -> 2
        # Tanh bounds the intermediate values.
        # Multiplication by pi scales the angles
        # into the interval (-pi, pi).
        #
        # Output shape: (B, 2)

        z_angles = math.pi * torch.tanh(
            self.latent_encoder(z)
        )

        # Encode normalized condition features into
        # two additional rotation angles.
        #
        # Mathematical formula:
        #
        # phi_c = pi * tanh(W_c*c_scaled + b_c)
        #
        # Output shape: (B, 2)

        c_angles = math.pi * torch.tanh(
            self.condition_encoder(c_scaled)
        )

        # Execute the quantum circuit for every sample.
        #
        # zip() pairs the latent angles and condition
        # angles belonging to the same sample.
        #
        # Every circuit call returns four probabilities.
        #
        # torch.stack() combines the individual probability
        # vectors into one batch tensor.
        #
        # .to(dtype=z.dtype) makes the probability tensor's
        # data type compatible with the classical inputs.
        #
        # Final probability tensor shape: (B, 4)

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

        # Return quantum features and normalized conditions.
        # Both are required by the classical readout.

        return probabilities, c_scaled

    # ========================================================
    # SECTION 8: COMPLETE GENERATOR FORWARD PASS
    # ========================================================

    def forward(self, z, c):
        """
        Executes the complete hybrid generator.

        Input:
            Latent vector    (B, 16)
            Condition vector (B, 2)

        Output:
            Dictionary containing the five-dimensional
            canonical representation and intermediate values.
        """

        # Obtain four quantum probabilities and two
        # normalized condition features.

        probabilities, c_scaled = (
            self.quantum_features(z, c)
        )

        # Concatenate quantum probabilities with
        # normalized conditions.
        #
        # Shape transformation:
        #
        # (B, 4) + (B, 2) -> (B, 6)
        #
        # The direct condition connection preserves
        # access to scenario context in the readout.

        features = torch.cat(
            [probabilities, c_scaled],
            dim=1
        )

        # Apply the classical readout neural network.
        #
        # Architecture: 6 -> 32 -> 5
        #
        # Mathematical formula:
        #
        # outputs = W2*tanh(W1*features + b1) + b2
        #
        # Output shape: (B, 5)

        outputs = self.readout(features)

        # ====================================================
        # SECTION 9: OUTPUT ACTIVATIONS
        # ====================================================
        #
        # The first two raw outputs represent family scores.
        # Softmax converts them into normalized weights.
        #
        # The remaining three outputs are numerical
        # components bounded using Sigmoid.

        # Softmax ensures that the two family weights
        # are non-negative and sum to one.

        family_weights = F.softmax(
            outputs[:, :2],
            dim=1
        )

        # Sigmoid converts each raw numerical output
        # into a bounded value.
        #
        # Sigmoid(x) = 1 / (1 + exp(-x))
        #
        # Each resulting tensor has shape (B, 1).

        alpha = torch.sigmoid(
            outputs[:, 2:3]
        )

        beta = torch.sigmoid(
            outputs[:, 3:4]
        )

        theta_norm = torch.sigmoid(
            outputs[:, 4:5]
        )

        # ====================================================
        # SECTION 10: CANONICAL OUTPUT REPRESENTATION
        # ====================================================
        #
        # Extract the two family weights separately.
        # Slicing preserves the two-dimensional tensor
        # shape (B, 1).

        w_pir = family_weights[:, 0:1]
        w_probe = family_weights[:, 1:2]

        # Construct the canonical five-dimensional
        # representation used by the research dataset
        # and conditional discriminator.
        #
        # Family-dependent weighting keeps the sample
        # representation consistent across model families.
        #
        # Output shape: (B, 5)
        #
        # Ordinary Softmax produces soft family weights;
        # this operation does not necessarily produce
        # a one-hot categorical output.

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

        # Return the final sample representation together
        # with intermediate outputs required by other
        # components of the research implementation.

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


# ============================================================
# SECTION 11: GENERATOR FUNCTIONAL TEST
# ============================================================
#
# This block executes only when the Python file is
# executed directly.
#
# Its purpose is to check forward-pass dimensions
# and the availability of quantum parameter gradients.
#
# This is not the complete GAN training procedure.

if __name__ == "__main__":

    # Set a random seed to support reproducible
    # initialization and random input generation.

    torch.manual_seed(42)

    # Initialize the hybrid quantum generator using
    # its default architectural hyperparameters.

    generator = ConditionalQuantumGeneratorV4()

    # Generate two random latent input samples.
    #
    # Batch size = 2
    # Latent dimension = 16
    # Tensor shape = (2, 16)

    z = torch.randn(2, 16)

    # Example condition tensor from the original test.
    #
    # Tensor shape = (2, 2)

    conditions = torch.tensor(
        [
            [0.05, 0.008],
            [0.11, 0.016]
        ],
        dtype=torch.float32
    )

    # Execute the complete generator forward pass.
    #
    # Expected final output shape: (2, 5)

    result = generator(z, conditions)

    # Construct a simple scalar test loss.
    #
    # This checks whether differentiation is possible.
    # It is not the complete research training objective.

    loss = result["masked_policy"].square().mean()

    # Calculate gradients with respect to
    # differentiable model parameters.

    loss.backward()

    # Display the functional test results.

    print("V4 Generator Test")

    # Verify the final output tensor dimensions.

    print(
        "Policy shape:",
        result["masked_policy"].shape
    )

    # Check whether the quantum weight gradient
    # tensor exists.
    #
    # This does not independently verify gradient
    # correctness or that every gradient is nonzero.

    print(
        "Quantum gradient available:",
        generator.weights.grad is not None
    )

    print("Test completed.")
