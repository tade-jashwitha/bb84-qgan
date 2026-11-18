"""Differentiable physical objective for corrected QGAN training."""

import torch
import torch.nn.functional as F


def binary_entropy(p):
    p = p.clamp(1e-7, 1.0 - 1e-7)

    return (
        -p * torch.log2(p)
        -(1.0 - p) * torch.log2(1.0 - p)
    )


def physical_objective(output, condition, qber_target):
    """Compute physical information and feasibility terms.

    Information assumptions:
    - PIR: ideal interception record, I = alpha/2.
    - Controlled probe: optimal Z-state measurement,
      zero X-basis ancilla information.
    - Uniform BB84 basis selection.

    The hard forward pass follows the selected family.
    A straight-through estimator supplies gradients
    through the family weights.
    """

    weights = output["family_weights"]

    alpha = output["alpha"].reshape(-1, 1)

    theta = output["theta_E_rad"].reshape(-1, 1)

    noise = condition[:, 1:2]

    target = qber_target.reshape(-1, 1)

    # Straight-through family selection.
    selected = F.one_hot(
        weights.argmax(dim=1),
        num_classes=2
    ).to(weights.dtype)

    family_gate = (
        selected
        + weights
        - weights.detach()
    )

    # PIR: ideal per-sifted-bit information.
    info_pir = alpha / 2.0

    # Controlled-rotation probe:
    # achievable information per sifted bit.
    p_error = (
        1.0 - torch.sin(theta)
    ) / 2.0

    info_probe = 0.5 * (
        1.0 - binary_entropy(p_error)
    )

    # Correct physical disturbances.
    d_pir = alpha / 4.0

    d_probe = (
        1.0 - torch.cos(theta)
    ) / 4.0

    information = (
        family_gate[:, 0:1] * info_pir
        + family_gate[:, 1:2] * info_probe
    )

    disturbance = (
        family_gate[:, 0:1] * d_pir
        + family_gate[:, 1:2] * d_probe
    )

    # Existing calibrated-noise approximation.
    predicted_qber = (
        noise
        + disturbance
        - 2.0 * noise * disturbance
    )

    feasibility_penalty = (
        F.relu(
            predicted_qber - target
        ) / 0.05
    ).square().mean()

    return {
        "information": information.mean(),
        "predicted_qber": predicted_qber.mean(),
        "feasibility_penalty": feasibility_penalty,
        "selected_family": selected,
    }
