
import torch
import torch.nn as nn
import torch.nn.functional as F


class QGANTrainerV3:
    """
    Feasibility-aware hybrid QGAN trainer.

    Generator objective:
        adversarial loss
        + policy matching loss
        + disturbance constraint penalty

    The disturbance penalty is a differentiable
    approximation, not an exact BB84 feasibility test.
    """

    def __init__(
        self,
        generator,
        discriminator,
        lr_g=1e-3,
        lr_d=2e-4,
        policy_weight=0.5,
        feasibility_weight=2.0,
        safety_margin=0.015,
    ):
        self.generator = generator
        self.discriminator = discriminator

        self.policy_weight = policy_weight
        self.feasibility_weight = feasibility_weight
        self.safety_margin = safety_margin

        self.optimizer_G = torch.optim.Adam(
            generator.parameters(),
            lr=lr_g,
        )

        self.optimizer_D = torch.optim.Adam(
            discriminator.parameters(),
            lr=lr_d,
        )

        self.criterion = nn.BCEWithLogitsLoss()

    def calculate_feasibility_loss(
        self,
        output,
        conditions,
    ):
        """
        Penalize predicted QBER violations.

        conditions[:, 0] = QBER budget
        conditions[:, 1] = estimated channel noise

        Both attack families are penalized separately
        before weighting by family probabilities.
        """

        q_budget = conditions[:, 0:1]
        gamma_hat = conditions[:, 1:2]

        family_weights = output["family_weights"]

        w_pir = family_weights[:, 0:1]
        w_probe = family_weights[:, 1:2]

        alpha = output["alpha"]
        theta = output["theta_E_rad"]

        # Analytical attack disturbances
        d_pir = alpha / 4.0
        d_probe = torch.sin(theta) ** 2

        # Approximate compounded total QBER
        q_pir = (
            gamma_hat
            + d_pir
            - 2.0 * gamma_hat * d_pir
        )

        q_probe = (
            gamma_hat
            + d_probe
            - 2.0 * gamma_hat * d_probe
        )

        # Allow a margin for finite-sample uncertainty.
        safe_budget = torch.clamp(
            q_budget - self.safety_margin,
            min=0.0,
        )

        # Penalize violations for each attack family
        violation_pir = F.relu(q_pir - safe_budget)
        violation_probe = F.relu(q_probe - safe_budget)

        # Scale squared errors to avoid tiny gradients.
        scale = 0.05

        penalty = (
            w_pir * (violation_pir / scale) ** 2
            + w_probe * (violation_probe / scale) ** 2
        )

        return penalty.mean()

    def train_step(
        self,
        real_policies,
        conditions,
    ):
        batch_size = real_policies.shape[0]
        latent_dim = self.generator.latent_dim

        # ---------------------------------
        # Step 1: Train discriminator
        # ---------------------------------

        self.optimizer_D.zero_grad()

        real_logits = self.discriminator(
            real_policies,
            conditions,
        )

        loss_real = self.criterion(
            real_logits,
            torch.ones_like(real_logits),
        )

        z = torch.randn(
            batch_size,
            latent_dim,
            device=conditions.device,
        )

        fake = self.generator(
            z,
            conditions,
        )["masked_policy"]

        fake_logits = self.discriminator(
            fake.detach(),
            conditions,
        )

        loss_fake = self.criterion(
            fake_logits,
            torch.zeros_like(fake_logits),
        )

        loss_d = loss_real + loss_fake

        loss_d.backward()
        self.optimizer_D.step()

        # ---------------------------------
        # Step 2: Train quantum generator
        # ---------------------------------

        self.optimizer_G.zero_grad()

        z = torch.randn(
            batch_size,
            latent_dim,
            device=conditions.device,
        )

        output = self.generator(
            z,
            conditions,
        )

        fake = output["masked_policy"]

        logits = self.discriminator(
            fake,
            conditions,
        )

        adversarial_loss = self.criterion(
            logits,
            torch.ones_like(logits),
        )

        policy_loss = F.mse_loss(
            fake,
            real_policies,
        )

        feasibility_loss = (
            self.calculate_feasibility_loss(
                output,
                conditions,
            )
        )

        loss_g = (
            adversarial_loss
            + self.policy_weight * policy_loss
            + self.feasibility_weight * feasibility_loss
        )

        loss_g.backward()
        self.optimizer_G.step()

        return {
            "loss_d": loss_d.item(),
            "loss_g": loss_g.item(),
            "loss_adversarial": adversarial_loss.item(),
            "loss_policy": policy_loss.item(),
            "loss_feasibility": feasibility_loss.item(),
        }


if __name__ == "__main__":
    from src.qgan.quantum_generator import (
        ConditionalQuantumGenerator,
    )
    from src.cgan.models import ConditionalDiscriminator

    torch.manual_seed(42)

    generator = ConditionalQuantumGenerator()
    discriminator = ConditionalDiscriminator()

    trainer = QGANTrainerV3(
        generator,
        discriminator,
    )

    # Synthetic smoke test only
    conditions = torch.tensor(
        [
            [0.05, 0.02],
            [0.11, 0.01],
            [0.05, 0.03],
            [0.11, 0.04],
        ],
        dtype=torch.float32,
    )

    real_policies = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0, 0.10],
            [0.0, 1.0, 0.0, 0.0, 0.20],
            [0.0, 1.0, 0.0, 0.0, 0.05],
            [0.0, 1.0, 0.0, 0.0, 0.15],
        ],
        dtype=torch.float32,
    )

    metrics = trainer.train_step(
        real_policies,
        conditions,
    )

    print("QGAN V3 training smoke test")
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")

    print("QGAN V3 smoke test completed!")
