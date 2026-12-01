
import torch
import torch.nn as nn
import torch.nn.functional as F


class QGANTrainerV2:
    """Hybrid QGAN trainer with supervised policy matching."""

    def __init__(
        self,
        generator,
        discriminator,
        lr_g=1e-3,
        lr_d=2e-4,
        policy_weight=0.5,
    ):
        self.generator = generator
        self.discriminator = discriminator
        self.policy_weight = policy_weight

        self.optimizer_G = torch.optim.Adam(
            generator.parameters(),
            lr=lr_g,
        )

        self.optimizer_D = torch.optim.Adam(
            discriminator.parameters(),
            lr=lr_d,
        )

        self.criterion = nn.BCEWithLogitsLoss()

    def train_step(self, real_policies, conditions):
        batch_size = real_policies.shape[0]
        latent_dim = self.generator.latent_dim

        # --------------------------------
        # 1. Train discriminator
        # --------------------------------

        self.optimizer_D.zero_grad()

        real_logits = self.discriminator(
            real_policies,
            conditions,
        )

        loss_real = self.criterion(
            real_logits,
            torch.ones_like(real_logits),
        )

        z = torch.randn(batch_size, latent_dim)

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

        # --------------------------------
        # 2. Train improved QGAN generator
        # --------------------------------

        self.optimizer_G.zero_grad()

        z = torch.randn(batch_size, latent_dim)

        fake = self.generator(
            z,
            conditions,
        )["masked_policy"]

        logits = self.discriminator(
            fake,
            conditions,
        )

        adversarial_loss = self.criterion(
            logits,
            torch.ones_like(logits),
        )

        # Encourage feasible training-policy imitation
        policy_loss = F.mse_loss(
            fake,
            real_policies,
        )

        # Combined loss
        loss_g = (
            adversarial_loss
            + self.policy_weight * policy_loss
        )

        loss_g.backward()
        self.optimizer_G.step()

        return {
            "loss_d": loss_d.item(),
            "loss_g": loss_g.item(),
            "loss_adversarial": adversarial_loss.item(),
            "loss_policy": policy_loss.item(),
        }
