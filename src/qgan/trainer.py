
import torch
import torch.nn as nn

from src.qgan.quantum_generator import ConditionalQuantumGenerator
from src.cgan.models import ConditionalDiscriminator


class QGANTrainer:
    """Hybrid quantum-classical GAN trainer."""

    def __init__(self, generator, discriminator,
                 lr_g=1e-3, lr_d=2e-4):

        self.generator = generator
        self.discriminator = discriminator

        self.optimizer_G = torch.optim.Adam(
            generator.parameters(), lr=lr_g
        )

        self.optimizer_D = torch.optim.Adam(
            discriminator.parameters(), lr=lr_d
        )

        self.criterion = nn.BCEWithLogitsLoss()

    def train_step(self, real_policies, conditions):
        batch_size = real_policies.shape[0]
        latent_dim = self.generator.latent_dim

        # Train discriminator
        self.optimizer_D.zero_grad()

        real_logits = self.discriminator(
            real_policies, conditions
        )

        loss_real = self.criterion(
            real_logits,
            torch.ones_like(real_logits)
        )

        z = torch.randn(batch_size, latent_dim)
        fake = self.generator(z, conditions)["masked_policy"]

        fake_logits = self.discriminator(
            fake.detach(), conditions
        )

        loss_fake = self.criterion(
            fake_logits,
            torch.zeros_like(fake_logits)
        )

        loss_d = loss_real + loss_fake
        loss_d.backward()
        self.optimizer_D.step()

        # Train quantum generator
        self.optimizer_G.zero_grad()

        z = torch.randn(batch_size, latent_dim)
        fake = self.generator(z, conditions)["masked_policy"]

        logits = self.discriminator(fake, conditions)

        loss_g = self.criterion(
            logits,
            torch.ones_like(logits)
        )

        loss_g.backward()
        self.optimizer_G.step()

        return {
            "loss_d": loss_d.item(),
            "loss_g": loss_g.item()
        }


if __name__ == "__main__":
    torch.manual_seed(42)

    generator = ConditionalQuantumGenerator()
    discriminator = ConditionalDiscriminator()

    trainer = QGANTrainer(generator, discriminator)

    # Synthetic data for an initial training smoke test
    conditions = torch.rand(4, 2)

    family = torch.randint(0, 2, (4,))
    real_policies = torch.zeros(4, 5)

    for i in range(4):
        if family[i] == 0:
            real_policies[i, 0] = 1.0
            real_policies[i, 2] = 0.3
            real_policies[i, 3] = 0.5
        else:
            real_policies[i, 1] = 1.0
            real_policies[i, 4] = 0.2

    metrics = trainer.train_step(
        real_policies, conditions
    )

    print("QGAN Training Test")
    print("Discriminator Loss:", metrics["loss_d"])
    print("Generator Loss:", metrics["loss_g"])
    print("Training step completed successfully!")
