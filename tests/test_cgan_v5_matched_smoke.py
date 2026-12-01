"""CPU smoke test for the V5-matched classical baseline objective."""
import unittest

import torch

from experiments.train_cgan_v5_matched import make_models, generator_objective


class FixedTarget:
    def get_target(self, budget):
        return 0.03


class MatchedCGANSmokeTest(unittest.TestCase):
    def test_classical_generator_supports_physical_v5_loss_and_gradients(self):
        torch.manual_seed(7)
        generator, discriminator = make_models(seed=7)
        conditions = torch.tensor([[0.05, 0.01], [0.08, 0.02], [0.11, 0.03]])
        real = torch.zeros((3, 5), dtype=torch.float32)
        loss, metrics = generator_objective(
            generator, discriminator, real, conditions, FixedTarget(), {}
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(metrics["information"]))
        self.assertTrue(torch.isfinite(metrics["feasibility_penalty"]))
        self.assertTrue(any(p.grad is not None for p in generator.parameters()))
        self.assertEqual(generator.latent_dim, 16)


if __name__ == "__main__":
    unittest.main()
