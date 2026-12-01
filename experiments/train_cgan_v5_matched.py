"""Train a classical generator under the QGAN V5 physical-objective protocol.

This is a separate, scratch-initialized baseline. It deliberately leaves all
existing checkpoints and training scripts untouched.
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Support direct invocation as ``python experiments/train_cgan_v5_matched.py``.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cgan.dataset import create_dataloaders
from src.cgan.models import ConditionalDiscriminator, ConditionalGenerator
from src.qgan.physical_objective_v5 import physical_objective
from experiments.evaluate_qgan_v3_wilson_controlled import BudgetDecoder
from experiments.train_qgan_v5_physical import validate, wilson_targets


def make_models(seed=42):
    """Create the existing CGAN and V5-matched discriminator from scratch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = ConditionalGenerator(
        latent_dim=16, condition_dim=2, hidden_dims=[128, 128]
    )
    discriminator = ConditionalDiscriminator()
    return generator, discriminator


def generator_objective(generator, discriminator, real, conditions, decoder, cache):
    """Return the V5 generator loss and its physical-objective diagnostics."""
    n = len(conditions)
    target = wilson_targets(conditions, decoder, cache)
    output = generator(torch.randn(n, generator.latent_dim), conditions)
    policy = output["masked_policy"]
    adversarial = F.binary_cross_entropy_with_logits(
        discriminator(policy, conditions),
        torch.ones((n, 1), dtype=policy.dtype, device=policy.device),
    )
    matching = F.mse_loss(policy, real)
    measures = physical_objective(output, conditions, target)
    loss = (
        adversarial + 0.1 * matching
        + 2.0 * measures["feasibility_penalty"]
        - 2.0 * measures["information"]
    )
    return loss, measures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="results/full_training_dataset_v2.json")
    parser.add_argument("--output-dir", default="checkpoints/cgan_v5_matched_run1")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("epochs and batch-size must be positive")
    if min(args.max_train_batches, args.max_val_batches) < 0:
        parser.error("batch limits cannot be negative")
    out = Path(args.output_dir)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite: {out}")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    loaders = create_dataloaders(args.dataset, batch_size=args.batch_size)
    if not len(loaders["train_dataset"]) or not len(loaders["val_dataset"]):
        raise RuntimeError("Training or validation split is empty")

    generator, discriminator = make_models()
    decoder = BudgetDecoder(
        generator, mode="wilson", n_design=475, pass_probability=0.95
    )
    cache = {}
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=2e-4)
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=2e-4)
    bce = nn.BCEWithLogitsLoss()
    out.mkdir(parents=True, exist_ok=False)

    for epoch in range(1, args.epochs + 1):
        generator.train()
        discriminator.train()
        totals = np.zeros(5)
        updates = 0
        for i, batch in enumerate(loaders["train"], 1):
            if args.max_train_batches and i > args.max_train_batches:
                break
            real, conditions = batch["policy"].float(), batch["condition"].float()
            n = len(conditions)

            optimizer_d.zero_grad()
            with torch.no_grad():
                fake = generator(torch.randn(n, generator.latent_dim), conditions)["masked_policy"]
            loss_d = (
                bce(discriminator(real, conditions), torch.ones((n, 1)))
                + bce(discriminator(fake, conditions), torch.zeros((n, 1)))
            )
            loss_d.backward()
            optimizer_d.step()

            discriminator.requires_grad_(False)
            optimizer_g.zero_grad()
            loss_g, measures = generator_objective(
                generator, discriminator, real, conditions, decoder, cache
            )
            if not torch.isfinite(loss_g):
                raise RuntimeError("Non-finite generator loss")
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)
            optimizer_g.step()
            discriminator.requires_grad_(True)
            totals += [
                loss_g.item(), loss_d.item(), measures["information"].item(),
                measures["feasibility_penalty"].item(), 0.0,
            ]
            updates += 1
        if not updates:
            raise RuntimeError("Training loader yielded no batches")
        train = totals / updates
        val = validate(generator, loaders["val"], decoder, cache, args.max_val_batches)
        checkpoint = {
            "epoch": epoch,
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "optimizer_g_state_dict": optimizer_g.state_dict(),
            "optimizer_d_state_dict": optimizer_d.state_dict(),
            "training_method": "V5-matched physical objective; classical generator scratch init",
            "dataset_path": args.dataset,
            "batch_size": args.batch_size,
            "train_updates": updates,
            "n_design": 475,
            "pass_probability": 0.95,
            "seed": 42,
        }
        torch.save(checkpoint, out / f"cgan_v5_matched_epoch_{epoch:03d}.pt")
        print(
            f"Epoch {epoch}/{args.epochs}: G={train[0]:.4f} D={train[1]:.4f} "
            f"train_I={train[2]:.5f} train_penalty={train[3]:.5f} "
            f"val_I={val[0]:.5f} val_QBER={val[1]:.2%} val_penalty={val[2]:.5f}"
        )


if __name__ == "__main__":
    main()
