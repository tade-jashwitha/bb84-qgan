
"""Physical-objective hybrid QGAN fine-tuning; preserve original V4."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.cgan.dataset import create_dataloaders
from src.cgan.models import ConditionalDiscriminator
from experiments.evaluate_qgan_v4_controlled_joint import load_v4
from src.qgan.physical_objective_v5 import physical_objective
from experiments.evaluate_qgan_v3_wilson_controlled import BudgetDecoder


WARMSTART = Path(
    "checkpoints/qgan_v4_dataset_v2_run1/qgan_v4_epoch_010.pt"
)


def wilson_targets(conditions, decoder, cache):
    values = []

    for budget in conditions[:, 0].detach().cpu().tolist():
        key = round(float(budget), 6)

        if key not in cache:
            cache[key] = float(decoder.get_target(key))

        values.append(cache[key])

    return torch.tensor(
        values,
        dtype=conditions.dtype,
        device=conditions.device
    ).reshape(-1, 1)


def validate(generator, loader, decoder, cache, max_batches):
    generator.eval()

    rng = torch.Generator().manual_seed(2026)

    totals = np.zeros(3, dtype=float)
    count = 0

    with torch.no_grad():
        for i, batch in enumerate(loader, 1):

            if max_batches and i > max_batches:
                break

            conditions = batch["condition"].float()

            z = torch.randn(
                len(conditions),
                generator.latent_dim,
                generator=rng
            )

            measures = physical_objective(
                generator(z, conditions),
                conditions,
                wilson_targets(conditions, decoder, cache)
            )

            totals += len(conditions) * np.array([
                measures["information"].item(),
                measures["predicted_qber"].item(),
                measures["feasibility_penalty"].item()
            ])

            count += len(conditions)

    if count == 0:
        raise RuntimeError(
            "Validation loader yielded no batches"
        )

    return totals / count


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        default="results/full_training_dataset_v2.json"
    )

    parser.add_argument(
        "--output-dir",
        default="checkpoints/qgan_v5_physical_run1"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0
    )

    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=0
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error(
            "Epochs and batch size must be positive"
        )

    if args.max_train_batches < 0 or args.max_val_batches < 0:
        parser.error(
            "Batch limits cannot be negative"
        )

    output_dir = Path(args.output_dir)

    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}"
        )

    if not WARMSTART.is_file():
        raise FileNotFoundError(WARMSTART)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    loaders = create_dataloaders(
        args.dataset,
        batch_size=args.batch_size
    )

    if (
        len(loaders["train_dataset"]) == 0
        or len(loaders["val_dataset"]) == 0
    ):
        raise RuntimeError(
            "Training or validation split is empty"
        )

    # Load existing trained V4 generator.
    generator = load_v4()

    # Classical discriminator.
    discriminator = ConditionalDiscriminator()

    # Wilson-aware QBER targets.
    decoder = BudgetDecoder(
        generator,
        mode="wilson",
        n_design=475,
        pass_probability=0.95
    )

    cache = {}

    optimizer_g = torch.optim.Adam(
        generator.parameters(),
        lr=2e-4
    )

    optimizer_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=2e-4
    )

    bce = nn.BCEWithLogitsLoss()

    # Create a completely new checkpoint directory.
    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    print("\nQGAN V5 PHYSICAL FINE-TUNING")
    print("Warm start:", WARMSTART)
    print("New output directory:", output_dir)
    print("Old policy vectors: discriminator reference ONLY")
    print("Old information labels and surrogate: NOT USED")

    for epoch in range(1, args.epochs + 1):

        generator.train()
        discriminator.train()

        totals = np.zeros(5, dtype=float)
        n_batches = 0

        for i, batch in enumerate(loaders["train"], 1):

            if args.max_train_batches and i > args.max_train_batches:
                break

            real = batch["policy"].float()
            conditions = batch["condition"].float()

            n = len(conditions)

            target = wilson_targets(
                conditions,
                decoder,
                cache
            )

            # ======================================
            # Train classical discriminator
            # ======================================

            optimizer_d.zero_grad()

            with torch.no_grad():
                fake = generator(
                    torch.randn(
                        n,
                        generator.latent_dim
                    ),
                    conditions
                )["masked_policy"]

            real_logits = discriminator(
                real,
                conditions
            )

            fake_logits = discriminator(
                fake,
                conditions
            )

            loss_d = (
                bce(
                    real_logits,
                    torch.ones_like(real_logits)
                )
                + bce(
                    fake_logits,
                    torch.zeros_like(fake_logits)
                )
            )

            loss_d.backward()
            optimizer_d.step()

            # ======================================
            # Train hybrid quantum generator
            # ======================================

            discriminator.requires_grad_(False)
            optimizer_g.zero_grad()

            output = generator(
                torch.randn(
                    n,
                    generator.latent_dim
                ),
                conditions
            )

            policy = output["masked_policy"]

            logits = discriminator(
                policy,
                conditions
            )

            adversarial = bce(
                logits,
                torch.ones_like(logits)
            )

            matching = F.mse_loss(
                policy,
                real
            )

            # Corrected physical information and QBER.
            measures = physical_objective(
                output,
                conditions,
                target
            )

            loss_g = (
                adversarial
                + 0.1 * matching
                + 2.0 * measures["feasibility_penalty"]
                - 2.0 * measures["information"]
            )

            if not torch.isfinite(loss_g):
                raise RuntimeError(
                    "Non-finite generator loss"
                )

            loss_g.backward()

            # Monitor the quantum circuit gradient.
            quantum_grad = generator.weights.grad

            quantum_grad_magnitude = (
                quantum_grad.detach().abs().sum().item()
                if quantum_grad is not None
                else 0.0
            )

            torch.nn.utils.clip_grad_norm_(
                generator.parameters(),
                1.0
            )

            optimizer_g.step()

            discriminator.requires_grad_(True)

            totals += np.array([
                loss_g.detach().item(),
                loss_d.detach().item(),
                measures["information"].detach().item(),
                measures["feasibility_penalty"].detach().item(),
                quantum_grad_magnitude
            ])

            n_batches += 1

        if n_batches == 0:
            raise RuntimeError(
                "Training loader yielded no batches"
            )

        train = totals / n_batches

        # ======================================
        # Validation
        # ======================================

        val = validate(
            generator,
            loaders["val"],
            decoder,
            cache,
            args.max_val_batches
        )

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"G={train[0]:.4f} "
            f"D={train[1]:.4f} "
            f"Train I={train[2]:.5f} "
            f"Feas={train[3]:.5f} "
            f"QuantumGrad={train[4]:.7f} | "
            f"Val I={val[0]:.5f} "
            f"Val predicted QBER={val[1]:.2%} "
            f"Val feasibility penalty={val[2]:.5f}",
            flush=True
        )

        # ======================================
        # Save V5 checkpoint
        # ======================================

        checkpoint = {
            "epoch": epoch,
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "optimizer_g_state_dict": optimizer_g.state_dict(),
            "optimizer_d_state_dict": optimizer_d.state_dict(),
            "warmstart": str(WARMSTART),
            "dataset_path": args.dataset,
            "training_method": (
                "physical-objective adversarial fine-tuning"
            ),
            "n_design": 475,
            "pass_probability": 0.95,
            "max_train_batches": args.max_train_batches,
            "max_val_batches": args.max_val_batches
        }

        path = output_dir / (
            f"qgan_v5_epoch_{epoch:03d}.pt"
        )

        torch.save(checkpoint, path)

        print(
            "Saved:",
            path,
            flush=True
        )

    print(
        "\nV5 fine-tuning completed. "
        "Physical BB84 evaluation is still required."
    )


if __name__ == "__main__":
    main()
