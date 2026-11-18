
"""QGAN V5 ablation experiments.

Variants:
    no_entanglement
    no_information_reward
    no_feasibility_penalty

Run from the bb84-qgan-research repository root.

Creates new checkpoints and training logs.
Does not overwrite existing output directories.

Requires the original QGAN V4 Epoch 10 checkpoint and
the full V2 training dataset.

This script has been syntax-checked but not executed
against the user's local PennyLane environment.
"""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.cgan.dataset import create_dataloaders
from src.cgan.models import ConditionalDiscriminator
from src.qgan.physical_objective_v5 import physical_objective

from experiments.evaluate_qgan_v3_wilson_controlled import (
    BudgetDecoder,
)
from experiments.evaluate_qgan_v4_controlled_joint import (
    load_v4,
)
from experiments.train_qgan_v5_physical import (
    wilson_targets,
    validate,
)


WARMSTART = Path(
    "checkpoints/qgan_v4_dataset_v2_run1/"
    "qgan_v4_epoch_010.pt"
)

DEFAULT_DATA = Path(
    "results/full_training_dataset_v2.json"
)


def sha256(path):
    """Calculate the SHA256 hash of a file."""
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def remove_entanglement_only(generator):
    """Replace the quantum circuit with a CNOT-free circuit.

    Preserve:
        - Same number of qubits
        - Same quantum parameter tensor
        - Same latent encoder
        - Same condition encoder
        - Same classical readout

    Only the CNOT operations are removed.
    """

    import pennylane as qml

    n_qubits = generator.n_qubits
    n_layers = generator.n_layers

    device = qml.device(
        "default.qubit",
        wires=n_qubits,
    )

    @qml.qnode(
        device,
        interface="torch",
        diff_method="best",
    )
    def local_circuit(
        z_angles,
        condition_angles,
        weights,
    ):

        for wire in range(n_qubits):

            qml.RY(
                z_angles[wire],
                wires=wire,
            )

            qml.RX(
                condition_angles[wire],
                wires=wire,
            )

        for layer in range(n_layers):

            for wire in range(n_qubits):

                qml.RY(
                    weights[layer, wire, 0],
                    wires=wire,
                )

                qml.RZ(
                    weights[layer, wire, 1],
                    wires=wire,
                )

            # No CNOT gate in this ablation.

        return qml.probs(
            wires=list(range(n_qubits))
        )

    generator.circuit = local_circuit


def main():

    parser = argparse.ArgumentParser(
        description="QGAN V5 ablation training"
    )

    parser.add_argument(
        "--variant",
        required=True,
        choices=[
            "no_entanglement",
            "no_information_reward",
            "no_feasibility_penalty",
        ],
    )

    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATA),
    )

    parser.add_argument(
        "--output-dir",
        required=True,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.max_train_batches < 0
        or args.max_val_batches < 0
    ):
        parser.error(
            "Invalid epoch or batch limit"
        )

    output_dir = Path(args.output_dir)
    dataset = Path(args.dataset)

    # Protect existing checkpoints.
    if output_dir.exists():
        raise FileExistsError(
            f"Output already exists: {output_dir}. "
            "Choose a new output directory."
        )

    if not dataset.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {dataset}"
        )

    if not WARMSTART.is_file():
        raise FileNotFoundError(
            f"V4 checkpoint not found: {WARMSTART}"
        )

    # Reproducible random seeds.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    loaders = create_dataloaders(
        str(dataset),
        batch_size=args.batch_size,
    )

    if (
        len(loaders["train_dataset"]) == 0
        or len(loaders["val_dataset"]) == 0
    ):
        raise ValueError(
            "Training or validation split is empty"
        )

    # Load the original trained V4 generator.
    generator = load_v4()

    # Apply only the requested ablation.
    if args.variant == "no_entanglement":
        remove_entanglement_only(generator)

    discriminator = ConditionalDiscriminator()

    decoder = BudgetDecoder(
        generator,
        mode="wilson",
        n_design=475,
        pass_probability=0.95,
    )

    optimizer_g = torch.optim.Adam(
        generator.parameters(),
        lr=2e-4,
    )

    optimizer_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=2e-4,
    )

    bce = nn.BCEWithLogitsLoss()

    cache = {}

    # Original V5 coefficients:
    # Loss = adversarial + 0.1 * matching
    #        + 2 * feasibility - 2 * information

    if args.variant == "no_information_reward":
        coeff_info = 0.0
    else:
        coeff_info = -2.0

    if args.variant == "no_feasibility_penalty":
        coeff_feas = 0.0
    else:
        coeff_feas = 2.0

    config = {
        "variant": args.variant,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "dataset": str(dataset),
        "dataset_sha256": sha256(dataset),
        "warmstart": str(WARMSTART),
        "warmstart_sha256": sha256(WARMSTART),
        "coeff_adversarial": 1.0,
        "coeff_matching": 0.1,
        "coeff_feasibility": coeff_feas,
        "coeff_information": coeff_info,
        "optimizer": "Adam",
        "lr": 2e-4,
        "betas": [0.9, 0.999],
        "n_design": 475,
        "pass_probability": 0.95,
        "max_train_batches": args.max_train_batches,
        "max_val_batches": args.max_val_batches,
        "note": (
            "Isolated V5 ablation. "
            "No-entanglement checkpoints require "
            "variant-aware loading during evaluation."
        ),
    }

    # Create a new directory only.
    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    config_path = output_dir / "config.json"

    config_path.write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    history_path = (
        output_dir / "training_history.jsonl"
    )

    print("\n" + "=" * 60)
    print("QGAN V5 ABLATION TRAINING")
    print("=" * 60)
    print("Variant:", args.variant)
    print("Epochs:", args.epochs)
    print("Dataset:", dataset)
    print("Warm-start checkpoint:", WARMSTART)
    print("Output directory:", output_dir)
    print("=" * 60)

    for epoch in range(1, args.epochs + 1):

        start_time = time.perf_counter()

        generator.train()
        discriminator.train()

        totals = np.zeros(
            5,
            dtype=float,
        )

        batches = 0

        for batch_idx, batch in enumerate(
            loaders["train"],
            1,
        ):

            if (
                args.max_train_batches
                and batch_idx > args.max_train_batches
            ):
                break

            real = batch["policy"].float()
            conditions = batch["condition"].float()

            n = len(conditions)

            target = wilson_targets(
                conditions,
                decoder,
                cache,
            )

            # ------------------------------------
            # Discriminator training
            # ------------------------------------

            optimizer_d.zero_grad()

            with torch.no_grad():

                fake = generator(
                    torch.randn(
                        n,
                        generator.latent_dim,
                    ),
                    conditions,
                )["masked_policy"]

            real_logits = discriminator(
                real,
                conditions,
            )

            fake_logits = discriminator(
                fake,
                conditions,
            )

            loss_d = (
                bce(
                    real_logits,
                    torch.ones_like(real_logits),
                )
                + bce(
                    fake_logits,
                    torch.zeros_like(fake_logits),
                )
            )

            loss_d.backward()
            optimizer_d.step()

            # ------------------------------------
            # Generator training
            # ------------------------------------

            discriminator.requires_grad_(False)
            optimizer_g.zero_grad()

            output = generator(
                torch.randn(
                    n,
                    generator.latent_dim,
                ),
                conditions,
            )

            policy = output["masked_policy"]

            fake_logits = discriminator(
                policy,
                conditions,
            )

            adversarial = bce(
                fake_logits,
                torch.ones_like(fake_logits),
            )

            matching = F.mse_loss(
                policy,
                real,
            )

            measures = physical_objective(
                output,
                conditions,
                target,
            )

            loss_g = (
                adversarial
                + 0.1 * matching
                + coeff_feas
                * measures["feasibility_penalty"]
                + coeff_info
                * measures["information"]
            )

            if not torch.isfinite(loss_g):
                raise RuntimeError(
                    "Non-finite generator loss"
                )

            loss_g.backward()

            quantum_grad = generator.weights.grad

            if quantum_grad is not None:
                gradient_magnitude = float(
                    quantum_grad.detach().abs().sum()
                )
            else:
                gradient_magnitude = 0.0

            torch.nn.utils.clip_grad_norm_(
                generator.parameters(),
                1.0,
            )

            optimizer_g.step()

            discriminator.requires_grad_(True)

            totals += [
                float(loss_g.detach()),
                float(loss_d.detach()),
                float(
                    measures["information"].detach()
                ),
                float(
                    measures[
                        "feasibility_penalty"
                    ].detach()
                ),
                gradient_magnitude,
            ]

            batches += 1

        if batches == 0:
            raise RuntimeError(
                "No training batches were processed"
            )

        train = totals / batches

        # ------------------------------------
        # Validation
        # ------------------------------------

        val = validate(
            generator,
            loaders["val"],
            decoder,
            cache,
            args.max_val_batches,
        )

        elapsed = (
            time.perf_counter() - start_time
        )

        result = {
            "epoch": epoch,
            "variant": args.variant,
            "train_batches": batches,
            "train_g_loss": float(train[0]),
            "train_d_loss": float(train[1]),
            "train_analytical_info": float(
                train[2]
            ),
            "train_feas_penalty": float(
                train[3]
            ),
            "quantum_gradient_abs_sum": float(
                train[4]
            ),
            "val_analytical_info": float(
                val[0]
            ),
            "val_predicted_qber": float(
                val[1]
            ),
            "val_feas_penalty": float(
                val[2]
            ),
            "epoch_wall_seconds": elapsed,
        }

        # Save training history.
        with history_path.open(
            "a",
            encoding="utf-8",
        ) as f:

            f.write(
                json.dumps(result) + "\n"
            )

        # Save the trained model.
        checkpoint = {
            "epoch": epoch,
            "variant": args.variant,
            "generator_state_dict":
                generator.state_dict(),
            "discriminator_state_dict":
                discriminator.state_dict(),
            "optimizer_g_state_dict":
                optimizer_g.state_dict(),
            "optimizer_d_state_dict":
                optimizer_d.state_dict(),
            "training_method":
                "V5 matched ablation",
            "dataset_sha256":
                config["dataset_sha256"],
            "warmstart_sha256":
                config["warmstart_sha256"],
            "seed": args.seed,
            "loss_coefficients": {
                "information": coeff_info,
                "feasibility": coeff_feas,
                "matching": 0.1,
            },
        }

        checkpoint_path = output_dir / (
            f"qgan_ablation_{args.variant}"
            f"_epoch_{epoch:03d}.pt"
        )

        torch.save(
            checkpoint,
            checkpoint_path,
        )

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Variant={args.variant} | "
            f"G={train[0]:.4f} | "
            f"D={train[1]:.4f} | "
            f"Val_I={val[0]:.5f} | "
            f"Val_QBER={val[1]:.2%} | "
            f"Elapsed={elapsed:.1f}s",
            flush=True,
        )

    print("\n" + "=" * 60)
    print("ABLATION TRAINING COMPLETED")
    print("New checkpoints:", output_dir)
    print("Training history:", history_path)
    print("=" * 60)


if __name__ == "__main__":
    main()
