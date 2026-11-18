
import torch

from src.qgan.quantum_generator import ConditionalQuantumGenerator
from src.cgan.models import decode_policy_tensor

from src.bb84.bb84_engine import BB84Engine
from src.bb84.attacks import (
    InterceptResendAttack,
    FuchsPeresBrandtProbe,
)


def main():
    torch.manual_seed(42)

    # Load trained QGAN
    checkpoint = torch.load(
        "checkpoints/qgan/qgan_pilot_epoch_010.pt",
        map_location="cpu",
        weights_only=True
    )

    generator = ConditionalQuantumGenerator()
    generator.load_state_dict(
        checkpoint["generator_state_dict"]
    )
    generator.eval()

    print("QGAN checkpoint loaded successfully!")
    print("Epoch:", checkpoint["epoch"])

    # Test different QBER budgets without channel noise
    budgets = [0.05, 0.08, 0.10]

    for index, budget in enumerate(budgets):
        condition = torch.tensor(
            [[budget, 0.0]],
            dtype=torch.float32
        )

        z = torch.randn(1, generator.latent_dim)

        with torch.no_grad():
            output = generator(z, condition)

        policy = output["masked_policy"][0]

        family, params, predicted_disturbance = (
            decode_policy_tensor(policy)
        )

        if family == "Probabilistic Intercept-Resend":
            attack = InterceptResendAttack(
                alpha=params["alpha"],
                beta=params["beta"],
                seed=42 + index
            )
        else:
            attack = FuchsPeresBrandtProbe(
                theta_E=params["theta_E_rad"]
            )

        engine = BB84Engine(
            alice_seed=42 + index,
            bob_seed=100 + index
        )

        result = engine.run(
            n_signals=1000,
            attack=attack,
            seed_simulator=200 + index
        )

        print("\n------------------------------")
        print(f"QBER Budget: {budget:.2%}")
        print("Attack Family:", family)
        print(
            f"Predicted Disturbance: "
            f"{predicted_disturbance:.2%}"
        )
        print(f"Observed QBER: {result.qber:.2%}")
        print(
            f"Eve Information Gain: "
            f"{result.eve_information_gain:.4f} bits"
        )

        print(
            "Within QBER budget:",
            result.qber <= budget
        )

    print("\nQGAN BB84 evaluation completed!")


if __name__ == "__main__":
    main()
