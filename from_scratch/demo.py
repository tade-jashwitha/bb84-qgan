"""Standalone from-scratch quantum/noise/BB84 demonstration."""

import math

import numpy as np

from from_scratch.quantum.density import partial_trace, pure_state_density
from from_scratch.quantum.gates import CNOT, H, I, RX, RY, RZ, X, Y, Z
from from_scratch.quantum.channels import (
    apply_channel_sequence,
    apply_kraus_channel,
    compose_kraus_channels,
    verify_kraus_completeness,
)
from from_scratch.quantum.noise_models import (
    build_combined_noise_model,
    get_amplitude_damping_kraus,
    get_depolarizing_kraus,
    get_phase_damping_kraus,
)
from from_scratch.quantum.statevector import (
    apply_single_qubit_gate,
    apply_two_qubit_gate,
    computational_basis_state,
    probabilities,
    zero_state,
)
from from_scratch.bb84.protocol_simulator import BB84Engine
from from_scratch.bb84.eavesdropping_models import InterceptResendModel


def main() -> None:
    print("Explicit 2x2 gate matrices (computed by the project's matrix constructors):")
    for name, gate in (("I", I), ("X", X), ("Y", Y), ("Z", Z), ("H", H),
                       ("RX(0.4)", RX(0.4)), ("RY(0.4)", RY(0.4)),
                       ("RZ(0.4)", RZ(0.4))):
        print(f"{name}, shape={gate.shape}:\n{gate}")
    print("CNOT, shape=(4,4), local basis order |q1 q0>:")
    print(CNOT)

    z0, z1 = computational_basis_state(0, 1), computational_basis_state(1, 1)
    x0 = apply_single_qubit_gate(z0, H, 0)
    x1 = apply_single_qubit_gate(z1, H, 0)
    print("BB84 Z states |0>, |1>:", z0, z1)
    print("BB84 X states |+>, |->:", x0, x1)
    print("H|0>:", x0)
    for name, gate in (("RX", RX(0.4)), ("RY", RY(0.4)), ("RZ", RZ(0.4))):
        print(f"{name}(0.4)|0>:", apply_single_qubit_gate(z0, gate, 0))
    bell = apply_two_qubit_gate(apply_single_qubit_gate(zero_state(2), H, 0), CNOT, (0, 1))
    print("Bell state:", bell)
    print("Bell measurement probabilities:", probabilities(bell))
    print("Bell reduced density matrix:", partial_trace(pure_state_density(bell), 2, [1]))
    print("X|0>:", apply_single_qubit_gate(z0, X, 0))

    # Phase 2: a dynamically calculated composed single-qubit noise example.
    noise_parameters = {"depol_p": 0.06, "amp_gamma": 0.12, "phase_lam": 0.09}
    profile = build_combined_noise_model(**noise_parameters)
    input_state = apply_single_qubit_gate(zero_state(1), H, 0)
    rho_in = pure_state_density(input_state)
    depol = get_depolarizing_kraus(noise_parameters["depol_p"])
    amplitude = get_amplitude_damping_kraus(noise_parameters["amp_gamma"])
    phase = get_phase_damping_kraus(noise_parameters["phase_lam"])
    rho_out = apply_kraus_channel(rho_in, profile.kraus_operators)
    sequential_out = apply_channel_sequence(rho_in, [depol, amplitude, phase])
    print("\nNoise parameters (dynamically applied):", noise_parameters)
    print("Input density matrix:", rho_in)
    print("Input measurement probabilities:", np.diag(rho_in).real)
    print("Explicit composed Kraus operators:")
    for operator in profile.kraus_operators:
        print(operator)
    print("Output density matrix:", rho_out)
    print("Output measurement probabilities:", np.diag(rho_out).real)
    print("Output trace:", np.trace(rho_out))
    print("Each component trace preserving:", [verify_kraus_completeness(k) for k in (depol, amplitude, phase)])
    print("Composed completeness:", verify_kraus_completeness(profile.kraus_operators))
    print("Sequential/composed map maximum difference:", float(np.max(np.abs(rho_out-sequential_out))))

    result = BB84Engine(seed=2026).simulate(
        1000, attack=InterceptResendModel(alpha=0.8, beta=0.5), noise=profile
    )
    print("\nPhase 3 BB84 protocol example (synthetic, seeded)")
    print("Transmitted pulses:", result.num_signals)
    print("Matching bases / sifted length:", result.sifted_key_length)
    print("Sifting efficiency:", result.sifting_efficiency)
    print("QBER:", result.qber, "(Z:", result.qber_z, ", X:", result.qber_x, ")")
    print("Errors:", result.error_count, "Eve CMI:", result.eve_information_gain)


if __name__ == "__main__":
    main()
