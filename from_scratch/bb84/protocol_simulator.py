"""Pure Python/NumPy end-to-end BB84 simulation (no framework imports)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

from from_scratch.bb84.state_preparation import generate_random_bits, generate_random_bases, prepare_bb84_state
from from_scratch.bb84.measurement import generate_random_bases as bob_bases_random, reconcile_bases, error_statistics
from from_scratch.bb84.protocol_metrics import conditional_mutual_information
from from_scratch.bb84.eavesdropping_models import (InterceptResendModel, FuchsPeresBrandtModel,
    ControlledRotationModel, probe_joint_density, controlled_rotation_eve_basis)
from from_scratch.quantum.density import pure_state_density, evolve_density
from from_scratch.quantum.channels import apply_kraus_channel
from from_scratch.quantum.gates import H
from from_scratch.math.probability import sample_categorical


@dataclass(frozen=True)
class BB84SimulationResult:
    num_signals: int
    alice_bits: np.ndarray
    alice_bases: np.ndarray
    bob_bases: np.ndarray
    bob_measured_bits: np.ndarray
    sifted_indices: np.ndarray
    sifted_key_length: int
    sifting_efficiency: float
    alice_sifted_bits: np.ndarray
    bob_sifted_bits: np.ndarray
    qber: float
    error_count: int
    qber_z: float
    error_count_z: int
    sifted_count_z: int
    qber_x: float
    error_count_x: int
    sifted_count_x: int
    attack_applied: bool
    attack_name: str
    attack_metadata: dict[str, Any]
    eve_information_gain: float
    is_noisy: bool = False
    noise_type: str | None = None


def _local_h_density(rho, wire, n_qubits):
    if n_qubits == 1: return evolve_density(rho, H)
    ident = np.eye(2, dtype=np.complex128)
    # q0 is least-significant, so local factors are ordered MSB to LSB.
    u = np.kron(H, ident) if wire == 1 else np.kron(ident, H)
    return evolve_density(rho, u)


class BB84Engine:
    """Generate protocol records; injected bit/basis arrays enable fixed-input tests."""
    def __init__(self, seed=None, noise_placement="transit"):
        if noise_placement not in ("transit", "after_eve", "before_eve"):
            raise ValueError("noise_placement must be transit, after_eve, or before_eve")
        self.seed, self.noise_placement = seed, noise_placement

    def simulate(self, n_signals: int, attack=None, noise=None, *, seed=None,
                 alice_bits=None, alice_bases=None, bob_bases=None):
        if isinstance(n_signals, bool) or not isinstance(n_signals, (int, np.integer)) or n_signals <= 0:
            raise ValueError("n_signals must be a positive integer")
        n = int(n_signals)
        if attack is not None and not isinstance(attack, (InterceptResendModel, FuchsPeresBrandtModel, ControlledRotationModel)):
            raise TypeError("attack must be one of the from-scratch synthetic Eve models")
        if noise is not None and not hasattr(noise, "kraus_operators"):
            raise TypeError("noise must be a from_scratch ManualNoiseProfile")
        root = np.random.SeedSequence(self.seed if seed is None else seed)
        rng_alice, rng_bob, rng_quantum, rng_eve = [np.random.default_rng(s) for s in root.spawn(4)]
        a_bits = generate_random_bits(n, rng_alice) if alice_bits is None else _validate_bits(alice_bits, n, "alice_bits")
        a_bases = generate_random_bases(n, rng_alice) if alice_bases is None else _validate_bases(alice_bases, n, "alice_bases")
        b_bases = bob_bases_random(n, rng_bob) if bob_bases is None else _validate_bases(bob_bases, n, "bob_bases")

        b_bits = np.empty(n, dtype=np.int8)
        eve_bits = np.full(n, -1, dtype=np.int8)
        eve_bases = np.full(n, "", dtype="<U1")
        intercepted = np.zeros(n, dtype=bool)
        eve_outcomes = []
        eve_basis = controlled_rotation_eve_basis(attack) if isinstance(attack, ControlledRotationModel) else None

        for i in range(n):
            carrier = prepare_bb84_state(int(a_bits[i]), str(a_bases[i]))
            if isinstance(attack, InterceptResendModel):
                intercepted[i] = bool(rng_eve.random() < attack.alpha)
                rho = pure_state_density(carrier)
                if noise is not None and self.noise_placement == "before_eve":
                    rho = apply_kraus_channel(rho, noise.kraus_operators)
                if intercepted[i]:
                    e_basis = "Z" if rng_eve.random() < attack.beta else "X"
                    eve_bases[i] = e_basis
                    eve_rho = _local_h_density(rho, 0, 1) if e_basis == "X" else rho
                    eve_bits[i] = sample_categorical(np.diag(eve_rho).real, rng_eve)
                    carrier = prepare_bb84_state(int(eve_bits[i]), e_basis)
                    rho = pure_state_density(carrier)
                # Original channel: noise before Eve only for explicit before_eve;
                # otherwise noise follows Eve's resend / direct transmission.
                if noise is not None and self.noise_placement != "before_eve":
                    rho = apply_kraus_channel(rho, noise.kraus_operators)
                b_rho = _local_h_density(rho, 0, 1) if b_bases[i] == "X" else rho
                b_bits[i] = sample_categorical(np.diag(b_rho).real, rng_quantum)
            elif isinstance(attack, (FuchsPeresBrandtModel, ControlledRotationModel)):
                rho = probe_joint_density(carrier, attack)
                if noise is not None:
                    rho = apply_kraus_channel(rho, noise.kraus_operators, wires=(0,))
                # Apply Bob's basis change, then CR's post-announcement Helstrom
                # basis to Eve's ancilla; sample their joint Born distribution.
                if b_bases[i] == "X": rho = _local_h_density(rho, 0, 2)
                if isinstance(attack, ControlledRotationModel):
                    u = np.kron(eve_basis, np.eye(2, dtype=np.complex128))
                    rho = evolve_density(rho, u)
                joint_probs = np.maximum(np.diag(rho).real, 0.0)
                joint_probs = joint_probs / joint_probs.sum()
                outcome = sample_categorical(joint_probs, rng_quantum)
                b_bits[i] = outcome & 1
                eve = (outcome >> 1) & 1
                eve_outcomes.append(eve)
            else:
                rho = pure_state_density(carrier)
                if noise is not None: rho = apply_kraus_channel(rho, noise.kraus_operators)
                b_rho = _local_h_density(rho, 0, 1) if b_bases[i] == "X" else rho
                b_bits[i] = sample_categorical(np.diag(b_rho).real, rng_quantum)

        sift = reconcile_bases(a_bases, b_bases, a_bits, b_bits)
        stats = error_statistics(sift["alice_sifted_bits"], sift["bob_sifted_bits"])
        si = sift["sifted_indices"]
        qber_by = {}
        for basis in ("Z", "X"):
            mask = a_bases[si] == basis
            sub = error_statistics(sift["alice_sifted_bits"][mask], sift["bob_sifted_bits"][mask])
            qber_by[basis] = sub

        metadata = {"status": "No active eavesdropper"} if attack is None else {}
        info = 0.0
        if isinstance(attack, InterceptResendModel):
            metadata = {"alpha": attack.alpha, "beta": attack.beta,
                "intercept_count": int(intercepted.sum()), "intercept_ratio": float(intercepted.mean()),
                "theoretical_qber": 0.25 * attack.alpha,
                "theoretical_qber_z": attack.theoretical_qber_by_basis(attack.alpha, attack.beta)[0],
                "theoretical_qber_x": attack.theoretical_qber_by_basis(attack.alpha, attack.beta)[1],
                "theoretical_information_gain": attack.theoretical_information_gain(),
                "eve_bases": eve_bases, "eve_bits": eve_bits}
            observations = [(bool(intercepted[j]), str(eve_bases[j]) or "MISSING", int(eve_bits[j]) if intercepted[j] else "MISSING") for j in si]
            info = conditional_mutual_information(sift["alice_sifted_bits"], observations, a_bases[si])
            metadata["empirical_conditional_mutual_information"] = info
            # Preserve legacy empirical PIR proxy including unobserved Eve guesses.
            if si.size:
                err = np.count_nonzero(sift["alice_sifted_bits"][intercepted[si]] != eve_bits[si][intercepted[si]])
                p_error = (err + 0.5 * np.count_nonzero(~intercepted[si])) / si.size
                from from_scratch.bb84.protocol_metrics import binary_entropy
                metadata["empirical_information_gain"] = max(0.0, 1.0-binary_entropy(p_error))
            else: metadata["empirical_information_gain"] = 0.0
        elif isinstance(attack, ControlledRotationModel):
            eve_arr = np.asarray(eve_outcomes, dtype=np.int8)
            info = conditional_mutual_information(sift["alice_sifted_bits"], eve_arr[si], a_bases[si]) if si.size else 0.0
            metadata = {"theta_E": attack.theta_E, "eve_bits": eve_arr,
                "analytical_disturbance": attack.theoretical_disturbance(),
                "analytical_information_reference": attack.theoretical_information_gain(),
                "eve_measurement": "Helstrom Z-state discrimination",
                "empirical_conditional_mutual_information": info, "empirical_information_gain": info}
        elif isinstance(attack, FuchsPeresBrandtModel):
            info = attack.theoretical_information_gain()
            metadata = {"theta_E": attack.theta_E, "theoretical_disturbance": attack.theoretical_disturbance(),
                "theoretical_information_gain": info}
        return BB84SimulationResult(n, a_bits, a_bases, b_bases, b_bits, si,
            int(si.size), sift["sifting_efficiency"], sift["alice_sifted_bits"],
            sift["bob_sifted_bits"], stats["qber"], stats["error_count"],
            qber_by["Z"]["qber"], qber_by["Z"]["error_count"], qber_by["Z"]["total_bits"],
            qber_by["X"]["qber"], qber_by["X"]["error_count"], qber_by["X"]["total_bits"],
            attack is not None, attack.name if attack is not None else "None", metadata,
            info, noise is not None, getattr(noise, "noise_type", None))


def _validate_bits(values, n, label):
    a = np.asarray(values)
    if a.shape != (n,) or np.any(~np.isin(a, [0, 1])): raise ValueError(f"{label} must have shape ({n},) and contain only 0/1")
    return a.astype(np.int8)


def _validate_bases(values, n, label):
    a = np.asarray(values)
    if a.shape != (n,): raise ValueError(f"{label} must have shape ({n},)")
    a = np.char.upper(np.char.strip(a.astype(str)))
    if np.any(~np.isin(a, ["Z", "X"])): raise ValueError(f"{label} must contain only Z/X")
    return a
