"""NumPy-only Kraus operators and BB84 QBER formulas matching the reference model."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from from_scratch.quantum.channels import (
    apply_kraus_channel,
    compose_kraus_channels,
    identity_kraus,
    verify_kraus_completeness,
)


@dataclass(frozen=True)
class ManualNoiseProfile:
    """Framework-independent channel data and original theoretical QBER fields."""

    noise_type: str
    parameters: dict[str, float]
    kraus_operators: tuple[np.ndarray, ...]
    theoretical_qber: float
    theoretical_qber_z: float
    theoretical_qber_x: float


_I = np.eye(2, dtype=np.complex128)
_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)


def _probability_parameter(name: str, value: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real number") from exc
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return result


def get_identity_kraus() -> list[np.ndarray]:
    """Return the no-noise channel {I}; it preserves every input state."""
    return identity_kraus(2)


def get_depolarizing_kraus(p: float) -> list[np.ndarray]:
    """Construct E(rho)=(1-p)rho+p I/2 using the project's Pauli convention.

    Kraus set: sqrt(1-3p/4) I, sqrt(p/4) X, sqrt(p/4) Y, sqrt(p/4) Z.
    Here p is the mixing probability in the replacement map (not a Pauli-error
    probability); BB84 basis QBER is p/2. Physical action is isotropic noise.
    """
    p = _probability_parameter("p", p)
    identity_weight = math.sqrt(max(0.0, 1.0 - 0.75 * p))
    pauli_weight = math.sqrt(0.25 * p)
    return [identity_weight * _I, pauli_weight * _X,
            pauli_weight * _Y, pauli_weight * _Z]


def get_amplitude_damping_kraus(gamma: float) -> list[np.ndarray]:
    """Return zero-temperature relaxation K0=diag(1,sqrt(1-gamma)), K1=sqrt(gamma)|0><1|."""
    gamma = _probability_parameter("gamma", gamma)
    return [
        np.array([[1, 0], [0, math.sqrt(max(0.0, 1.0 - gamma))]], dtype=np.complex128),
        np.array([[0, math.sqrt(gamma)], [0, 0]], dtype=np.complex128),
    ]


def get_phase_damping_kraus(lam: float) -> list[np.ndarray]:
    """Return pure dephasing Kraus matrices; rho01 maps to sqrt(1-lambda)rho01."""
    lam = _probability_parameter("lambda", lam)
    return [
        np.array([[1, 0], [0, math.sqrt(max(0.0, 1.0 - lam))]], dtype=np.complex128),
        np.array([[0, 0], [0, math.sqrt(lam)]], dtype=np.complex128),
    ]


def validate_thermal_parameters(t1: float, t2: float, time: float,
                                p_excited: float = 0.0) -> None:
    """Enforce T1,T2>0, t>=0, T2<=2*T1+1e-12 s, and 0<=p_excited<=1.

    Positive infinite T1/T2 and infinite nonnegative duration follow Aer limits;
    NaN and negative infinity are rejected explicitly to prevent undefined maps.
    """
    vals = []
    for name, value in (("t1", t1), ("t2", t2), ("time", time), ("p_excited", p_excited)):
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be a real number") from exc
        if math.isnan(number):
            raise ValueError(f"{name} cannot be NaN")
        vals.append(number)
    t1, t2, time, p_excited = vals
    if t1 <= 0.0 or t2 <= 0.0 or time < 0.0:
        raise ValueError("T1 and T2 must be positive and interaction time nonnegative")
    if t2 > 2.0 * t1 + 1e-12:
        raise ValueError("physical violation: T2 must not exceed 2*T1 (with original 1e-12 tolerance)")
    if not 0.0 <= p_excited <= 1.0:
        raise ValueError("p_excited must be in [0, 1]")


def _generalized_amplitude_damping_kraus(gamma: float,
                                         p_excited: float) -> list[np.ndarray]:
    """Thermal population relaxation to diag(1-p_excited,p_excited)."""
    g, q = gamma, p_excited
    root_down = math.sqrt(max(0.0, 1.0 - g))
    root_g = math.sqrt(max(0.0, g))
    return [
        math.sqrt(1.0 - q) * np.array([[1, 0], [0, root_down]], dtype=np.complex128),
        math.sqrt(1.0 - q) * np.array([[0, root_g], [0, 0]], dtype=np.complex128),
        math.sqrt(q) * np.array([[root_down, 0], [0, 1]], dtype=np.complex128),
        math.sqrt(q) * np.array([[0, 0], [root_g, 0]], dtype=np.complex128),
    ]


def _decay_probability(time: float, rate: float) -> float:
    """Stable value 1-exp(-time*rate), including zero-rate and infinite-time limits."""
    if rate == 0.0:
        return 0.0
    if math.isinf(time):
        return 1.0
    return -math.expm1(-time * rate)


def get_thermal_relaxation_kraus(t1: float, t2: float, time: float,
                                 p_excited: float = 0.0) -> list[np.ndarray]:
    """Construct Aer-equivalent thermal relaxation from GAD followed by dephasing.

    Let r=1-exp(-t/T1), c=exp(-t/T2), and q=p_excited. Generalized amplitude
    damping (GAD) with probability r relaxes populations toward diag(1-q,q) and
    attenuates coherence by exp(-t/(2*T1)). The residual pure-dephasing factor is
    d=exp[-t(1/T2-1/(2*T1))], so lambda_phi=1-d². Composing GAD then phase
    damping gives the exact Aer thermal channel for the validated T2<=2*T1 range.

    The returned Kraus set is {P_j A_i}; each entry is a complex128 2x2 matrix.
    T1/T2 and time use the same seconds convention as the original module.
    """
    validate_thermal_parameters(t1, t2, time, p_excited)
    t1, t2, time, q = map(float, (t1, t2, time, p_excited))
    if time == 0.0:
        return get_identity_kraus()
    rate1 = 0.0 if math.isinf(t1) else 1.0 / t1
    rate2 = 0.0 if math.isinf(t2) else 1.0 / t2
    gamma = _decay_probability(time, rate1)
    residual_rate = max(0.0, rate2 - 0.5 * rate1)
    lam_phi = _decay_probability(time, 2.0 * residual_rate)
    gad = _generalized_amplitude_damping_kraus(gamma, q)
    phase = get_phase_damping_kraus(lam_phi)
    return compose_kraus_channels([gad, phase])


def apply_kraus_channel(rho: np.ndarray, kraus_ops: Sequence[np.ndarray],
                        wires: Sequence[int] | None = None) -> np.ndarray:
    """Public project-shaped alias for explicit E(rho)=sum_i K_i rho K_i†."""
    return apply_kraus_channel_impl(rho, kraus_ops, wires=wires)


def apply_kraus_channel_impl(rho: np.ndarray, kraus_ops: Sequence[np.ndarray],
                             wires: Sequence[int] | None = None) -> np.ndarray:
    """Apply a channel using the shared Phase 1/2 matrix implementation."""
    from from_scratch.quantum.channels import apply_kraus_channel as apply
    return apply(rho, kraus_ops, wires=wires)


def _check_simplex(f1: float) -> float:
    return _probability_parameter("f1", f1)


def predict_depolarizing_qber(p: float) -> tuple[float, float, float]:
    """Return (QBER_total,QBER_Z,QBER_X)=(p/2,p/2,p/2) for this p convention."""
    p = _probability_parameter("p", p)
    q = p / 2.0
    return q, q, q


def predict_amplitude_damping_qber(gamma: float, f1: float = 0.5) -> tuple[float, float, float]:
    """Return qZ=f1*gamma, qX=(1-sqrt(1-gamma))/2 and qtotal=(qZ+qX)/2."""
    gamma, f1 = _probability_parameter("gamma", gamma), _check_simplex(f1)
    qz = f1 * gamma
    qx = 0.5 * (1.0 - math.sqrt(max(0.0, 1.0 - gamma)))
    return 0.5 * (qz + qx), qz, qx


def predict_phase_damping_qber(lam: float) -> tuple[float, float, float]:
    """Return qZ=0, qX=(1-sqrt(1-lambda))/2, and qtotal=qX/2."""
    lam = _probability_parameter("lambda", lam)
    qx = 0.5 * (1.0 - math.sqrt(max(0.0, 1.0 - lam)))
    return 0.5 * qx, 0.0, qx


def predict_thermal_relaxation_qber(t1: float, t2: float,
                                    time: float) -> tuple[float, float, float]:
    """Match reference QBER formula: qZ=(1-e^-t/T1)/2, qX=(1-e^-t/T2)/2.

    As in the original project, the Z-basis prediction assumes unbiased BB84
    bits (f1=1/2). The result remains independent of equilibrium excited
    population under that unbiased average; the exact channel supports all
    p_excited values.
    """
    validate_thermal_parameters(t1, t2, time)
    t1, t2, time = map(float, (t1, t2, time))
    qz = 0.5 * _decay_probability(time, 0.0 if math.isinf(t1) else 1.0 / t1)
    qx = 0.5 * _decay_probability(time, 0.0 if math.isinf(t2) else 1.0 / t2)
    return 0.5 * (qz + qx), qz, qx


def compute_basis_qber_from_density_matrices(
    kraus_ops: Sequence[np.ndarray], f1: float = 0.5
) -> tuple[float, float, float]:
    """Calculate basis errors from Kraus action on the four BB84 density matrices."""
    f1 = _check_simplex(f1)
    zero = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    one = np.array([[0, 0], [0, 1]], dtype=np.complex128)
    plus = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    minus = np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=np.complex128)
    out0, out1 = apply_kraus_channel(zero, kraus_ops), apply_kraus_channel(one, kraus_ops)
    qz = (1.0 - f1) * float(out0[1, 1].real) + f1 * float(out1[0, 0].real)
    vp = np.array([1.0, 1.0], complex) / math.sqrt(2.0)
    vm = np.array([1.0, -1.0], complex) / math.sqrt(2.0)
    outp, outm = apply_kraus_channel(plus, kraus_ops), apply_kraus_channel(minus, kraus_ops)
    qx = 0.5 * (float((vm.conj() @ outp @ vm).real) + float((vp.conj() @ outm @ vp).real))
    return 0.5 * (qz + qx), qz, qx


def build_depolarizing_noise_model(p: float) -> ManualNoiseProfile:
    """Build a framework-free depolarizing profile preserving the source convention."""
    p = _probability_parameter("p", p)
    total, qz, qx = predict_depolarizing_qber(p)
    return ManualNoiseProfile("depolarizing", {"p": p}, tuple(get_depolarizing_kraus(p)), total, qz, qx)


def build_amplitude_damping_noise_model(gamma: float) -> ManualNoiseProfile:
    """Build a zero-temperature amplitude damping profile."""
    gamma = _probability_parameter("gamma", gamma)
    total, qz, qx = predict_amplitude_damping_qber(gamma)
    return ManualNoiseProfile("amplitude_damping", {"gamma": gamma}, tuple(get_amplitude_damping_kraus(gamma)), total, qz, qx)


def build_phase_damping_noise_model(lam: float) -> ManualNoiseProfile:
    """Build a pure phase damping profile."""
    lam = _probability_parameter("lambda", lam)
    total, qz, qx = predict_phase_damping_qber(lam)
    return ManualNoiseProfile("phase_damping", {"lambda": lam}, tuple(get_phase_damping_kraus(lam)), total, qz, qx)


def build_thermal_relaxation_noise_model(t1: float, t2: float, time: float,
                                        p_excited: float = 0.0) -> ManualNoiseProfile:
    """Build an Aer-equivalent T1/T2 channel and retain original prediction fields."""
    validate_thermal_parameters(t1, t2, time, p_excited)
    total, qz, qx = predict_thermal_relaxation_qber(t1, t2, time)
    params = {"t1": float(t1), "t2": float(t2), "time": float(time), "p_excited": float(p_excited)}
    return ManualNoiseProfile("thermal_relaxation", params,
                              tuple(get_thermal_relaxation_kraus(t1, t2, time, p_excited)),
                              total, qz, qx)


def _compound_errors(q1: float, q2: float) -> float:
    return float(q1 + q2 - 2.0 * q1 * q2)


def build_combined_noise_model(depol_p: float = 0.0, amp_gamma: float = 0.0,
                               phase_lam: float = 0.0) -> ManualNoiseProfile:
    """Compose depolarizing, amplitude, then phase damping in original order.

    The exact Kraus map follows the Qiskit `depol.compose(amplitude).compose(phase)`
    chain. The reported QBER fields deliberately preserve the reference's
    approximate pairwise binary-error compounding formula.
    """
    depol_p = _probability_parameter("depol_p", depol_p)
    amp_gamma = _probability_parameter("amp_gamma", amp_gamma)
    phase_lam = _probability_parameter("phase_lam", phase_lam)
    operators = compose_kraus_channels([
        get_depolarizing_kraus(depol_p),
        get_amplitude_damping_kraus(amp_gamma),
        get_phase_damping_kraus(phase_lam),
    ])
    q_depol = depol_p / 2.0
    q_amp = (amp_gamma + 1.0 - math.sqrt(max(0.0, 1.0 - amp_gamma))) / 4.0
    q_phase = (1.0 - math.sqrt(max(0.0, 1.0 - phase_lam))) / 4.0
    q_total = _compound_errors(q_depol, _compound_errors(q_amp, q_phase))
    q_z = _compound_errors(depol_p / 2.0, amp_gamma / 2.0)
    q_x = _compound_errors(depol_p / 2.0, _compound_errors(
        (1.0 - math.sqrt(max(0.0, 1.0 - amp_gamma))) / 2.0,
        (1.0 - math.sqrt(max(0.0, 1.0 - phase_lam))) / 2.0))
    params = {"depol_p": depol_p, "amp_gamma": amp_gamma, "phase_lam": phase_lam}
    return ManualNoiseProfile("combined", params, tuple(operators), q_total, q_z, q_x)


__all__ = [
    "ManualNoiseProfile", "apply_kraus_channel", "build_amplitude_damping_noise_model",
    "build_combined_noise_model", "build_depolarizing_noise_model",
    "build_phase_damping_noise_model", "build_thermal_relaxation_noise_model",
    "get_amplitude_damping_kraus", "get_depolarizing_kraus", "get_identity_kraus",
    "get_phase_damping_kraus", "get_thermal_relaxation_kraus",
    "compute_basis_qber_from_density_matrices",
    "predict_amplitude_damping_qber", "predict_depolarizing_qber",
    "predict_phase_damping_qber", "predict_thermal_relaxation_qber",
    "validate_thermal_parameters", "verify_kraus_completeness",
]
