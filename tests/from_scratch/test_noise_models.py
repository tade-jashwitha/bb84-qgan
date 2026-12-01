import math
import unittest

import numpy as np

from from_scratch.math.linear_algebra import matrix_trace
from from_scratch.quantum.channels import apply_kraus_channel, verify_kraus_completeness
from from_scratch.quantum.noise_models import (
    build_combined_noise_model,
    compute_basis_qber_from_density_matrices,
    get_amplitude_damping_kraus,
    get_depolarizing_kraus,
    get_identity_kraus,
    get_phase_damping_kraus,
    get_thermal_relaxation_kraus,
    predict_amplitude_damping_qber,
    predict_depolarizing_qber,
    predict_phase_damping_qber,
    predict_thermal_relaxation_qber,
    validate_thermal_parameters,
)


class NoiseModelTests(unittest.TestCase):
    def test_depolarizing_original_parameter_convention(self):
        # E(rho)=(1-p)rho+pI/2, hence Bloch coherences scale by 1-p.
        rho = np.array([[0.5, 0.5j], [-0.5j, 0.5]], complex)
        for p in (0.0, 0.2, 1.0):
            output = apply_kraus_channel(rho, get_depolarizing_kraus(p))
            expected = (1.0 - p) * rho + p * np.eye(2) / 2
            np.testing.assert_allclose(output, expected, atol=1e-14)
            self.assertAlmostEqual(predict_depolarizing_qber(p)[0], p / 2, places=14)

    def test_amplitude_and_phase_damping_limits(self):
        excited = np.diag([0, 1]).astype(complex)
        plus = np.full((2, 2), 0.5, dtype=complex)
        np.testing.assert_allclose(apply_kraus_channel(excited, get_amplitude_damping_kraus(1.0)),
                                   np.diag([1, 0]), atol=1e-14)
        out = apply_kraus_channel(plus, get_phase_damping_kraus(1.0))
        np.testing.assert_allclose(out, np.eye(2) / 2, atol=1e-14)
        self.assertEqual(predict_phase_damping_qber(1.0), (0.25, 0.0, 0.5))

    def test_thermal_gad_equilibrium_and_zero_time(self):
        q = 0.27
        self.assertEqual(len(get_thermal_relaxation_kraus(45e-6, 55e-6, 0.0, q)), 1)
        for kset in (
            get_thermal_relaxation_kraus(45e-6, 55e-6, 1e9, q),
            get_thermal_relaxation_kraus(45e-6, 90e-6, 1e9, q),
        ):
            equilibrium = apply_kraus_channel(np.eye(2) / 2, kset)
            np.testing.assert_allclose(equilibrium, np.diag([1 - q, q]), atol=1e-10)
        self.assertTrue(verify_kraus_completeness(get_thermal_relaxation_kraus(45e-6, 90e-6, 1e-6, q)))

    def test_thermal_coherence_decay_matches_t2(self):
        t1, t2, time = 50e-6, 70e-6, 15e-6
        plus = np.full((2, 2), 0.5, dtype=complex)
        out = apply_kraus_channel(plus, get_thermal_relaxation_kraus(t1, t2, time))
        self.assertAlmostEqual(abs(out[0, 1]), 0.5 * math.exp(-time / t2), places=13)
        expected = predict_thermal_relaxation_qber(t1, t2, time)
        actual = compute_basis_qber_from_density_matrices(get_thermal_relaxation_kraus(t1, t2, time))
        np.testing.assert_allclose(actual, expected, atol=1e-13)

    def test_kraus_completeness_all_boundaries(self):
        for p in (0.0, 1.0): self.assertTrue(verify_kraus_completeness(get_depolarizing_kraus(p)))
        for g in (0.0, 1.0): self.assertTrue(verify_kraus_completeness(get_amplitude_damping_kraus(g)))
        for lam in (0.0, 1.0): self.assertTrue(verify_kraus_completeness(get_phase_damping_kraus(lam)))
        self.assertTrue(verify_kraus_completeness(get_identity_kraus()))

    def test_combined_qber_fields_preserve_original_formula(self):
        profile = build_combined_noise_model(0.02, 0.04, 0.04)
        qd, qa, qp = 0.01, (0.04 + 1 - math.sqrt(0.96)) / 4, (1 - math.sqrt(0.96)) / 4
        comp = lambda a, b: a + b - 2 * a * b
        self.assertAlmostEqual(profile.theoretical_qber, comp(qd, comp(qa, qp)), places=14)

    def test_parameter_validation_and_boundaries(self):
        for fn, args in ((get_depolarizing_kraus, (-0.1,)),
                         (get_amplitude_damping_kraus, (1.1,)),
                         (get_phase_damping_kraus, (float("nan"),))):
            with self.assertRaises(ValueError): fn(*args)
        validate_thermal_parameters(50e-6, 100e-6, 0.0)
        for args in ((0, 50e-6, 1e-6, 0), (50e-6, 0, 1e-6, 0),
                     (50e-6, 100.1e-6, 1e-6, 0), (50e-6, 50e-6, -1e-6, 0),
                     (50e-6, 50e-6, 1e-6, 1.1), (float("nan"), 50e-6, 1e-6, 0)):
            with self.assertRaises(ValueError): get_thermal_relaxation_kraus(*args)

    def test_thermal_time_and_relaxation_limits(self):
        # T1=T2=infinity gives the identity even for the infinite-duration limit.
        for duration in (0.0, 1.0, float("inf")):
            ops = get_thermal_relaxation_kraus(float("inf"), float("inf"), duration)
            rho = np.array([[0.5, 0.3j], [-0.3j, 0.5]], complex)
            np.testing.assert_allclose(apply_kraus_channel(rho, ops), rho, atol=1e-14)
        rho1 = apply_kraus_channel(np.diag([0, 1]).astype(complex),
                                   get_thermal_relaxation_kraus(50e-6, 50e-6, float("inf"), 0.4))
        np.testing.assert_allclose(rho1, np.diag([0.6, 0.4]), atol=1e-14)
        self.assertAlmostEqual(matrix_trace(rho1).real, 1.0)


if __name__ == "__main__":
    unittest.main()
