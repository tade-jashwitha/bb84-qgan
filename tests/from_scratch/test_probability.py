import math
import unittest

import numpy as np

from from_scratch.math.probability import (
    binary_entropy,
    normalize_weights,
    sample_categorical,
    softmax,
    validate_distribution,
)


class ProbabilityTests(unittest.TestCase):
    def test_weight_normalization_and_distribution_validation(self):
        p = normalize_weights(np.array([1.0, 3.0]))
        np.testing.assert_allclose(p, [0.25, 0.75], atol=1e-14)
        np.testing.assert_allclose(validate_distribution(p), p, atol=0)

    def test_cumulative_sampling_with_injected_generator(self):
        class FixedRng:
            def __init__(self, value): self.value = value
            def random(self): return self.value
        self.assertEqual(sample_categorical([1, 3], FixedRng(0.1)), 0)
        self.assertEqual(sample_categorical([1, 3], FixedRng(0.9)), 1)
        self.assertEqual(sample_categorical([1, 3], np.random.default_rng(21)),
                         sample_categorical([1, 3], np.random.default_rng(21)))

    def test_binary_entropy_boundary_and_symmetry(self):
        self.assertEqual(binary_entropy(0), 0.0)
        self.assertEqual(binary_entropy(1), 0.0)
        self.assertAlmostEqual(binary_entropy(0.5), 1.0, places=14)
        self.assertAlmostEqual(binary_entropy(0.1), binary_entropy(0.9), places=14)
        self.assertEqual(binary_entropy(-1e-13), 0.0)

    def test_stable_softmax(self):
        p = softmax(np.array([10000.0, 10001.0]))
        self.assertTrue(np.all(np.isfinite(p)))
        self.assertAlmostEqual(float(sum(p)), 1.0, places=14)
        self.assertGreater(p[1], p[0])

    def test_invalid_probability_inputs_rejected(self):
        for weights in ([], [0, 0], [-1, 2], [float("nan"), 1]):
            with self.assertRaises(ValueError): normalize_weights(weights)
        for probs in ([], [0.2, 0.2], [-0.1, 1.1], [float("inf"), 0]):
            with self.assertRaises(ValueError): validate_distribution(probs)
        with self.assertRaises(TypeError): sample_categorical([1, 1], None)
        with self.assertRaises(ValueError): binary_entropy(1.1)
        with self.assertRaises(ValueError): softmax(np.array([math.nan, 1.0]))


if __name__ == "__main__":
    unittest.main()
