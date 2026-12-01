"""Isolated reference tests for the project-owned linear quantile routine."""
import unittest

import numpy as np

from from_scratch.statistics.quantiles import linear_quantile


class LinearQuantileReferenceTests(unittest.TestCase):
    def assert_reference_equal(self, values, q):
        expected = np.quantile(values, q)
        actual = linear_quantile(values, q)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-15)

    def test_boundaries_and_interpolation(self):
        for values in ([0.0, 10.0], [1.0, 4.0, 9.0], [-7.0, 0.0, 11.0, 20.0]):
            self.assert_reference_equal(values, [0.0, 0.025, 0.25, 0.5, 0.95, 1.0])

    def test_repeated_values_and_all_equal_samples(self):
        self.assert_reference_equal([2.0, 2.0, 2.0, 8.0, 8.0], [0.0, 0.1, 0.5, 0.8, 1.0])
        self.assert_reference_equal([3.25, 3.25, 3.25], [0.0, 0.2, 0.5, 1.0])

    def test_single_element_and_scalar_q(self):
        for q in (0.0, 0.2, 0.5, 1.0):
            self.assert_reference_equal([6.125], q)
            self.assertEqual(linear_quantile([6.125], q), 6.125)

    def test_multidimensional_sample_matches_default_axis_none(self):
        values = np.array([[8.0, 1.0], [5.0, 3.0]])
        self.assert_reference_equal(values, [0.0, 0.25, 0.5, 0.75, 1.0])

    def test_deterministic_random_finite_samples(self):
        rng = np.random.default_rng(20261201)
        for size in (1, 2, 3, 17, 1000):
            values = rng.normal(size=size)
            self.assert_reference_equal(values, [0.0, 0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975, 1.0])

    def test_invalid_probabilities_match_numpy_rejection(self):
        for q in (-0.01, 1.01, np.nan, np.inf):
            with self.subTest(q=q):
                with self.assertRaises(ValueError):
                    np.quantile([1.0, 2.0], q)
                with self.assertRaises(ValueError):
                    linear_quantile([1.0, 2.0], q)

    def test_empty_samples_are_rejected(self):
        with self.assertRaises((IndexError, ValueError)):
            np.quantile([], 0.5)
        with self.assertRaises(ValueError):
            linear_quantile([], 0.5)

    def test_invalid_input_domain(self):
        for values, q in (([1.0, np.nan], 0.5), ([1.0, np.inf], 0.5), ([[1.0], [2.0]], [[0.5]])):
            with self.subTest(values=values, q=q):
                with self.assertRaises(ValueError):
                    linear_quantile(values, q)

        for values, q in (([1.0, 2.0], 1.0 + 1e-12), ([1.0], 1j), (["not-a-number"], 0.5)):
            with self.subTest(values=values, q=q):
                with self.assertRaises((TypeError, ValueError)):
                    np.quantile(values, q)
                with self.assertRaises(ValueError):
                    linear_quantile(values, q)


if __name__ == "__main__":
    unittest.main()
