"""Focused mathematical and simulator tests for Eve's empirical CMI."""
import unittest

import numpy as np

from src.bb84.alice import BASIS_X, BASIS_Z
from src.bb84.attacks import InterceptResendAttack
from src.bb84.bb84_engine_with_eve import (
    BB84Engine,
    _conditional_eve_mutual_information as cmi,
)
from src.bb84.controlled_rotation_probe import ControlledRotationProbe


class EveInformationTests(unittest.TestCase):
    def test_analytic_categorical_distributions_and_basis_conditioning(self):
        # Independent balanced bits: estimate is near the analytic value 0.
        rng = np.random.default_rng(42)
        a = rng.integers(0, 2, 30000)
        e = rng.integers(0, 2, 30000)
        b = np.resize([BASIS_Z, BASIS_X], len(a))
        self.assertLess(cmi(a, e, b), 0.002)
        balanced = np.tile([0, 1], 15000)
        self.assertAlmostEqual(
            cmi(balanced, balanced, np.repeat(BASIS_Z, len(balanced))), 1.0, places=12
        )

        # Exact P(E=A)=3/4 binary symmetric channel has 1-h2(1/4) CMI.
        a = np.tile([0, 0, 0, 0, 1, 1, 1, 1], 100)
        e = np.tile([0, 0, 0, 1, 1, 1, 1, 0], 100)
        expected = 1 - (-(.25*np.log2(.25) + .75*np.log2(.75)))
        self.assertAlmostEqual(cmi(a, e, np.repeat(BASIS_Z, len(a))), expected)

        # Eve observing only the announced basis adds no conditional information,
        # even when Alice's bit is deliberately correlated with that basis.
        bases = np.tile([BASIS_Z, BASIS_X], 400)
        self.assertEqual(cmi([0 if b == BASIS_Z else 1 for b in bases], bases, bases), 0.0)

    def test_missing_records_are_explicit_and_uninformative(self):
        a = np.tile([0, 1], 500)
        records = [(False, "MISSING", "MISSING")] * len(a)
        self.assertEqual(cmi(a, records, np.repeat(BASIS_Z, len(a))), 0.0)

    def test_seeded_attack_integrations_share_cmi_and_keep_references(self):
        for family in ("pir", "probe"):
            def run():
                engine = BB84Engine(alice_seed=14, bob_seed=27)
                attack = (InterceptResendAttack(alpha=.6, beta=.5, seed=39)
                          if family == "pir" else ControlledRotationProbe(.3))
                return engine.run(600, attack=attack, seed_simulator=51)

            result = run()
            repeated = run()
            self.assertEqual(result.eve_information_gain, repeated.eve_information_gain)
            self.assertTrue(0 <= result.eve_information_gain <= 1)
            self.assertEqual(len(result.sifted_indices), result.sifted_key_length)
            self.assertIn("empirical_conditional_mutual_information", result.attack_metadata)
            ref = result.attack_metadata.get(
                "theoretical_information_gain",
                result.attack_metadata.get("analytical_information_reference"),
            )
            self.assertIsNotNone(ref)
            if family == "pir":
                indices = result.sifted_indices
                self.assertTrue(all(
                    int(result.attack_metadata["eve_bits"][i]) == -1 or
                    int(result.attack_metadata["eve_bits"][i]) in (0, 1)
                    for i in indices
                ))


if __name__ == "__main__":
    unittest.main()
