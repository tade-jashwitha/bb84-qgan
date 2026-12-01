"""From-scratch BB84 mathematics and fixed-input protocol regression tests."""
import unittest
import numpy as np

from from_scratch.bb84 import (BB84Engine, InterceptResendModel, FuchsPeresBrandtModel,
    ControlledRotationModel, prepare_bb84_state, born_probabilities, reconcile_bases,
    error_statistics, conditional_mutual_information)
from from_scratch.quantum.noise_models import build_depolarizing_noise_model
from from_scratch.bb84.protocol_metrics import binary_entropy


class BB84ProtocolTests(unittest.TestCase):
    def test_four_states_and_orthogonality(self):
        expected = [np.array([1,0]), np.array([0,1]), np.array([1,1])/np.sqrt(2), np.array([1,-1])/np.sqrt(2)]
        actual = [prepare_bb84_state(0,"Z"), prepare_bb84_state(1,"Z"), prepare_bb84_state(0,"X"), prepare_bb84_state(1,"X")]
        for x,y in zip(actual,expected): np.testing.assert_allclose(x,y,atol=1e-12)
        for first,second in ((0,1),(2,3)): self.assertAlmostEqual(abs(np.vdot(actual[first],actual[second])),0.0,places=12)

    def test_matching_and_incompatible_basis_born_probabilities(self):
        for bit in (0,1):
            np.testing.assert_allclose(born_probabilities(prepare_bb84_state(bit,"Z"),"Z"), np.eye(2)[bit], atol=1e-12)
            np.testing.assert_allclose(born_probabilities(prepare_bb84_state(bit,"X"),"X"), np.eye(2)[bit], atol=1e-12)
            np.testing.assert_allclose(born_probabilities(prepare_bb84_state(bit,"Z"),"X"), [0.5,0.5], atol=1e-12)
            np.testing.assert_allclose(born_probabilities(prepare_bb84_state(bit,"X"),"Z"), [0.5,0.5], atol=1e-12)

    def test_fixed_input_noiseless_protocol_and_empty_key(self):
        bits=np.array([0,1,1,0],np.int8); bases=np.array(["Z","X","Z","X"]); bob=np.array(["Z","Z","X","X"])
        out=BB84Engine(seed=17).simulate(4,alice_bits=bits,alice_bases=bases,bob_bases=bob)
        np.testing.assert_array_equal(out.bob_measured_bits[[0,3]],[0,0])
        np.testing.assert_array_equal(out.sifted_indices,[0,3])
        np.testing.assert_array_equal(out.alice_sifted_bits,[0,0]); np.testing.assert_array_equal(out.bob_sifted_bits,[0,0])
        self.assertEqual((out.qber,out.error_count,out.sifted_key_length,out.sifting_efficiency),(0.0,0,2,0.5))
        empty=reconcile_bases(["Z","Z"],["X","X"],[0,1],[1,0])
        self.assertEqual(error_statistics(empty["alice_sifted_bits"],empty["bob_sifted_bits"]),{"error_count":0,"total_bits":0,"qber":0.0})

    def test_sifting_and_basis_error_diagnostics(self):
        s=reconcile_bases(["Z","X","Z"],["Z","X","X"],[0,0,1],[1,0,0])
        np.testing.assert_array_equal(s["sifted_indices"],[0,1])
        self.assertEqual(error_statistics(s["alice_sifted_bits"],s["bob_sifted_bits"])["qber"],0.5)

    def test_pir_seeded_reproducibility_and_metrics(self):
        attack=InterceptResendModel(alpha=1,beta=.5)
        first=BB84Engine(seed=312).simulate(500,attack=attack)
        second=BB84Engine(seed=312).simulate(500,attack=attack)
        np.testing.assert_array_equal(first.alice_bits,second.alice_bits)
        np.testing.assert_array_equal(first.bob_measured_bits,second.bob_measured_bits)
        np.testing.assert_array_equal(first.attack_metadata["eve_bits"],second.attack_metadata["eve_bits"])
        self.assertAlmostEqual(first.attack_metadata["theoretical_qber"],.25)
        self.assertAlmostEqual(first.attack_metadata["theoretical_information_gain"],1.0-binary_entropy(.25))

    def test_channel_integration_and_attack_boundaries(self):
        noise=build_depolarizing_noise_model(.2)
        out=BB84Engine(seed=19).simulate(200,noise=noise)
        self.assertEqual(out.noise_type,"depolarizing")
        self.assertEqual(out.num_signals,200)
        for angle in (0.0,np.pi/2):
            attack=FuchsPeresBrandtModel(angle)
            self.assertTrue(np.isfinite(attack.theoretical_information_gain()))
            BB84Engine(seed=22).simulate(40,attack=attack)
        cr=ControlledRotationModel(.4)
        result=BB84Engine(seed=23).simulate(100,attack=cr)
        self.assertEqual(len(result.attack_metadata["eve_bits"]),100)
        self.assertTrue(0 <= result.eve_information_gain <= 1)

    def test_channel_noise_metrics_and_intercept_placement(self):
        noise=build_depolarizing_noise_model(.2)
        rng=np.random.default_rng(661)
        n=5000
        bits=rng.integers(0,2,size=n,dtype=np.int8)
        bases=np.full(n,"Z")
        direct=BB84Engine(seed=662).simulate(n,noise=noise,alice_bits=bits,alice_bases=bases,bob_bases=bases)
        self.assertLess(abs(direct.qber-.1),.02)
        attack=InterceptResendModel(alpha=1,beta=1)
        before=BB84Engine(seed=663,noise_placement="before_eve").simulate(n,attack=attack,noise=noise,
            alice_bits=bits,alice_bases=bases,bob_bases=bases)
        after=BB84Engine(seed=663,noise_placement="transit").simulate(n,attack=attack,noise=noise,
            alice_bits=bits,alice_bases=bases,bob_bases=bases)
        before_eve_error=np.mean(before.attack_metadata["eve_bits"] != bits)
        after_eve_error=np.mean(after.attack_metadata["eve_bits"] != bits)
        self.assertLess(abs(before_eve_error-.1),.02)
        self.assertEqual(after_eve_error,0.0)
        self.assertLess(abs(before.qber-.1),.02)
        self.assertLess(abs(after.qber-.1),.02)

    def test_conditional_information_edges_and_validation(self):
        self.assertEqual(conditional_mutual_information([],[],[]),0.0)
        self.assertEqual(conditional_mutual_information([0,1],[0,1],["Z","Z"]),1.0)
        self.assertEqual(conditional_mutual_information([0,1],[1,0],["Z","Z"]),1.0)
        with self.assertRaises(ValueError): prepare_bb84_state(2,"Z")
        with self.assertRaises(ValueError): BB84Engine().simulate(2,alice_bits=[0,1],alice_bases=["Z","X"],bob_bases=["Q","X"])
        with self.assertRaises(ValueError): BB84Engine().simulate(0)


if __name__ == "__main__": unittest.main()
