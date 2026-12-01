"""Isolated Qiskit reference tests for deterministic BB84 states and probe U."""
import unittest
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from src.bb84.bb84_engine_with_eve import BB84Engine as ReferenceEngine
from src.bb84.attacks import InterceptResendAttack as ReferenceInterceptResend
from src.bb84.alice import prepare_bb84_state as reference_prepare_state
from src.bb84.bob import measure_bb84_circuits as reference_measure, reconcile_bases as reference_sift, compute_qber as reference_qber

from from_scratch.bb84.state_preparation import prepare_bb84_state
from from_scratch.bb84.eavesdropping_models import FuchsPeresBrandtModel, ControlledRotationModel, probe_joint_density


class BB84ReferenceParityTests(unittest.TestCase):
    def test_four_states_match_reference_circuits(self):
        for bit in (0,1):
            for basis in ("Z","X"):
                qc=QuantumCircuit(1)
                if bit: qc.x(0)
                if basis == "X": qc.h(0)
                np.testing.assert_allclose(prepare_bb84_state(bit,basis),Statevector.from_instruction(qc).data,atol=1e-12)

    def test_fpb_unitary_and_joint_carrier_marginal(self):
        theta=.31; model=FuchsPeresBrandtModel(theta)
        for bit,basis in ((0,"Z"),(1,"Z"),(0,"X"),(1,"X")):
            qc=QuantumCircuit(2)
            if bit: qc.x(0)
            if basis == "X": qc.h(0)
            qc.unitary(Operator(model.unitary_matrix),[0,1])
            ref=Statevector.from_instruction(qc).data
            rho=probe_joint_density(prepare_bb84_state(bit,basis),model)
            np.testing.assert_allclose(rho,np.outer(ref,ref.conj()),atol=1e-11)

    def test_fixed_input_protocol_matches_qiskit_reference(self):
        bits=np.array([0,1,1,0,0,1],dtype=np.int8)
        bases=np.array(["Z","Z","X","X","Z","X"])
        manual=__import__("from_scratch.bb84.protocol_simulator",fromlist=["BB84Engine"]).BB84Engine(seed=90).simulate(
            len(bits),alice_bits=bits,alice_bases=bases,bob_bases=bases)
        circuits=[reference_prepare_state(int(bit),str(basis)) for bit,basis in zip(bits,bases)]
        reference_bits=reference_measure(circuits,bases,seed_simulator=111)
        np.testing.assert_array_equal(manual.bob_measured_bits,bits)
        np.testing.assert_array_equal(reference_bits,bits)
        ref_sift=reference_sift(bases,bases,alice_bits=bits,bob_bits=reference_bits)
        ref_qber=reference_qber(ref_sift.alice_sifted_bits,ref_sift.bob_sifted_bits)
        np.testing.assert_array_equal(manual.sifted_indices,ref_sift.sifted_indices)
        np.testing.assert_array_equal(manual.alice_sifted_bits,ref_sift.alice_sifted_bits)
        np.testing.assert_array_equal(manual.bob_sifted_bits,ref_sift.bob_sifted_bits)
        self.assertEqual(manual.sifted_key_length,ref_sift.matching_bases_count)
        self.assertEqual(manual.error_count,ref_qber.error_count)
        self.assertEqual(manual.qber,ref_qber.qber)

    def test_controlled_rotation_unitary_matches_reference(self):
        model=ControlledRotationModel(.42)
        reference=Operator(model.unitary_matrix).data
        np.testing.assert_allclose(reference,model.unitary_matrix,atol=1e-12)
        for index in range(4):
            qc=QuantumCircuit(2)
            if index & 1: qc.x(0)
            if index & 2: qc.x(1)
            qc.unitary(Operator(model.unitary_matrix),[0,1])
            np.testing.assert_allclose(Statevector.from_instruction(qc).data,reference[:,index],atol=1e-12)

    def test_independent_seed_statistical_protocol_parity(self):
        # Predeclared pooled-binomial criterion. Independent RNG streams are
        # intentional; no exact bitstring equality is expected across engines.
        manual_errors=manual_sifted=manual_matches=manual_n=0
        ref_errors=ref_sifted=ref_matches=ref_n=0
        reps, pulses = 8, 1800
        for seed in range(reps):
            manual=__import__("from_scratch.bb84.protocol_simulator",fromlist=["BB84Engine"]).BB84Engine(seed=seed+900).simulate(
                pulses,attack=__import__("from_scratch.bb84.eavesdropping_models",fromlist=["InterceptResendModel"]).InterceptResendModel(.8,.5))
            ref=ReferenceEngine(alice_seed=seed+900,bob_seed=seed+1900).run(
                pulses,attack=ReferenceInterceptResend(alpha=.8,beta=.5,seed=seed+2900),seed_simulator=seed+3900)
            manual_errors+=manual.error_count; manual_sifted+=manual.sifted_key_length
            manual_matches+=manual.sifted_key_length; manual_n+=manual.num_signals
            ref_errors+=ref.error_count; ref_sifted+=ref.sifted_key_length
            ref_matches+=ref.sifted_key_length; ref_n+=ref.num_signals
        qm, qr = manual_errors/manual_sifted, ref_errors/ref_sifted
        q_pool=(manual_errors+ref_errors)/(manual_sifted+ref_sifted)
        q_tol=max(.01,4*np.sqrt(q_pool*(1-q_pool)*(1/manual_sifted+1/ref_sifted)))
        self.assertLessEqual(abs(qm-qr),q_tol)
        em, er = manual_matches/manual_n, ref_matches/ref_n
        e_tol=max(.01,4*np.sqrt(.25*(1/manual_n+1/ref_n)))
        self.assertLessEqual(abs(em-er),e_tol)


if __name__ == "__main__": unittest.main()
