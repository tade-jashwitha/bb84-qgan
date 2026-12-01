import unittest
import numpy as np
from from_scratch.models.parameterized_quantum_circuit import V4ParameterizedCircuit

class ParameterizedCircuitTests(unittest.TestCase):
    def test_zero_angles_basis_order_norm_and_operations(self):
        weights=np.zeros((2,2,2));circ=V4ParameterizedCircuit()
        result=circ.run([0,0],[0,0],weights,return_trace=True)
        np.testing.assert_allclose(result['state'],[1,0,0,0],atol=0)
        np.testing.assert_array_equal(result['initial_state'],[1,0,0,0])
        np.testing.assert_allclose(result['probabilities'],[1,0,0,0],atol=0)
        self.assertEqual(len(result['operations']),14);self.assertEqual(len(result['trace']),14)
        self.assertEqual([op[0] for op in result['operations']].count('CNOT'),2)
        self.assertAlmostEqual(float(np.vdot(result['state'],result['state']).real),1,places=12)

    def test_batched_actual_circuit_and_no_entanglement_variant(self):
        rng=np.random.default_rng(52);angles=rng.normal(size=(3,2));weights=rng.normal(size=(2,2,2))*.1
        full=V4ParameterizedCircuit().run_batch(angles,angles*.3,weights)
        noent=V4ParameterizedCircuit(entanglement=False).run_batch(angles,angles*.3,weights)
        self.assertEqual(full['states'].shape,(3,4));self.assertEqual(full['probabilities'].shape,(3,4))
        np.testing.assert_allclose(np.sum(np.abs(full['states'])**2,axis=1),1,atol=1e-10)
        self.assertTrue(np.all(full['probabilities']>=0))
        np.testing.assert_allclose(full['probabilities'].sum(axis=1),1,atol=1e-10)
        self.assertEqual(len(full['operations']),14);self.assertEqual(len(noent['operations']),12)
        self.assertGreater(float(np.max(np.abs(full['probabilities']-noent['probabilities']))),1e-6)
        psi=full['states'][0];phase=np.exp(.37j)
        overlap=np.vdot(phase*psi,psi);self.assertLess(float(np.max(np.abs(psi-phase*psi*(overlap/abs(overlap))))),1e-12)

    def test_invalid_circuit_parameters_rejected(self):
        circuit=V4ParameterizedCircuit()
        for args in (([0],[0,0],np.zeros((2,2,2))),([0,0],[0,0],np.zeros((1,2,2))),([np.nan,0],[0,0],np.zeros((2,2,2)))):
            with self.assertRaises(ValueError):circuit.run(*args)
        with self.assertRaises(ValueError):V4ParameterizedCircuit(n_layers=0)
        with self.assertRaises(ValueError):V4ParameterizedCircuit(n_qubits=3)

if __name__=='__main__':unittest.main()
