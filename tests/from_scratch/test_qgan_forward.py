import unittest
from pathlib import Path
import numpy as np
from from_scratch.models import ConditionalQuantumGenerator,ConditionalDiscriminator

ROOT=Path(__file__).resolve().parents[2]

class QGANForwardTests(unittest.TestCase):
    def test_checkpoint_shapes_parameter_count_and_forward_contract(self):
        import torch
        ck=torch.load(ROOT/'checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt',map_location='cpu',weights_only=True)
        model=ConditionalQuantumGenerator(parameters={k:v.numpy() for k,v in ck['generator_state_dict'].items()}).eval()
        self.assertEqual((model.n_qubits,model.n_layers,model.latent_dim),(2,2,16))
        self.assertEqual((model.parameter_count,model.quantum_parameter_count,model.classical_parameter_count),(437,8,429))
        z=np.random.default_rng(19).normal(size=(4,16)).astype(np.float32);c=np.array([[.05,.008],[.08,.02],[.11,.04],[.07,.015]],np.float32)
        out,mid=model(z,c,return_intermediates=True,return_trace=True)
        self.assertEqual(out['quantum_states'].shape,(4,4));self.assertEqual(out['quantum_probabilities'].shape,(4,4))
        np.testing.assert_array_equal(out['initial_quantum_states'],np.tile([1,0,0,0],(4,1)))
        self.assertEqual(out['masked_policy'].shape,(4,5));self.assertEqual(out['family_weights'].shape,(4,2))
        np.testing.assert_allclose(out['quantum_probabilities'].sum(axis=1),1,atol=1e-7)
        np.testing.assert_allclose(np.sum(np.abs(out['quantum_states'])**2,axis=1),1,atol=1e-10)
        np.testing.assert_allclose(out['family_weights'].sum(axis=1),1,atol=1e-7)
        np.testing.assert_allclose(out['masked_policy'][:,2],out['family_weights'][:,0]*out['alpha'][:,0],atol=0)
        self.assertEqual(len(mid['gate_traces']),4);self.assertEqual(len(mid['gate_traces'][0]),14)
        d=ConditionalDiscriminator(parameters={k:v.numpy() for k,v in ck['discriminator_state_dict'].items()}).eval()
        self.assertEqual(d(out['masked_policy'],c).shape,(4,1))

    def test_readout_bounds_batches_and_bad_inputs(self):
        model=ConditionalQuantumGenerator(seed=3).eval();z=np.zeros((2,16),np.float32);c=np.array([[.08,.02],[.09,.03]],np.float32)
        first=model(z,c);second=model(z,c)
        np.testing.assert_array_equal(first['masked_policy'],second['masked_policy'])
        for key in ('family_weights','alpha','beta','theta_norm','masked_policy'):
            self.assertTrue(np.all(np.isfinite(first[key])))
        with self.assertRaises(ValueError):model(np.zeros((2,15)),c)
        with self.assertRaises(ValueError):model(z,np.zeros((2,3)))
        with self.assertRaises(ValueError):ConditionalQuantumGenerator(n_qubits=3)
        bad={'weights':np.zeros((1,2,2))}
        with self.assertRaises(ValueError):ConditionalQuantumGenerator(parameters=bad)

if __name__=='__main__':unittest.main()
