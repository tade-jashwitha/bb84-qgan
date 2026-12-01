import unittest
from pathlib import Path
import numpy as np
import torch
from src.qgan.quantum_generator_v4 import ConditionalQuantumGeneratorV4 as TorchQGAN
from from_scratch.models.quantum_input_encoder import V4QuantumEncoder

ROOT=Path(__file__).resolve().parents[2]

class QuantumEncoderTests(unittest.TestCase):
    def test_encoder_matches_checkpoint_reference_and_clipping(self):
        ck=torch.load(ROOT/'checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt',map_location='cpu',weights_only=True)
        ref=TorchQGAN().eval();ref.load_state_dict(ck['generator_state_dict'],strict=True)
        enc=V4QuantumEncoder(parameters={k:v.numpy() for k,v in ck['generator_state_dict'].items()})
        z=np.random.default_rng(12).normal(size=(4,16)).astype(np.float32)
        c=np.array([[.05,.008],[.08,.02],[.11,.04],[-1.,2.]],np.float32)
        actual=enc(z,c)
        with torch.no_grad():
            tc=torch.clamp(ref.normalized_conditions(torch.from_numpy(c)),-4,4)
            tz=np.pi*torch.tanh(ref.latent_encoder(torch.from_numpy(z)))
            ta=np.pi*torch.tanh(ref.condition_encoder(tc))
        np.testing.assert_allclose(actual['condition_scaled'],tc.numpy(),atol=1e-7,rtol=1e-7)
        np.testing.assert_allclose(actual['z_angles'],tz.numpy(),atol=5e-7,rtol=1e-6)
        np.testing.assert_allclose(actual['condition_angles'],ta.numpy(),atol=5e-7,rtol=1e-6)
        self.assertTrue(np.all(np.abs(actual['condition_scaled'])<=4))

    def test_encoder_validation_and_reproducible_initialized_parameters(self):
        a=V4QuantumEncoder(seed=8);b=V4QuantumEncoder(seed=8)
        np.testing.assert_array_equal(a.latent_encoder.weight,b.latent_encoder.weight)
        with self.assertRaises(ValueError):a(np.zeros((2,15)),np.zeros((2,2)))
        with self.assertRaises(ValueError):a(np.zeros((2,16)),np.zeros((3,2)))
        with self.assertRaises(ValueError):a(np.zeros((0,16)),np.zeros((0,2)))
        with self.assertRaises(ValueError):V4QuantumEncoder(n_qubits=3)

if __name__=='__main__':unittest.main()
