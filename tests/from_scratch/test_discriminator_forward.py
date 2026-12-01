import unittest
import numpy as np
from from_scratch.models.conditional_discriminator import ConditionalDiscriminator

class DiscriminatorForwardTests(unittest.TestCase):
    def test_default_dimensions_logits_and_parameter_count(self):
        d=ConditionalDiscriminator(seed=2).eval();a=np.zeros((4,5),np.float32);c=np.zeros((4,2),np.float32)
        logits,mid=d(a,c,return_intermediates=True)
        self.assertEqual(logits.shape,(4,1));self.assertEqual(mid['net.0'].shape,(4,128));self.assertEqual(mid['net.3'].shape,(4,64))
        self.assertEqual(d.parameter_count, 9345)
        self.assertTrue(np.all(np.isfinite(logits)))

    def test_dimensions_dropout_reproducibility(self):
        d=ConditionalDiscriminator(hidden_dims=(4,3),use_spectral_norm=False,seed=7).train();a=np.zeros((2,5));c=np.ones((2,2))
        np.testing.assert_array_equal(d(a,c,rng=np.random.default_rng(4)),d(a,c,rng=np.random.default_rng(4)))
        with self.assertRaises(ValueError):d(a,np.zeros((2,3)))

if __name__=='__main__':unittest.main()
