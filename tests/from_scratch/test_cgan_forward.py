import unittest
import numpy as np
from from_scratch.models.classical_conditional_generator import ConditionalGenerator,canonical_mask_policy

class GeneratorForwardTests(unittest.TestCase):
    def test_research_architecture_shapes_and_intermediates(self):
        g=ConditionalGenerator(seed=3);z=np.zeros((3,16),np.float32);c=np.array([[.05,.01],[.08,.02],[.11,.03]],np.float32)
        out,mid=g(z,c,return_intermediates=True,use_gumbel=False)
        self.assertEqual(out['masked_policy'].shape,(3,5));self.assertEqual(out['family_weights'].shape,(3,2))
        self.assertEqual(out['alpha'].shape,(3,1));self.assertEqual(mid['trunk.4'].shape,(3,128))
        self.assertEqual(g.parameter_count, 20101)
        np.testing.assert_allclose(out['family_weights'].sum(axis=1),1,atol=1e-7)
        self.assertTrue(np.all((out['masked_policy']>=0)&(out['masked_policy']<=1)))

    def test_training_gumbel_masking_and_dimensions(self):
        g=ConditionalGenerator(latent_dim=2,hidden_dims=(4,),seed=1).train()
        out=g(np.zeros((2,2)),np.zeros((2,2)),rng=np.random.default_rng(1));self.assertEqual(out['family_weights'].shape,(2,2))
        np.testing.assert_allclose(canonical_mask_policy([[1,0]],[[.2]],[[.3]],[[.4]]),[[1,0,.2,.3,0]])
        with self.assertRaises(ValueError):g(np.zeros((1,3)),np.zeros((1,2)))

if __name__=='__main__':unittest.main()
