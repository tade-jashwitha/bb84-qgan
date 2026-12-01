import unittest
import numpy as np
from from_scratch.models.gumbel import gumbel_softmax

class GumbelTests(unittest.TestCase):
    def test_fixed_uniform_soft_and_hard_forward(self):
        logits=np.array([[.2,-.1,.5]]);u=np.array([[.3,.7,.4]]);g=-np.log(-np.log(u));v=(logits+g)/.7;q=np.exp(v-np.max(v));q/=q.sum()
        np.testing.assert_allclose(gumbel_softmax(logits,.7,uniform=u),q,atol=1e-14)
        hard=gumbel_softmax(logits,.7,uniform=u,hard=True);self.assertEqual(float(hard.sum()),1);self.assertEqual(np.argmax(hard),np.argmax(q))

    def test_reproducible_validation_and_tie(self):
        x=np.zeros((4,2));np.testing.assert_array_equal(gumbel_softmax(x,.8,rng=np.random.default_rng(5)),gumbel_softmax(x,.8,rng=np.random.default_rng(5)))
        for t in (0,-1,np.nan,np.inf):
            with self.assertRaises(ValueError):gumbel_softmax(x,t)
        with self.assertRaises(ValueError):gumbel_softmax(x,1,uniform=np.zeros_like(x))
        np.testing.assert_array_equal(gumbel_softmax([[0.,0.]],1,uniform=[[.5,.5]],hard=True),[[1.,0.]])
        x=np.zeros((2,3,4));u=np.full_like(x,.5);hot=gumbel_softmax(x,1,uniform=u,hard=True,axis=1)
        self.assertEqual(hot.shape,x.shape);self.assertTrue(np.all(hot.sum(axis=1)==1))

if __name__=='__main__':unittest.main()
