import unittest
import numpy as np
from from_scratch.models.activations import relu,leaky_relu,sigmoid,tanh,softmax

class ModelActivationTests(unittest.TestCase):
    def test_required_activations(self):
        x=np.array([-2.,0.,2.]);np.testing.assert_allclose(relu(x),[0,0,2]);np.testing.assert_allclose(leaky_relu(x,.2),[-.4,0,2])
        np.testing.assert_allclose(sigmoid(x),1/(1+np.exp(-x)));np.testing.assert_allclose(tanh(x),np.tanh(x))
        with self.assertRaises(ValueError):leaky_relu(x,-1)

    def test_stable_extreme_values(self):
        self.assertTrue(np.all(np.isfinite(sigmoid([-1000.,1000.]))))
        p=softmax([[1000.,999.,-1000.]])
        self.assertTrue(np.all(np.isfinite(p)));self.assertAlmostEqual(float(p.sum()),1)
        with self.assertRaises(ValueError):softmax([1,np.nan])

if __name__=='__main__':unittest.main()
