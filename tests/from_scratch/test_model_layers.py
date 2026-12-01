import unittest
import numpy as np
from from_scratch.models.layers import Linear, LayerNorm, Dropout, SpectralNormLinear
from from_scratch.models.parameters import ParameterCollection

class ModelLayerTests(unittest.TestCase):
    def test_linear_single_and_batched(self):
        l=Linear(2,2,weight=[[1,2],[-1,3]],bias=[.5,-.5])
        np.testing.assert_allclose(l([2,4]),[[10.5,9.5]])
        np.testing.assert_allclose(l([[2,4],[0,1]]),[[10.5,9.5],[2.5,2.5]])
        with self.assertRaises(ValueError):l(np.zeros((3,4)))
        with self.assertRaises(ValueError):Linear(2,2,weight=[[np.nan,0],[0,1]])

    def test_parameters_shape_and_key_validation(self):
        p=ParameterCollection({'weight':np.ones((2,3))})
        with self.assertRaises(ValueError):p.load_state_dict({'weight':np.ones((3,2))})
        with self.assertRaises(ValueError):p.load_state_dict({'other':np.ones((2,3))})

    def test_layernorm_and_dropout(self):
        x=np.array([[1,2,3],[4,4,4]],np.float32);y=LayerNorm(3)(x)
        self.assertAlmostEqual(float(y[0].mean()),0,places=6);self.assertAlmostEqual(float(y[0].var()),1,places=4)
        np.testing.assert_array_equal(y[1],np.zeros(3,np.float32))
        d=Dropout(.25);np.testing.assert_array_equal(d(np.ones((2,2)),training=False),np.ones((2,2)))
        np.testing.assert_allclose(d(np.ones((1,3)),training=True,mask=[[1,0,1]]),[[4/3,0,4/3]],atol=1e-7)
        with self.assertRaises(ValueError):Dropout(1)

    def test_spectral_norm_state_and_weight(self):
        w=np.array([[3.,1.],[0.,2.]],np.float32);sn=SpectralNormLinear(2,2,weight=w,bias=[0,0],u=[1,0],v=[1,0])
        np.testing.assert_allclose(sn.effective_weight(),w/3,rtol=0,atol=1e-7)
        before=sn.v.copy();sn.effective_weight(training=True);self.assertFalse(np.array_equal(before,sn.v))

if __name__=='__main__':unittest.main()
