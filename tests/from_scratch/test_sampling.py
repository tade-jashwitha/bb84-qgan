"""Explicit weighted sampling and sequential minibatch equivalence tests."""
import unittest
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.dataset.schema import DatasetContainer as RefContainer
from src.cgan.dataset import BB84PolicyDataset as RefPolicyDataset
from from_scratch.dataset import (load_dataset,PolicyDataset,BatchIterator,
    normalized_sample_probabilities,sample_indices)

ROOT=Path(__file__).resolve().parents[2]


class SamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path=ROOT/"results/full_training_dataset.json"
        cls.manual=load_dataset(cls.path)
        cls.reference=RefContainer.load_json(cls.path)

    def test_filtered_arrays_and_sample_weights_match_reference(self):
        for part in ("train","val","test"):
            m=PolicyDataset.from_records(self.manual.records,partition=part,filter_feasible=True,tau_I=.1,include_null=False)
            r=RefPolicyDataset(self.reference.records,partition=part,filter_feasible=True,tau_I=.1,include_null=False)
            self.assertEqual(len(m),len(r))
            np.testing.assert_allclose(m.conditions,r.conditions.numpy(),atol=2e-8,rtol=2e-7)
            np.testing.assert_allclose(m.policies,r.policies.numpy(),atol=2e-8,rtol=2e-7)
            np.testing.assert_allclose(m.info_gains,r.info_gains.numpy(),atol=2e-8,rtol=2e-7)
            refw=r.sample_weights.numpy();refp=refw/refw.sum()
            np.testing.assert_allclose(m.sample_probabilities,refp,atol=1e-12,rtol=1e-10)
            np.testing.assert_allclose(m.sample_weights,refw,atol=1e-12,rtol=1e-10)

    def test_fixed_sequential_batches_match_torch_dataloader(self):
        records=self.manual.records[:13]
        m=PolicyDataset.from_records(records,partition=None,filter_feasible=False,include_null=True)
        r=RefPolicyDataset(self.reference.records[:13],partition=None,filter_feasible=False,include_null=True)
        manual_batches=list(BatchIterator(m,5,shuffle=False))
        reference_batches=list(DataLoader(r,batch_size=5,shuffle=False))
        self.assertEqual([len(b["indices"]) for b in manual_batches],[5,5,3])
        for mb,rb in zip(manual_batches,reference_batches):
            for key in ("condition","policy","info_gain","weight"):
                np.testing.assert_allclose(mb[key],rb[key].numpy(),atol=2e-8,rtol=2e-7)

    def test_weighted_sampling_probability_and_empirical_rate(self):
        weights=np.array([1.,2.,7.]);expected=np.array([.1,.2,.7])
        np.testing.assert_allclose(normalized_sample_probabilities(weights),expected,atol=1e-15)
        a=sample_indices(weights,100000,np.random.default_rng(301),replacement=True)
        freq=np.bincount(a,minlength=3)/len(a)
        for observed,p in zip(freq,expected):self.assertLess(abs(observed-p),5*np.sqrt(p*(1-p)/len(a)))
        first=sample_indices(weights,20,np.random.default_rng(302),True)
        second=sample_indices(weights,20,np.random.default_rng(302),True)
        np.testing.assert_array_equal(first,second)

    def test_without_replacement_and_invalid_sampling_inputs(self):
        idx=sample_indices([1,2,3],3,np.random.default_rng(4),replacement=False)
        self.assertEqual(set(idx),{0,1,2})
        with self.assertRaises(ValueError):sample_indices([1,0],2,np.random.default_rng(5),replacement=False)
        with self.assertRaises(ValueError):normalized_sample_probabilities([0,0])
        empty=PolicyDataset.from_records([],partition="train")
        self.assertEqual(empty.conditions.shape,(0,2));self.assertEqual(empty.policies.shape,(0,5))
        self.assertEqual(len(BatchIterator(empty,8)),0)

    def test_unweighted_training_shuffle_is_seeded_permutation(self):
        data=PolicyDataset.from_records(self.manual.records[:25],partition=None,
            filter_feasible=False,include_null=True)
        a=BatchIterator(data,6,shuffle=True,seed=912).indices()
        b=BatchIterator(data,6,shuffle=True,seed=912).indices()
        np.testing.assert_array_equal(a,b)
        self.assertEqual(set(a),set(range(25)))


if __name__=="__main__":unittest.main()
