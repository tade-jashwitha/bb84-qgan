"""Condition scaling parity against the original float32 Torch normalizer."""
import unittest
from pathlib import Path
import numpy as np
import torch
from src.dataset.schema import DatasetContainer as RefContainer
from src.cgan.normalization import ConditionNormalizer as RefNormalizer
from from_scratch.dataset import load_dataset,ConditionNormalizer

ROOT=Path(__file__).resolve().parents[2]


class NormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=load_dataset(ROOT/"results/full_training_dataset.json")
        cls.ref=RefContainer.load_json(ROOT/"results/full_training_dataset.json")

    def test_reference_modes_and_roundtrip_float32(self):
        x=np.asarray([[.05,0.0],[.08,.013625],[.11,.036],[.12,.04]],dtype=np.float32)
        for mode in ("raw","identity","zscore","minmax"):
            manual=ConditionNormalizer(mode);reference=RefNormalizer(mode)
            actual=manual.transform(x);expected=reference.transform(torch.tensor(x)).numpy()
            np.testing.assert_allclose(actual,expected,atol=2e-8,rtol=2e-7)
            inv=manual.inverse_transform(actual)
            inv_ref=reference.inverse_transform(torch.tensor(actual)).numpy()
            np.testing.assert_allclose(inv,inv_ref,atol=2e-8,rtol=2e-7)
            np.testing.assert_allclose(inv,x,atol=2e-8,rtol=2e-7)

    def test_fit_uses_training_records_only_population_std(self):
        manual=ConditionNormalizer.fit_from_training_records(self.raw.records,mode="zscore")
        reference=RefNormalizer.fit_from_training_records(self.ref.records,mode="zscore")
        np.testing.assert_allclose(manual.mean,reference.mean,atol=1e-15)
        np.testing.assert_allclose(manual.std,reference.std,atol=1e-15)
        self.assertEqual(manual.std,np.maximum(1e-6,manual.std).tolist())
        # Validation/test values cannot influence the fit.
        train=[r for r in self.raw.records if r["condition"]["partition"]=="train"]
        fit=ConditionNormalizer.fit_from_training_records(train,mode="zscore")
        np.testing.assert_array_equal(fit.mean,manual.mean)

    def test_constant_features_use_original_epsilon_and_no_clipping(self):
        n=ConditionNormalizer("zscore",mean=[.1,.2],std=[0,0],min_val=[.1,.2],max_val=[.1,.2])
        self.assertEqual(n.std,[1e-6,1e-6]);self.assertEqual(n.range,[1e-6,1e-6])
        out=n.transform(np.array([[.1,.2],[.10001,.20001]],np.float64))
        self.assertTrue(np.all(np.isfinite(out)))
        mm=ConditionNormalizer("minmax",min_val=[0,0],max_val=[0,0])
        self.assertGreater(mm.transform(np.array([[1.,1.]]))[0,0],1.0)


if __name__=="__main__":unittest.main()
