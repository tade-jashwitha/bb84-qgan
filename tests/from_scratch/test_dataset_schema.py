"""Frozen schema validation and project-defined policy feature ordering."""
import copy
import unittest
from pathlib import Path
import numpy as np
from src.dataset.schema import DatasetContainer as ReferenceContainer
from src.cgan.dataset import record_to_policy_tensors
from from_scratch.dataset import load_dataset,record_to_arrays,validate_dataset,DatasetValidationError

ROOT=Path(__file__).resolve().parents[2]


class DatasetSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.container=load_dataset(ROOT/"results/full_training_dataset.json")
        cls.reference=ReferenceContainer.load_json(ROOT/"results/full_training_dataset.json")
        cls.reference_by_id={record.sample_id:record for record in cls.reference.records}

    def test_record_schema_types_and_feature_shape(self):
        for record in self.container.records[:30]:
            c,a,i,w=record_to_arrays(record)
            self.assertEqual(c.shape,(2,));self.assertEqual(a.shape,(5,));self.assertEqual(i.shape,(1,))
            self.assertEqual(c.dtype,np.float32);self.assertEqual(a.dtype,np.float32)
            self.assertTrue(np.isfinite(w))

    def test_policy_features_match_reference_and_order(self):
        seen=set()
        for raw in self.container.records:
            if raw["attack_id"] in seen:continue
            rec=self.reference_by_id[raw["sample_id"]]
            c,a,i=record_to_policy_tensors(rec)
            mc,ma,mi,_=record_to_arrays(raw)
            np.testing.assert_allclose(mc,c.numpy(),atol=1e-7,rtol=0)
            np.testing.assert_allclose(ma,a.numpy(),atol=1e-7,rtol=0)
            np.testing.assert_allclose(mi,[i],atol=1e-7,rtol=0)
            seen.add(raw["attack_id"])
        self.assertEqual(len(seen),16)

    def test_invalid_missing_duplicate_and_range_data_rejected(self):
        sample=copy.deepcopy(self.container.records[0]);sample["raw_observation"].pop("n_test")
        with self.assertRaises(DatasetValidationError):validate_dataset({**self._root(),"records":[sample],"total_records":1})
        sample=copy.deepcopy(self.container.records[0]);sample["attack_family"]="unknown"
        with self.assertRaises(DatasetValidationError):record_to_arrays(sample)
        sample=copy.deepcopy(self.container.records[0]);sample["condition"]["q_budget"]=1.5
        with self.assertRaises(DatasetValidationError):record_to_arrays(sample)
        root=self._root();root["total_records"]=2;root["records"]=[self.container.records[0]]*2
        with self.assertRaises(DatasetValidationError):validate_dataset(root)

    def _root(self):
        return {"schema_version":"1.0.0","dataset_type":"full","created_at_utc":"synthetic",
            "total_records":0,"total_conditions":1,"total_attacks":1,"total_seeds":1,
            "records":[],"hardware_info":{},"summary_statistics":{}}


if __name__=="__main__":unittest.main()
