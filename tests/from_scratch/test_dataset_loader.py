"""Read-only frozen JSON loading, metadata, and split integrity tests."""
import unittest
from pathlib import Path
from from_scratch.dataset import load_dataset,inspect_dataset,verify_partition_integrity

ROOT=Path(__file__).resolve().parents[2]


class DatasetLoaderTests(unittest.TestCase):
    def test_frozen_dataset_counts_and_metadata_are_self_consistent(self):
        for name in ("full_training_dataset.json","full_training_dataset_v2.json"):
            info=inspect_dataset(ROOT/"results"/name)
            self.assertEqual(info["loaded_records"],info["declared_records"])
            self.assertEqual(sum(info["partition_counts"].values()),info["loaded_records"])
            self.assertEqual(info["partition_counts"]["unassigned"],0)
            self.assertEqual(info["schema_version"],"1.0.0")

    def test_condition_grouping_and_partition_disjointness(self):
        for name in ("full_training_dataset.json","full_training_dataset_v2.json"):
            d=load_dataset(ROOT/"results"/name)
            integrity=verify_partition_integrity(d.records)
            self.assertEqual(integrity["overlap_counts"],{"train_val":0,"train_test":0,"val_test":0})
            self.assertEqual(sum(integrity["condition_counts"].values()),d.total_conditions)
            parts={part:set() for part in ("train","val","test")}
            for cid,partition_tuple in integrity["condition_partitions"].items():
                parts[partition_tuple[0]].add(cid)
            self.assertFalse(parts["train"]&parts["val"])
            self.assertFalse(parts["train"]&parts["test"])
            self.assertFalse(parts["val"]&parts["test"])


if __name__=="__main__":unittest.main()
