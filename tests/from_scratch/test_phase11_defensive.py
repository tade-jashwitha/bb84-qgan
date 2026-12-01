"""Phase 11 defensive dataset and NumPy baseline tests (counted separately)."""
import ast
import builtins
import copy
import pathlib
import unittest
from unittest.mock import patch
import numpy as np

from from_scratch.defensive.dataset import (
    FEATURES, TARGET, generate_dataset, record_features, validate_dataset,
)
from from_scratch.defensive.baselines import (
    _arrays, _linear_train, _mlp_train, _scale_fit, evaluate_regression,
)


class DefensiveDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = generate_dataset(n_signals=(128,), seeds=(42,))

    def test_generation_reproducibility_and_unique_record_provenance(self):
        other = generate_dataset(n_signals=(128,), seeds=(42,))
        self.assertEqual(self.records, other)
        q = validate_dataset(self.records)
        self.assertEqual(q["records"], q["unique_ids"])
        self.assertEqual(q["records"], q["unique_simulation_seeds"])
        self.assertEqual(len({r["scenario_group_id"] for r in self.records}), 120)
        self.assertEqual(q["duplicate_feature_vectors"], 3)
        self.assertEqual(q["cross_partition_feature_vectors"], 3)

    def test_probability_and_count_ranges_and_basis_reconciliation(self):
        for r in self.records:
            o=r["observed"]
            self.assertLessEqual(0,o["error_count"]); self.assertLessEqual(o["error_count"],o["sifted_count"])
            self.assertEqual(o["z_sifted_count"]+o["x_sifted_count"],o["sifted_count"])
            for key in FEATURES:
                if key.endswith(("qber","lcb","ucb")):
                    self.assertTrue(0.0 <= o[key] <= 1.0)

    def test_partition_groups_and_feature_target_separation(self):
        partitions={}
        for r in self.records:
            partitions.setdefault(r["scenario_group_id"],set()).add(r["partition"])
            self.assertEqual(len(record_features(r)),len(FEATURES))
            self.assertNotIn(TARGET,r["observed"])
            self.assertFalse(set(FEATURES)&set(r["ground_truth"]))
        self.assertTrue(all(len(v)==1 for v in partitions.values()))
        self.assertEqual({"train","validation","test","heldout_distribution"},{r["partition"] for r in self.records})
        bad=copy.deepcopy(self.records); clone=copy.deepcopy(bad[0])
        clone["record_id"]="partition-leak-check"; clone["simulation_seed"]=2**32-1
        clone["partition"]="validation"; clone["replicate"]=99
        bad.append(clone)
        with self.assertRaises(ValueError): validate_dataset(bad)

    def test_invalid_counts_and_schema_are_rejected(self):
        bad=copy.deepcopy(self.records); bad[0]["observed"]["error_count"]=bad[0]["observed"]["sifted_count"]+1
        with self.assertRaises(ValueError): validate_dataset(bad)
        bad=copy.deepcopy(self.records); bad[0]["observed"].pop("z_error_count")
        with self.assertRaises(ValueError): validate_dataset(bad)
        bad=copy.deepcopy(self.records); bad[0]["observed"]["wilson_ucb"]=0.0
        with self.assertRaises(ValueError): validate_dataset(bad)
        bad=copy.deepcopy(self.records); bad[0]["ground_truth"][TARGET]=1.0
        with self.assertRaises(ValueError): validate_dataset(bad)

    def test_duplicate_id_and_seed_are_rejected(self):
        bad=copy.deepcopy(self.records); bad[1]["record_id"]=bad[0]["record_id"]
        with self.assertRaises(ValueError): validate_dataset(bad)
        bad=copy.deepcopy(self.records); bad[1]["simulation_seed"]=bad[0]["simulation_seed"]
        with self.assertRaises(ValueError): validate_dataset(bad)
        bad=copy.deepcopy(self.records); duplicate=copy.deepcopy(bad[0]); duplicate["record_id"]="different-id"; bad.append(duplicate)
        with self.assertRaisesRegex(ValueError,"exact duplicate record"): validate_dataset(bad)

    def test_target_leakage_is_rejected(self):
        bad=copy.deepcopy(self.records); bad[0]["observed"][TARGET]=bad[0]["ground_truth"][TARGET]
        with self.assertRaises(ValueError): validate_dataset(bad)

    def test_train_only_scaling(self):
        x,y=_arrays(self.records)
        train=np.asarray([r["partition"]=="train" for r in self.records])
        mu,sd=_scale_fit(x[train])
        np.testing.assert_allclose(mu,x[train].mean(axis=0))
        expected=x[train].std(axis=0); expected[expected<1e-12]=1.0
        np.testing.assert_allclose(sd,expected)
        self.assertFalse(np.allclose(mu,x.mean(axis=0)))

    def test_baseline_gradient_training_seed_reproducible(self):
        x=np.array([[0.,0.],[1.,1.],[2.,2.]])
        y=np.array([0.,.2,.4])
        real_import=builtins.__import__
        def guarded(name,*args,**kwargs):
            if name.split(".")[0] in {"torch","qiskit","pennylane","scipy"}:
                raise AssertionError("framework import attempted by production baseline")
            return real_import(name,*args,**kwargs)
        with patch("builtins.__import__",side_effect=guarded):
            a=_mlp_train(x,y,11,epochs=8); b=_mlp_train(x,y,11,epochs=8)
        for key in a: np.testing.assert_array_equal(a[key],b[key])
        line_weights=_linear_train(np.array([[0.],[1.],[2.]]),np.array([1.,3.,5.]),epochs=1200)
        np.testing.assert_allclose(line_weights,[1.9985,1.001],atol=.01)

    def test_metric_calculation_and_bootstrap_reproducibility(self):
        records=self.records[:4]; truth=np.array([r["ground_truth"][TARGET] for r in records])
        pred=truth+np.array([.01,-.02,.03,-.04])
        m=evaluate_regression(pred,truth,records,seed=73,bootstrap_reps=100)
        self.assertAlmostEqual(m["mae"],.025)
        self.assertAlmostEqual(m["bias"],-.005)
        m2=evaluate_regression(pred,truth,records,seed=73,bootstrap_reps=100)
        self.assertEqual(m["group_bootstrap_mae_95_percentile_interval"],m2["group_bootstrap_mae_95_percentile_interval"])

    def test_numpy_only_production_dependencies(self):
        root=pathlib.Path(__file__).resolve().parents[2]/"from_scratch"/"defensive"
        for path in root.glob("*.py"):
            tree=ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node,ast.Import):
                    self.assertTrue(all(a.name.split(".")[0] in {"numpy","time","dataclasses","hashlib","json","math","pathlib","platform"} for a in node.names),path.name)
                if isinstance(node,ast.ImportFrom) and node.level==0:
                    self.assertIn((node.module or "").split(".")[0].strip("_"),{"future","numpy","time","dataclasses","hashlib","json","math","pathlib","platform","from_scratch"},path.name)


if __name__=="__main__": unittest.main()
