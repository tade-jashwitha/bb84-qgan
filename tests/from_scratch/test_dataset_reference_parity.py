"""Statistical and frozen-record parity with isolated source references."""
import unittest
from pathlib import Path
from src.dataset.statistics import compute_wilson_score_interval as ref_wilson
from src.dataset.statistics import classify_feasibility as ref_classify
from from_scratch.dataset import load_dataset
from from_scratch.statistics import wilson_interval,classify_feasibility

ROOT=Path(__file__).resolve().parents[2]


class DatasetStatisticalParityTests(unittest.TestCase):
    def test_all_frozen_feasibility_labels_recompute_exactly(self):
        max_error=0.0;records_seen=0
        for name in ("full_training_dataset.json","full_training_dataset_v2.json"):
            d=load_dataset(ROOT/"results"/name)
            for r in d.records:
                raw=r["raw_observation"];derived=r["derived_evaluation"]
                k,n=raw["error_count_test"],raw["n_test"]
                conf=derived["confidence_level"];budget=r["condition"]["q_budget"]
                m=wilson_interval(k,n,conf);ref=ref_wilson(k,n,conf)
                for key in ("center","lcb","ucb","margin"):
                    error=abs(getattr(m,key)-getattr(ref,key));max_error=max(max_error,error)
                    self.assertLessEqual(error,1e-10)
                label=classify_feasibility(m.lcb,m.ucb,budget)
                self.assertEqual(label,ref_classify(ref.lcb,ref.ucb,budget).value)
                self.assertEqual(label,derived["feasibility_category"])
                records_seen+=1
        self.assertGreater(records_seen,0)
        self.__class__.max_wilson_error=max_error

    def test_fixed_qber_perturbation_sensitivity_not_a_method_change(self):
        """A fixed ±1%-point scenario shows boundary sensitivity on identical records."""
        delta=.01; changed={-1:0,1:0};n_checked=0
        d=load_dataset(ROOT/"results/full_training_dataset_v2.json")
        for r in d.records:
            raw=r["raw_observation"];n=raw["n_test"];k=raw["error_count_test"]
            budget=r["condition"]["q_budget"];conf=r["derived_evaluation"]["confidence_level"]
            base=wilson_interval(k,n,conf)
            label=classify_feasibility(base.lcb,base.ucb,budget)
            for sign in (-1,1):
                adjusted_rate=min(1.0,max(0.0,k/n+sign*delta))
                adjusted_k=max(0,min(n,int(round(adjusted_rate*n))))
                shifted=wilson_interval(adjusted_k,n,conf)
                changed[sign]+=classify_feasibility(shifted.lcb,shifted.ucb,budget)!=label
            n_checked+=1
        self.assertEqual(n_checked,len(d.records))
        self.assertGreater(changed[-1]+changed[1],0)
        self.__class__.sensitivity_counts=changed


if __name__=="__main__":unittest.main()
