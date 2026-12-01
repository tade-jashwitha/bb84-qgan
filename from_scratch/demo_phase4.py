"""Synthetic end-to-end statistical/data example: python -m from_scratch.demo_phase4."""
from __future__ import annotations
import numpy as np
from from_scratch.statistics import evaluate_binomial_qber
from from_scratch.dataset import (validate_record,record_to_arrays,ConditionNormalizer,
    PolicyDataset,BatchIterator)


def main():
    errors,sample_size,budget=6,50,.10
    analysis=evaluate_binomial_qber(errors,sample_size,budget,.95)
    ci=analysis["interval"];feasibility=analysis["feasibility"]
    record={"sample_id":"SYN-C01-ATT-08-S7","condition_id":"SYN-C01","attack_id":"ATT-08",
      "attack_family":"Probabilistic Intercept-Resend",
      "attack_parameters":{"alpha":.30,"beta":.50,"theta_E_rad":None,"theta_E_deg":None},
      "condition":{"condition_id":"SYN-C01","p_depol":.02,"q_env":.01,"q_budget":budget,
       "gamma_noise_hat":.012,"sigma_calib":.004,"n_calib":100,"k_calib":1,
       "seed_calib":7,"partition":"train"},
      "raw_observation":{"n_transmitted_pulses":200,"n_sifted":100,"sifting_efficiency":.5,
       "n_test":50,"n_key":50,"error_count_test":errors,"qber_test":errors/sample_size,
       "error_count_z_test":2,"sifted_count_z_test":25,"qber_z_test":2/25,
       "error_count_x_test":4,"sifted_count_x_test":25,"qber_x_test":4/25,
       "overall_sifted_qber":.12,"eve_info_gain":.35,"protocol_abort":analysis["protocol_abort"]},
      "derived_evaluation":{"wilson_q_center":ci.center,"wilson_q_lcb":ci.lcb,"wilson_q_ucb":ci.ucb,
       "wilson_margin":ci.margin,"confidence_level":.95,"feasibility_category":feasibility,
       "margin_to_budget":budget-ci.ucb,"is_strictly_stealthy":ci.ucb<=budget},
      "metadata":{"seed_simulator":7,"seed_alice":8,"seed_bob":9,"generator_version":"synthetic-demo",
       "timestamp_utc":"2026-01-01T00:00:00+00:00","execution_time_seconds":0.0}}
    validate_record(record)
    condition,policy,info,info_scalar=record_to_arrays(record)
    norm=ConditionNormalizer("zscore")
    transformed=norm.transform(condition)
    recovered=norm.inverse_transform(transformed)
    data=PolicyDataset.from_records([record],partition="train",filter_feasible=False,
        tau_I=.10,include_null=False,normalizer=norm)
    batches=list(BatchIterator(data,batch_size=4,shuffle=False))
    print("Synthetic observed QBER:",errors/sample_size)
    print("95% Wilson interval:",ci.lcb,ci.ucb)
    print("Feasibility:",feasibility,"protocol abort:",record["raw_observation"]["protocol_abort"])
    print("Observable condition [budget, gamma_hat]:",condition)
    print("Masked policy [PIR, probe, PIR*alpha, PIR*beta, probe*theta_norm]:",policy)
    print("Info gain / sample weight:",float(info[0]),float(np.exp(info_scalar/.10)))
    print("Normalized condition:",transformed,"inverse:",recovered)
    print("Batch count and array shapes:",len(batches),batches[0]["condition"].shape,batches[0]["policy"].shape)


if __name__=="__main__":main()
