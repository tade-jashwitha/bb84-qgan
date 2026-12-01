"""Strict validation and canonical feature extraction for schema 1.0.0 records."""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any, Mapping
import numpy as np


class DatasetValidationError(ValueError): pass


@dataclass(frozen=True)
class DatasetContainer:
    schema_version:str
    dataset_type:str
    created_at_utc:str
    total_records:int
    total_conditions:int
    total_attacks:int
    total_seeds:int
    records:tuple[dict[str,Any],...]
    hardware_info:dict[str,Any]
    summary_statistics:dict[str,Any]
    source_path:str|None=None


RECORD_REQUIRED=("sample_id","condition_id","attack_id","attack_family","attack_parameters",
 "condition","raw_observation","derived_evaluation","metadata")
RAW_REQUIRED=("n_transmitted_pulses","n_sifted","sifting_efficiency","n_test","n_key",
 "error_count_test","qber_test","error_count_z_test","sifted_count_z_test","qber_z_test",
 "error_count_x_test","sifted_count_x_test","qber_x_test","overall_sifted_qber","eve_info_gain","protocol_abort")
DERIVED_REQUIRED=("wilson_q_center","wilson_q_lcb","wilson_q_ucb","wilson_margin",
 "confidence_level","feasibility_category","margin_to_budget","is_strictly_stealthy")
FAMILIES=("Null","Unitary Probe","Probabilistic Intercept-Resend")
FEASIBILITY=("Feasible","Infeasible","Indeterminate")
PARTITIONS=("train","val","test")


def _mapping(value,path):
    if not isinstance(value,Mapping):raise DatasetValidationError(f"{path} must be an object")
    return value

def _number(value,path):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(float(value)):
        raise DatasetValidationError(f"{path} must be a finite number")
    return float(value)

def _integer(value,path,minimum=0):
    if isinstance(value,bool) or not isinstance(value,int):raise DatasetValidationError(f"{path} must be an integer")
    if value<minimum:raise DatasetValidationError(f"{path} must be >= {minimum}")
    return value

def validate_record(record:Mapping[str,Any],index:int|str="?"):
    p=f"records[{index}]";r=_mapping(record,p)
    missing=[k for k in RECORD_REQUIRED if k not in r]
    if missing:raise DatasetValidationError(f"{p} missing fields: {missing}")
    for key in ("sample_id","condition_id","attack_id"):
        if not isinstance(r[key],str) or not r[key]:raise DatasetValidationError(f"{p}.{key} must be a nonempty string")
    if r["attack_family"] not in FAMILIES:raise DatasetValidationError(f"{p}.attack_family is invalid")
    pars=_mapping(r["attack_parameters"],p+".attack_parameters")
    for key in ("alpha","beta","theta_E_rad","theta_E_deg"):
        v=pars.get(key)
        if v is not None:
            v=_number(v,p+f".attack_parameters.{key}")
            if key in ("alpha","beta") and not 0<=v<=1:raise DatasetValidationError(f"{p}.attack_parameters.{key} must be in [0,1]")
            if key=="theta_E_rad" and not 0<=v<=math.pi/4+1e-9:raise DatasetValidationError(f"{p}.attack_parameters.theta_E_rad is outside [0,pi/4]")
    c=_mapping(r["condition"],p+".condition")
    for key in ("condition_id","p_depol","q_env","q_budget","gamma_noise_hat","sigma_calib"):
        if key not in c:raise DatasetValidationError(f"{p}.condition missing {key}")
    for key in ("condition_id",):
        if not isinstance(c[key],str) or not c[key]:raise DatasetValidationError(f"{p}.condition.{key} must be a nonempty string")
    for key in ("p_depol","q_env","q_budget","gamma_noise_hat","sigma_calib"):
        value=_number(c[key],p+f".condition.{key}")
        if key=="sigma_calib":
            if value<0:raise DatasetValidationError(f"{p}.condition.sigma_calib must be nonnegative")
        elif not 0<=value<=1:raise DatasetValidationError(f"{p}.condition.{key} must be in [0,1]")
    for key in ("n_calib","k_calib"):
        if key in c:_integer(c[key],p+f".condition.{key}")
    if c.get("partition") is not None and c["partition"] not in PARTITIONS:
        raise DatasetValidationError(f"{p}.condition.partition must be train/val/test or null")
    raw=_mapping(r["raw_observation"],p+".raw_observation")
    for key in RAW_REQUIRED:
        if key not in raw:raise DatasetValidationError(f"{p}.raw_observation missing {key}")
    if not isinstance(raw["protocol_abort"],bool):raise DatasetValidationError(f"{p}.raw_observation.protocol_abort must be boolean")
    for key in RAW_REQUIRED:
        if key=="protocol_abort":continue
        if key.startswith("n_") or key.startswith("error_count") or key.startswith("sifted_count"):
            _integer(raw[key],p+f".raw_observation.{key}")
        else:_number(raw[key],p+f".raw_observation.{key}")
    if raw["n_sifted"]>raw["n_transmitted_pulses"] or raw["n_test"]+raw["n_key"]!=raw["n_sifted"]:
        raise DatasetValidationError(f"{p}.raw_observation count totals are inconsistent")
    if raw["error_count_test"]>raw["n_test"] or raw["error_count_z_test"]>raw["sifted_count_z_test"] or raw["error_count_x_test"]>raw["sifted_count_x_test"]:
        raise DatasetValidationError(f"{p}.raw_observation errors exceed evaluated sample counts")
    for key in ("sifting_efficiency","qber_test","qber_z_test","qber_x_test","overall_sifted_qber","eve_info_gain"):
        value=float(raw[key])
        if not 0<=value<=1:raise DatasetValidationError(f"{p}.raw_observation.{key} must be in [0,1]")
    d=_mapping(r["derived_evaluation"],p+".derived_evaluation")
    for key in DERIVED_REQUIRED:
        if key not in d:raise DatasetValidationError(f"{p}.derived_evaluation missing {key}")
    if d["feasibility_category"] not in FEASIBILITY:raise DatasetValidationError(f"{p}.derived_evaluation.feasibility_category invalid")
    if not isinstance(d["is_strictly_stealthy"],bool):raise DatasetValidationError(f"{p}.derived_evaluation.is_strictly_stealthy must be boolean")
    for key in DERIVED_REQUIRED:
        if key not in ("feasibility_category","is_strictly_stealthy"):_number(d[key],p+f".derived_evaluation.{key}")
    for key in ("wilson_q_center","wilson_q_lcb","wilson_q_ucb","confidence_level"):
        if not 0<=float(d[key])<=1:raise DatasetValidationError(f"{p}.derived_evaluation.{key} must be in [0,1]")
    meta=_mapping(r["metadata"],p+".metadata")
    for key in ("seed_simulator","seed_alice","seed_bob"):
        if key not in meta:raise DatasetValidationError(f"{p}.metadata missing {key}")
        _integer(meta[key],p+f".metadata.{key}")
    for key in ("generator_version","timestamp_utc"):
        if not isinstance(meta.get(key),str):raise DatasetValidationError(f"{p}.metadata.{key} must be a string")
    if "execution_time_seconds" not in meta:raise DatasetValidationError(f"{p}.metadata missing execution_time_seconds")
    _number(meta["execution_time_seconds"],p+".metadata.execution_time_seconds")
    return r

def validate_dataset(data:Mapping[str,Any],source_path=None)->DatasetContainer:
    d=_mapping(data,"dataset")
    for k in ("schema_version","dataset_type","created_at_utc","total_records","total_conditions","total_attacks","total_seeds"):
        if k not in d:raise DatasetValidationError(f"dataset missing {k}")
    if d["schema_version"]!="1.0.0":raise DatasetValidationError("only dataset schema 1.0.0 is supported")
    rows=d.get("records",[])
    if not isinstance(rows,list):raise DatasetValidationError("dataset.records must be a list")
    records=tuple(validate_record(r,i) for i,r in enumerate(rows))
    count=_integer(d["total_records"],"total_records")
    if count!=len(records):raise DatasetValidationError(f"declared total_records={count} but found {len(records)}")
    ids=[r["sample_id"] for r in records]
    if len(set(ids))!=len(ids):raise DatasetValidationError("sample_id values must be unique")
    for k in ("total_conditions","total_attacks","total_seeds"):_integer(d[k],k)
    return DatasetContainer(d["schema_version"],str(d["dataset_type"]),str(d["created_at_utc"]),count,
      int(d["total_conditions"]),int(d["total_attacks"]),int(d["total_seeds"]),records,
      dict(d.get("hardware_info",{})),dict(d.get("summary_statistics",{})),str(source_path) if source_path else None)

def record_to_arrays(record:Mapping[str,Any])->tuple[np.ndarray,np.ndarray,np.ndarray,float]:
    """Return observable c(2), policy a(5), info gain(1), and scalar info gain."""
    r=validate_record(record)
    c=r["condition"];a=r["attack_parameters"];family=r["attack_family"]
    cond=np.asarray([c["q_budget"],c["gamma_noise_hat"]],dtype=np.float32)
    wp=wx=alpha=beta=theta=0.0
    if family=="Probabilistic Intercept-Resend":
        wp=1.0;alpha=float(a["alpha"] if a.get("alpha") is not None else 0.0)
        beta=float(a["beta"] if a.get("beta") is not None else 0.5)
    elif family=="Unitary Probe":
        wx=1.0;rad=float(a["theta_E_rad"] if a.get("theta_E_rad") is not None else 0.0)
        theta=float(np.clip((4.0/np.pi)*rad,0.0,1.0))
    elif family!="Null":raise DatasetValidationError(f"unknown family {family}")
    policy=np.asarray([wp,wx,wp*alpha,wp*beta,wx*theta],dtype=np.float32)
    info=np.asarray([r["raw_observation"]["eve_info_gain"]],dtype=np.float32)
    if not 0<=float(info[0])<=1:raise DatasetValidationError("eve_info_gain must be in [0,1]")
    return cond,policy,info,float(info[0])
