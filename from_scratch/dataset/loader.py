"""Read-only JSON loading and metadata inspection for frozen dataset files."""
from __future__ import annotations
import json
from pathlib import Path
from from_scratch.dataset.schema import DatasetContainer, validate_dataset


def load_dataset(path)->DatasetContainer:
    p=Path(path)
    with p.open("r",encoding="utf-8") as stream:data=json.load(stream)
    return validate_dataset(data,source_path=str(p))


def inspect_dataset(path)->dict:
    data=load_dataset(path)
    partition_counts={name:0 for name in ("train","val","test","unassigned")}
    for record in data.records:
        key=record["condition"].get("partition") or "unassigned"
        partition_counts[key]+=1
    return {"source_path":data.source_path,"schema_version":data.schema_version,
        "dataset_type":data.dataset_type,"created_at_utc":data.created_at_utc,
        "declared_records":data.total_records,"loaded_records":len(data.records),
        "conditions":data.total_conditions,"attacks":data.total_attacks,"seeds":data.total_seeds,
        "partition_counts":partition_counts,"hardware_info":data.hardware_info,
        "summary_statistics":data.summary_statistics}
