"""Preserve condition-level train/validation/test partitions without resplitting."""
from collections import defaultdict


def partition_records(records):
    result={"train":[],"val":[],"test":[],"unassigned":[]}
    for r in records:result[r.get("condition",{}).get("partition") or "unassigned"].append(r)
    return result


def verify_partition_integrity(records):
    condition_parts=defaultdict(set); sample_ids={p:set() for p in ("train","val","test")}
    all_ids=set()
    for r in records:
        part=r.get("condition",{}).get("partition")
        cid=r.get("condition_id")
        if part in sample_ids:
            condition_parts[cid].add(part);sample_ids[part].add(r["sample_id"])
        if r["sample_id"] in all_ids:raise ValueError(f"duplicate sample id {r['sample_id']}")
        all_ids.add(r["sample_id"])
    inconsistent=[cid for cid,parts in condition_parts.items() if len(parts)>1]
    if inconsistent:raise ValueError(f"condition ids span partitions: {inconsistent}")
    overlaps={"train_val":sample_ids["train"]&sample_ids["val"],
      "train_test":sample_ids["train"]&sample_ids["test"],"val_test":sample_ids["val"]&sample_ids["test"]}
    if any(overlaps.values()):raise ValueError("sample identifiers overlap between partitions")
    return {"condition_partitions":{k:tuple(sorted(v)) for k,v in condition_parts.items()},
      "record_counts":{p:len(sample_ids[p]) for p in sample_ids},
      "condition_counts":{p:sum(1 for v in condition_parts.values() if p in v) for p in sample_ids},
      "overlap_counts":{k:len(v) for k,v in overlaps.items()}}
