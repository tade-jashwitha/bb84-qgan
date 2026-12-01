"""Generate and evaluate the independent Phase 11 synthetic defensive benchmark."""
from __future__ import annotations
import argparse, json, platform, time, sys, hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/"results"/"defensive_v1"
from from_scratch.defensive.dataset import generate_dataset, save_dataset, validate_dataset, BASE_SEEDS, sha256_file
from from_scratch.defensive.baselines import fit_baselines, predict_model, parameter_count, evaluate_regression

def run(pilot=False,verify_reproducibility=False,regenerate=False):
    config={"n_signals":(128,) if pilot else (512,2048,4096),"seeds":(42,) if pilot else BASE_SEEDS}
    if verify_reproducibility:
        records=generate_dataset(**config)
        digest=hashlib.sha256("".join(json.dumps(r,sort_keys=True,separators=(",",":"))+"\n" for r in records).encode()).hexdigest()
        expected=json.loads((OUT/"manifest.json").read_text(encoding="utf-8"))["records_sha256"]
        result={"reproduced_sha256":digest,"manifest_sha256":expected,"matches":digest==expected,"records":len(records)}
        if digest!=expected: raise RuntimeError(json.dumps(result))
        return result
    data_path=OUT/"defensive_dataset_v1.jsonl"; manifest_path=OUT/"manifest.json"
    if not regenerate and not pilot and data_path.exists() and manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
        if sha256_file(data_path)!=manifest.get("records_sha256"):
            raise RuntimeError("existing Phase 11 data hash does not match its manifest")
        records=[json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        gen_seconds=0.0
    else:
        started=time.perf_counter(); records=generate_dataset(**config); gen_seconds=time.perf_counter()-started
    quality=validate_dataset(records)
    if pilot: return {"pilot_config":config,"quality":quality,"generation_seconds":gen_seconds}
    manifest=save_dataset(records,OUT)
    split={p:[r for r in records if r["partition"]==p] for p in ("train","validation","test","heldout_distribution")}
    fit_started=time.perf_counter(); models=fit_baselines(split["train"],split["validation"]); fit_seconds=time.perf_counter()-fit_started
    results={}
    for name,model in models.items():
        if name=="mlp":
            reps=[]
            for replicate in model["replicates"]:
                single={"replicates":[replicate],"feature_mean":model["feature_mean"],"feature_scale":model["feature_scale"]}
                for partition in ("train","validation","test","heldout_distribution"):
                    t0=time.perf_counter(); pred,target=predict_model(name,single,split[partition]); inference=time.perf_counter()-t0
                    metrics=evaluate_regression(pred[0],target,split[partition])
                    reps.append({"seed":replicate["seed"],"partition":partition,"metrics":metrics,"inference_seconds":inference})
            results[name]={"parameter_count":parameter_count(name,model),"train_seconds_total":model["train_seconds"],
                "replicate_results":reps,
                "generalization_mae_gap_test_minus_train_mean":float(np.mean([r["metrics"]["mae"] for r in reps if r["partition"]=="test"])-np.mean([r["metrics"]["mae"] for r in reps if r["partition"]=="train"])),
                "validation_selection":[{"seed":r["seed"],"selected_epochs":r["selected_epochs"],"mae":r["validation_mae"]} for r in model["replicates"]]}
        else:
            item={"parameter_count":parameter_count(name,model),"train_seconds":model.get("train_seconds",0.0) if model else 0.0,"partitions":{}}
            for partition in ("train","validation","test","heldout_distribution"):
                t0=time.perf_counter(); pred,target=predict_model(name,model,split[partition]); infer=time.perf_counter()-t0
                item["partitions"][partition]={"metrics":evaluate_regression(pred,target,split[partition]),"inference_seconds":infer}
            item["generalization_mae_gap_test_minus_train"]=item["partitions"]["test"]["metrics"]["mae"]-item["partitions"]["train"]["metrics"]["mae"]
            results[name]=item
    outputs={"dataset_version":"1.0.0","task":"estimate expected mean BB84 QBER of benign channel",
        "evaluation_protocol":"predeclared group split; train-only scaling; MLP width=8, Adam lr=.006, validation-selected epochs in {150,400,900}; three fixed optimizer seeds; test opened after model selection; held-out channel-condition groups are disjoint configurations within the designed parameter support",
        "generation_seconds":gen_seconds,"fit_seconds_total":fit_seconds,"dataset_quality":quality,
        "partition_records":{p:len(v) for p,v in split.items()},"dataset_manifest":manifest,
        "results":results,"python_version":platform.python_version(),"numpy_version":np.__version__}
    (OUT/"baseline_results.json").write_text(json.dumps(outputs,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    try:
        import matplotlib.pyplot as plt
        names=["constant_prior","empirical_observed_qber","linear_ridge"]
        vals=[results[n]["partitions"]["test"]["metrics"]["mae"] for n in names]
        mlpvals=[x["metrics"]["mae"] for x in results["mlp"]["replicate_results"] if x["partition"]=="test"]
        names.append("mlp (mean of 3)"); vals.append(float(np.mean(mlpvals)))
        fig,ax=plt.subplots(figsize=(8,4.5)); ax.bar(names,vals,color=["#8096b2","#418a73","#d29b48","#8a6eb0"])
        ax.set_ylabel("Test MAE (QBER)"); ax.set_title("Benign-channel expected QBER estimation")
        ax.tick_params(axis="x",rotation=18); fig.tight_layout(); fig.savefig(OUT/"test_mae.png",dpi=180); plt.close(fig)
        fig,ax=plt.subplots(figsize=(6.5,4.2)); sizes=sorted(results["empirical_observed_qber"]["partitions"]["test"]["metrics"]["by_transmitted_count"],key=int)
        cov=[results["empirical_observed_qber"]["partitions"]["test"]["metrics"]["by_transmitted_count"][s]["empirical_interval_coverage"] for s in sizes]
        ax.plot([int(s) for s in sizes],cov,marker="o"); ax.axhline(.95,linestyle="--",color="gray",label="nominal 95%")
        ax.set_xscale("log"); ax.set_ylim(0,1.05); ax.set_xlabel("Transmitted signals"); ax.set_ylabel("Wilson interval coverage")
        ax.set_title("Empirical interval coverage on test groups"); ax.legend(); fig.tight_layout(); fig.savefig(OUT/"interval_coverage.png",dpi=180); plt.close(fig)
    except ImportError:
        outputs["plots"]="matplotlib unavailable; numerical results retained"
        (OUT/"baseline_results.json").write_text(json.dumps(outputs,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return outputs

if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--pilot",action="store_true"); parser.add_argument("--verify-reproducibility",action="store_true"); parser.add_argument("--regenerate",action="store_true"); args=parser.parse_args()
    print(json.dumps(run(args.pilot,args.verify_reproducibility,args.regenerate),indent=2,sort_keys=True))
