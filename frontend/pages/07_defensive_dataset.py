import collections, numpy as np
import streamlit as st
from frontend.adapters import core
from frontend.components.common import header,artifact_badge,disclaimer

header("PRESERVED RESEARCH EVIDENCE", "Independent defensive dataset & classical baselines", "Read-only inspection of Phase 11’s 360-record benign-channel dataset and its frozen baseline results. The task is expected-QBER estimation, not the original generative task.")
try:
    records=core.defensive_records();manifest=core.read_json(core.MANIFEST);results=core.read_json(core.BASELINES)
except (OSError,ValueError) as exc:
    st.error(f"Preserved research artifacts are unavailable or malformed: {exc}");st.stop()
artifact_badge(core.DATASET);artifact_badge(core.BASELINES)
part=collections.Counter(r["partition"] for r in records);groups={p:len({r["scenario_group_id"] for r in records if r["partition"]==p}) for p in part}
categories=collections.Counter(r["ground_truth"]["channel_category"] for r in records)
quality=manifest["quality"]
a,b,c,d=st.columns(4);a.metric("Records",len(records));b.metric("Scenario groups",len({r['scenario_group_id'] for r in records}));c.metric("Benign channel categories",len(categories));d.metric("Input features",len(manifest["feature_names"]))
tabs=st.tabs(["Dataset","Recorded baselines","Data quality & provenance"])
with tabs[0]:
    st.subheader("Frozen partition counts")
    st.bar_chart(dict(part));st.write("Scenario groups by partition",groups)
    st.write("Records by benign channel category",dict(categories))
    signals=collections.Counter(str(r["observed"]["transmitted_count"]) for r in records);st.write("Transmitted-signal sample sizes",dict(signals))
    qber=np.array([r["observed"]["observed_qber"] for r in records]); widths=np.array([r["observed"]["wilson_ucb"]-r["observed"]["wilson_lcb"] for r in records])
    hist,edges=np.histogram(qber,bins=20,range=(0,max(.001,float(qber.max()))));st.write("Observed QBER distribution (20 bins)");st.bar_chart({f"{edges[i]:.3f}–{edges[i+1]:.3f}":int(v) for i,v in enumerate(hist)})
    st.write("Wilson interval widths by transmitted count")
    width_rows={str(n):float(np.mean([r["observed"]["wilson_ucb"]-r["observed"]["wilson_lcb"] for r in records if r["observed"]["transmitted_count"]==n])) for n in sorted({r["observed"]["transmitted_count"] for r in records})}
    st.bar_chart(width_rows)
    st.dataframe(records[:12],hide_index=True,width="stretch")
with tabs[1]:
    names={"constant_prior":"Constant prior","empirical_observed_qber":"Direct observed QBER","linear_ridge":"Ridge regression","mlp":"NumPy MLP"}
    partitions=["test","heldout_distribution"]
    comparison=[]
    for key,label in names.items():
        item=results["results"][key]
        for split in partitions:
            if key=="mlp":
                reps=[r for r in item["replicate_results"] if r["partition"]==split]
                metric=lambda r:r["metrics"]
                mae=float(np.mean([metric(r)["mae"] for r in reps])); lo=hi=None; runtime=float(np.mean([r["inference_seconds"] for r in reps])); param=item["parameter_count"]
                seed_values=", ".join(f"{r['seed']}: {r['metrics']['mae']:.5f}" for r in reps)
                intervals="; ".join(f"{r['seed']}: [{r['metrics']['group_bootstrap_mae_95_percentile_interval'][0]:.5f}, {r['metrics']['group_bootstrap_mae_95_percentile_interval'][1]:.5f}]" for r in reps)
                seed_runtime="; ".join(f"{r['seed']}: {r['inference_seconds']:.6g}s" for r in reps)
                training_seconds=item["train_seconds_total"]
                selected_epochs="; ".join(f"{r['seed']}: {r['selected_epochs']}" for r in item["validation_selection"])
            else:
                m=item["partitions"][split]["metrics"];mae=m["mae"];lo,hi=m["group_bootstrap_mae_95_percentile_interval"];runtime=item["partitions"][split]["inference_seconds"];param=item["parameter_count"];seed_values="—";intervals=f"[{lo:.5f}, {hi:.5f}]";seed_runtime="—";training_seconds=item["train_seconds"];selected_epochs="—"
            comparison.append({"Model":label,"Partition":split,"MAE":mae,"Group-bootstrap MAE 95% interval(s)":intervals,"Parameters":param,"Training seconds (recorded)":training_seconds,"Inference seconds (recorded)":runtime,"MLP per-seed MAE":seed_values,"MLP per-seed inference seconds":seed_runtime,"MLP selected epochs by seed":selected_epochs})
    st.dataframe(comparison,hide_index=True,width="stretch")
    test_mae={row["Model"]:row["MAE"] for row in comparison if row["Partition"]=="test"}
    st.markdown(f"**Preserved test finding, read from the result file:** direct observed QBER MAE {test_mae['Direct observed QBER']:.5f}; ridge {test_mae['Ridge regression']:.5f}; NumPy MLP three-seed mean {test_mae['NumPy MLP']:.5f}; constant prior {test_mae['Constant prior']:.5f}. The direct estimator is strongest for this task. No dataset or evaluation protocol was retuned to favor a learned model.")
    st.caption(f"Protocol: {results['evaluation_protocol']} · MLP fit seconds total {results['fit_seconds_total']:.3f} · MLP training seconds {results['results']['mlp']['train_seconds_total']:.3f}")
with tabs[2]:
    st.json({"quality":quality,"manifest":{k:manifest[k] for k in ("dataset_version","generator_version","source_git_commit","records_sha256","config_sha256","generator_sha256","noise_models_sha256","quantum_engine_sha256","python_version","numpy_version","partition_rule")}})
    st.write("Quality findings: one duplicate feature vector among 359 unique vectors; 0 cross-partition duplicate feature vectors; 360 unique record IDs and simulation seeds. The duplicate is preserved and documented.")
disclaimer("All 360 rows are synthetic from one project simulator under six benign channel categories. Held-out groups are disjoint configurations within the designed parameter support, not external device/site validation. The records and stored results are opened read-only.")
