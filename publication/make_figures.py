"""Create vector plots from the frozen Phase 11 dataset and saved baseline JSON."""
from __future__ import annotations
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
data_path = ROOT / "results/defensive_v1/defensive_dataset_v1.jsonl"
results_path = ROOT / "results/defensive_v1/baseline_results.json"
records = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line]
results = json.loads(results_path.read_text(encoding="utf-8"))
assert len(records) == results["dataset_quality"]["records"] == 360

labels = {"constant_prior": "Training mean", "empirical_observed_qber": "Observed QBER", "linear_ridge": "Ridge", "mlp": "NumPy MLP"}
order = list(labels)
colors = ["#8492a6", "#117c78", "#4472c4", "#dd8452"]

def metric(key: str, partition: str) -> float:
    item = results["results"][key]
    if key != "mlp":
        return item["partitions"][partition]["metrics"]["mae"]
    values = [row["metrics"]["mae"] for row in item["replicate_results"] if row["partition"] == partition]
    assert len(values) == 3
    return sum(values) / len(values)

fig, ax = plt.subplots(figsize=(7.1, 3.7), constrained_layout=True)
for i, (part, label, offset) in enumerate([("test", "Test (54 records)", -0.18), ("heldout_distribution", "Held-out conditions (36 records)", 0.18)]):
    values = [metric(key, part) for key in order]
    bars = ax.bar([j + offset for j in range(len(order))], values, width=0.34,
                  color=colors, edgecolor="white", label=label if i == 0 else label)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, value + 0.0015, f"{value:.4f}", ha="center", va="bottom", fontsize=8, rotation=0)
ax.set_xticks(range(len(order)), [labels[k] for k in order])
ax.set_ylabel("Mean absolute error (QBER fraction)")
ax.set_title("Expected benign-channel QBER estimation")
ax.legend(frameon=False, fontsize=8)
ax.grid(axis="y", color="#d9e0e7", linewidth=0.6)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT / "phase11_baseline_mae.svg")
fig.savefig(OUT / "phase11_baseline_mae.pdf")
plt.close(fig)

partition_order = ["train", "validation", "test", "heldout_distribution"]
partition_labels = ["Train", "Validation", "Test", "Held-out conditions"]
counts = [sum(rec["partition"] == p for rec in records) for p in partition_order]
group_counts = [len({rec["scenario_group_id"] for rec in records if rec["partition"] == p}) for p in partition_order]
assert counts == [216, 54, 54, 36] and group_counts == [72, 18, 18, 12]
fig, ax = plt.subplots(figsize=(6.8, 3.4), constrained_layout=True)
bars = ax.bar(partition_labels, counts, color=["#117c78", "#75aaa6", "#4472c4", "#dd8452"], width=0.62)
for bar, count, groups in zip(bars, counts, group_counts):
    ax.text(bar.get_x() + bar.get_width()/2, count + 4, f"{count} records\n{groups} groups", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Record count")
ax.set_ylim(0, 260)
ax.set_title("Frozen Phase 11 whole-group partitions")
ax.grid(axis="y", color="#d9e0e7", linewidth=0.6)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT / "phase11_partition_counts.svg")
fig.savefig(OUT / "phase11_partition_counts.pdf")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.6, 3.7), constrained_layout=True)
points = [("test", "Test"), ("heldout_distribution", "Held-out conditions")]
estimators = [("empirical_observed_qber", "Observed QBER", "#117c78"), ("linear_ridge", "Ridge", "#4472c4")]
for j, (key, label, color) in enumerate(estimators):
    xs, ys, lows, highs = [], [], [], []
    for i, (part, _) in enumerate(points):
        m = results["results"][key]["partitions"][part]["metrics"]
        lo, hi = m["group_bootstrap_mae_95_percentile_interval"]
        xs.append(i + (j - 0.5) * 0.12)
        ys.append(m["mae"])
        lows.append(m["mae"] - lo)
        highs.append(hi - m["mae"])
    ax.errorbar(xs, ys, yerr=[lows, highs], fmt="o", color=color, capsize=4, linewidth=1.5, label=label)
ax.set_xticks([0, 1], [f"{name}\n(n={count})" for name, count in [("Test", 54), ("Held-out conditions", 36)]])
ax.set_ylabel("MAE (QBER fraction)")
ax.set_title("Group-bootstrap 95% intervals for leading estimators")
ax.legend(frameon=False)
ax.grid(axis="y", color="#d9e0e7", linewidth=0.6)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(OUT / "phase11_leading_estimator_intervals.svg")
fig.savefig(OUT / "phase11_leading_estimator_intervals.pdf")
plt.close(fig)
for svg in OUT.glob("*.svg"):
    text = svg.read_text(encoding="utf-8")
    svg.write_text("\n".join(line.rstrip() for line in text.splitlines()) + "\n", encoding="utf-8", newline="")
    ET.parse(svg)
print(f"Wrote three SVG/PDF figure pairs from {len(records)} Phase 11 records and {results_path.name}")
