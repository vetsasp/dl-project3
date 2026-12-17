# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8"]
# ///
"""Make the development comparison and GRPO reward diagnostics from local logs."""

import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parents[1] / "results/milestone-3"
scores = json.loads((root / "dev/summary.json").read_text())["scores"]
logs = [json.loads(line) for line in (root / "grpo/steps.jsonl").read_text().splitlines()]
fig, (model, signal) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
methods = ["base", "base_tile", "sft", "grpo", "grpo_tile"]
for i, (condition, label, shade) in enumerate(
    [
        ("normal", "Image", "#006958"),
        ("conflict", "Conflict", "#ac4a0f"),
        ("shuffled", "Shuffled", "#65758a"),
    ]
):
    values = [scores[key]["lmms_accuracy"][condition] for key in methods]
    model.bar([j + (i - 1) * 0.25 for j in range(5)], values, width=0.235, label=label, color=shade)
model.set(
    xticks=range(5),
    xticklabels=["Base", "Base\n+ tiles", "SFT", "GRPO", "GRPO\n+ tiles"],
    title="Development accuracy",
    ylim=(0, 1.03),
)
model.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
for key, scale, label, shade in [
    ("reward", 1, "Correct answers", "#006958"),
    ("mixed_groups", 16, "Mixed groups", "#254e80"),
]:
    steps = range(10, len(logs) + 1)
    signal.plot(
        steps,
        [mean(r[key] / scale for r in logs[i - 10 : i]) for i in steps],
        color=shade,
        label=label,
    )
signal.set(ylim=(0, 1), title="GRPO training · trailing 10 batches", xlabel="Update")
signal.legend(loc="lower center", frameon=False, ncol=2)
for ax in fig.axes:
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig(root / "comparison.png", dpi=180)
