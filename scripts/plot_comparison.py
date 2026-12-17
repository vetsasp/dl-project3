# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8", "pillow==11.3.0"]
# ///
"""Make the development comparison and GRPO reward diagnostics from local logs."""

import json
import sys
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from seeing.data import SIDE, scenes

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


def tile_examples():
    """First success and first overcount at the same true count, in manifest order."""
    rows = [json.loads(s) for s in (root / "dev/base_tile.jsonl").read_text().splitlines()]
    rows = {r["id"]: r for r in rows if r["condition"] == "normal"}
    selected = {}
    for scene in scenes("dev"):
        row = rows[scene.id]
        crosses = any(
            x < SIDE // 2 <= u or y < SIDE // 2 <= v for x, y, u, v in (s.box for s in scene.shapes)
        )
        if not crosses and row["correct"]:
            selected.setdefault((scene.answer, False), scene)
        if crosses and row["prediction"] is not None and row["prediction"] > scene.answer:
            selected.setdefault((scene.answer, True), scene)
    counts = [n for n in range(1, 11) if (n, False) in selected and (n, True) in selected]
    count = min(counts, key=lambda n: abs(n - 5))
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.8), layout="constrained")
    for ax, cross in zip(axes, (False, True), strict=True):
        scene = selected[count, cross]
        row = rows[scene.id]
        ax.imshow(scene.render())
        ax.axhline(SIDE / 2 - 0.5, color="#525a6b", linestyle="--")
        ax.axvline(SIDE / 2 - 0.5, color="#525a6b", linestyle="--")
        ax.axis("off")
        ax.set_title(f"{scene.id} · target {count}\n{' + '.join(row['raw'])} = {row['prediction']}")
    fig.savefig(root / "boundaries.png", dpi=180)


tile_examples()
