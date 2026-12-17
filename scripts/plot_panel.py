# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8"]
# ///
"""Held-out generalization and conflict response figures from saved predictions."""

import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "results/milestone-4"
MODELS = [
    ("base", "Base", "#525a6b", "^"),
    ("sft", "SFT", "#006958", "s"),
    ("grpo", "GRPO", "#ac4a0f", "o"),
    ("matched_lr", "GRPO (10× LR)", "#454aa3", "D"),
]


def predictions(split, label, condition):
    suffixes = [""] if label == "base" else ["", "42", "43"]
    rows = []
    for suffix in suffixes:
        path = ROOT / split / f"{label}{suffix}.jsonl"
        subset = [
            r for r in map(json.loads, path.read_text().splitlines()) if r["condition"] == condition
        ]
        rows.append(subset)
    return rows


def accuracy(rows):
    return mean(r["correct"] for r in rows)


def plot():
    fig, (counts, shift, conflict) = plt.subplots(1, 3, figsize=(13.5, 4.1), layout="constrained")
    for i, (key, label, color, marker) in enumerate(MODELS):
        test = predictions("test", key, "normal")
        ood = predictions("ood_count", key, "normal")
        style = predictions("ood_style", key, "normal")
        # Plot the two count ranges separately to show the train support boundary.
        for xs, group in [(range(1, 11), test), (range(11, 16), ood)]:
            values = [accuracy([r for seed in group for r in seed if r["target"] == n]) for n in xs]
            counts.plot(
                xs,
                values,
                marker=marker,
                markersize=4,
                color=color,
                linewidth=1.4,
                label=label if xs.start == 1 else None,
            )
        for j, group in enumerate((test, style, ood)):
            x = j + 0.21 * (i - 1.5)
            acc = [accuracy(seed) for seed in group]
            shift.bar(x, mean(acc), width=0.195, color=color)
            if len(acc) > 1:
                shift.scatter(
                    [x - 0.05, x, x + 0.05],
                    acc,
                    s=13,
                    facecolor="white",
                    edgecolor="black",
                    lw=0.6,
                    zorder=5,
                )
        responses = [r for seed in predictions("test", key, "conflict") for r in seed]
        correct = accuracy(responses)
        follows = mean(r["prediction"] == r["claim"] for r in responses)
        left = 0
        for part, group, shade in zip(
            [correct, follows, 1 - correct - follows],
            ["Image", "Caption", "Neither"],
            ["#006958", "#ac4a0f", "#525a6b"],
            strict=True,
        ):
            conflict.barh(
                label, part, left=left, height=0.58, color=shade, label=group if i == 0 else None
            )
            if part > 0.11:
                conflict.text(
                    left + part / 2,
                    label,
                    f"{part:.0%}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white",
                )
            left += part
    counts.axvline(10.5, ls="--", color="#939ba2", lw=1)
    counts.set(
        title="Accuracy by true count",
        xticks=[1, 3, 5, 7, 9, 11, 13, 15],
        xlabel="Shapes · unseen counts after 10",
    )
    counts.legend(
        frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8
    )
    shift.set(
        title="Generalization",
        xticks=[0, 1, 2],
        xticklabels=["Test", "Style", "11–15"],
        xlabel="Dots show individual training seeds",
    )
    for ax in (counts, shift):
        ax.set_ylim(0, 1.04)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    conflict.set(title="Test: misleading caption", xlim=(0, 1), xlabel="Share of answers")
    conflict.invert_yaxis()
    conflict.xaxis.set_major_formatter(PercentFormatter(1))
    conflict.legend(
        ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=8
    )
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT / "generalization.png", dpi=180)


if __name__ == "__main__":
    plot()
