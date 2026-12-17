# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8"]
# ///
"""Plot Milestone 2 diagnostics from saved training logs and per-scene predictions."""

import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1] / "results" / "milestone-2"


def read(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]


def plot():
    fig, (loss, counts, conflict) = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    steps = read("sft/steps.jsonl")
    losses = [row["loss"] for row in steps]
    loss.plot(range(1, len(steps) + 1), losses, color="#b1c6da", lw=1, label="Batch loss")
    loss.plot(
        range(10, len(steps) + 1),
        [mean(losses[i - 10 : i]) for i in range(10, len(steps) + 1)],
        color="#006958",
        lw=2,
        label="Trailing 10 steps",
    )
    loss.set(title="SFT training", xlabel="Update", ylabel="Answer-token cross-entropy")
    loss.legend(frameon=False)
    for model, label, color, marker in [
        ("base", "Base", "#254e80", "o"),
        ("sft", "SFT", "#00856c", "s"),
    ]:
        rows = read(f"dev/{model}.jsonl")
        xs = range(1, 11)
        acc = [
            mean(r["correct"] for r in rows if r["condition"] == "normal" and r["target"] == n)
            for n in xs
        ]
        counts.plot(xs, acc, color=color, marker=marker, label=label)
        subset = [r for r in rows if r["condition"] == "conflict"]
        matches = mean(r["correct"] for r in subset)
        follows = mean(r["prediction"] == r["claim"] for r in subset)
        left = 0
        for fraction, category, shade in zip(
            [matches, follows, 1 - matches - follows],
            ["Image", "Caption", "Neither"],
            ["#006958", "#ac4a0f", "#525a6b"],
            strict=True,
        ):
            conflict.barh(
                label,
                fraction,
                left=left,
                height=0.6,
                color=shade,
                label=category if model == "base" else None,
            )
            if fraction > 0.10:
                conflict.text(
                    left + fraction / 2,
                    label,
                    f"{fraction:.1%}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7.5,
                )
            left += fraction
    counts.set(title="Dev accuracy by count", xlabel="Number of shapes", xticks=xs, ylim=(0, 1.04))
    counts.yaxis.set_major_formatter(PercentFormatter(1))
    counts.legend(frameon=False)
    conflict.set(title="Dev: misleading caption", xlim=(0, 1), xlabel="Share of answers")
    conflict.xaxis.set_major_formatter(PercentFormatter(1))
    conflict.invert_yaxis()
    conflict.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.36),
        ncol=3,
        frameon=False,
        fontsize=8,
        columnspacing=1,
    )
    for ax in fig.axes:
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(ROOT / "diagnostics.png", dpi=180)


if __name__ == "__main__":
    plot()
