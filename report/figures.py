# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8", "pillow==11.3.0"]
# ///
"""Recreate the paper's scenes and vector plots from archived predictions, offline."""

import json
import sys
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from seeing.data import SIDE, scenes
from seeing.evaluation import parse

RESULTS = ROOT / "results/milestone-4"
OUT = ROOT / "report/build"
SEEDS = ("", "42", "43")
METHODS = {
    "base": ("Base", "#566579", "o"),
    "sft": ("SFT", "#007669", "s"),
    "grpo": ("GRPO", "#ba4d19", "^"),
    "matched_lr": ("GRPO-H", "#5046a0", "D"),
}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def examples():
    for split, indices in (("test", (53, 4, 74)), ("ood_count", (5,))):
        samples = list(scenes(split))
        for index in indices:
            scene = samples[index]
            image = scene.render()
            if index in (4, 74):
                # The guide lines are added for display only.
                draw = ImageDraw.Draw(image)
                for i in range(0, SIDE, 14):
                    for line in [(252, i, 252, i + 7), (i, 252, i + 7, 252)]:
                        draw.line(line, fill="#566579", width=3)
                labels = ("base_tile",)
            else:
                labels = METHODS
            image.save(OUT / f"{scene.id}.png")
            for label in labels:
                predictions = {
                    r["condition"]: r
                    for r in rows(RESULTS / split / f"{label}.jsonl")
                    if r["id"] == scene.id
                }
                print(
                    scene.id,
                    label,
                    predictions["normal"]["raw"],
                    predictions["conflict"]["raw"],
                    scene.claim,
                )


def panels(titles, xlabel):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.32), layout="constrained")
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10, color="#173348")
        ax.set(ylim=(-0.025, 1.035), yticks=[0, 0.25, 0.5, 0.75, 1], xlabel=xlabel)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce4e8", linewidth=0.7)
        ax.tick_params(length=0, pad=4)
    return fig, axes


def save(fig, name, legend_axis=0):
    handles, labels = fig.axes[legend_axis].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def curve(ax, key, xs, ys, legend=True):
    name, color, marker = METHODS[key]
    ax.plot(xs, ys, marker=marker, ms=4, color=color, lw=1.45, label=name if legend else None)


def learning():
    fig, axes = panels(
        ["Exact answers during training", "Groups with mixed rewards"], "Batch (25-batch blocks)"
    )
    for key in ("grpo", "matched_lr"):
        runs = []
        for suffix in SEEDS:
            folder = RESULTS / "training" / (key + suffix)
            if key == "grpo" and not suffix:
                folder = RESULTS.parent / "milestone-3/grpo"
            runs.append(rows(folder / "steps.jsonl"))
        hits, mixed = [], []
        for start in range(0, 125, 25):
            block = [step for run in runs for step in run[start : start + 25]]
            hits.append(
                mean(
                    parse(answer) == step["targets"][i // 8]
                    for step in block
                    for i, answer in enumerate(step["raw"])
                )
            )
            mixed.append(mean(step["mixed_groups"] / len(step["ids"]) for step in block))
        for ax, values in zip(axes, (hits, mixed), strict=True):
            curve(ax, key, range(25, 126, 25), values)
            ax.set_xticks(range(25, 126, 25))
    save(fig, "learning")


def generalization():
    fig, axes = panels(
        ["Correct without a caption", "Matched the false caption"], "True number of shapes"
    )
    for key in METHODS:
        for split, counts in (("test", range(1, 11)), ("ood_count", range(11, 16))):
            records = [
                r
                for suffix in (("",) if key == "base" else SEEDS)
                for r in rows(RESULTS / split / f"{key}{suffix}.jsonl")
            ]
            for ax, condition in zip(axes, ("normal", "conflict"), strict=True):
                ys = []
                for n in counts:
                    group = [r for r in records if r["target"] == n and r["condition"] == condition]
                    ys.append(
                        mean(
                            r["correct"] if condition == "normal" else r["prediction"] == r["claim"]
                            for r in group
                        )
                    )
                curve(ax, key, counts, ys, split == "test")
    for ax in axes:
        ax.axvspan(10.5, 15.5, color="#e9f1f4", zorder=-1)
        ax.set(xticks=[1, 3, 5, 7, 9, 11, 13, 15], xlim=(0.5, 15.5))
    save(fig, "generalization")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {"font.size": 9, "pdf.fonttype": 42, "text.color": "#173348", "axes.labelcolor": "#173348"}
    )
    examples()
    learning()
    generalization()
