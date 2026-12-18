# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.8", "pillow==11.3.0"]
# ///
"""Visualize the complete claim matrix and within-image discrepancy curves."""

import sys
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_conflict import load
from plot_panel import MODELS

from seeing.conflict.metrics import agreement, correct, outcomes, undercounts

ROOT = Path("results/milestone-8")


def matrix(rows):
    cells = {(n, c): [] for n in range(1, 11) for c in range(1, 11)}
    for row in rows.values():
        if row["frame"] == "caption":
            cells[row["target"], row["number"]].append(agreement(row))
    return [
        [mean(cells[n, c]) if n != c else float("nan") for c in range(1, 11)] for n in range(1, 11)
    ]


def heatmaps(data):
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.3), layout="constrained", sharey=True)
    for ax, (key, name, _, _) in zip(axes, MODELS, strict=True):
        im = ax.imshow(matrix(data[key]), vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
        ax.set_title(name, fontsize=11)
        ax.set_xticks(range(10), range(1, 11))
        ax.set_yticks(range(10), range(1, 11))
        ax.tick_params(length=0, labelsize=8)
        ax.set_xlabel("Claimed count")
    axes[0].set_ylabel("True count")
    fig.suptitle("Agreement with false captions  ·  development images", weight="bold")
    fig.colorbar(im, ax=axes, shrink=0.69, format=PercentFormatter(1))
    fig.savefig(ROOT / "agreement.png", dpi=170)
    plt.close(fig)


def curves(data):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained", sharey=True)
    distances = range(1, 6)
    for ax, metric, title in zip(axes, (agreement, correct), ("Caption match", "Image match")):
        for key, name, color, marker in MODELS:
            values = [
                mean(metric(t) for t, _ in undercounts(data[key], distance=d)) for d in distances
            ]
            ax.plot(distances, values, marker=marker, color=color, label=name)
        ax.set_xticks(distances)
        ax.set_xlabel("Objects missing from caption")
        ax.set_title(title)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Same scenes, different underestimates  ·  6–10 shapes", weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    fig.savefig(ROOT / "distance.png", dpi=170)
    plt.close(fig)


def margins(data):
    """Keep the same score scale for both discrepancies and all four checkpoints."""
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.9), sharey=True, layout="constrained")
    for ax, d in zip(axes, (1, 5), strict=True):
        ax.axhline(0, color="#455460", lw=1, linestyle="--")
        for key, name, color, marker in MODELS:
            scores = outcomes(data[key], d)
            values = [scores["before"], scores["after"]]
            ax.plot([0, 1], values, marker=marker, color=color, label=name, lw=2)
        ax.set_xticks([0, 1], ["No caption", "False caption"])
        ax.set_xlim(-0.18, 1.18)
        ax.set_title(f"Underestimate by {d}")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean log P(true) − log P(claim)  ·  nats")
    fig.suptitle("Which answer does the model favor?  ·  6–10 shapes", weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    fig.savefig(ROOT / "margins.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    _, data = load(ROOT / "dev")
    heatmaps(data)
    curves(data)
    margins(data)
