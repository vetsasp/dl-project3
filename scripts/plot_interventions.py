# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.8", "pillow==11.3.0"]
# ///
"""Plot free-answer accuracy and paired source selection at fixed training steps."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_interventions import ROOT, load
from intervention_report import trajectory

from seeing.conflict.pairs import pairs
from seeing.interventions.metrics import CORE, rate

POLICIES = {
    "base": "Base",
    "sft": "SFT · clean",
    "sft_aligned": "SFT · aligned",
    "sft_random": "SFT · random",
    "sft_hard": "SFT · hard",
    "sft_curriculum": "SFT · curriculum",
    "grpo": "GRPO · low rate",
    "matched_lr": "GRPO · clean",
    "grpo_random": "GRPO · random",
    "grpo_hard": "GRPO · hard",
}
COLORS = ("#455968", "#AC4A0F", "#5046A0", "#00695F")
LABELS = ("Clean image", "Near conflict", "Read caption", "Both questions")


def sources(data, families):
    fig, ax = plt.subplots(figsize=(9, 5.8), layout="constrained")
    ys = range(len(POLICIES))
    for y in (0, 2, 4, 6, 8):
        ax.axhspan(y - 0.5, y + 0.5, color="#F1F5F7", zorder=0)
    for i, (metric, color, label) in enumerate(zip(CORE, COLORS, LABELS, strict=True)):
        for y, name in enumerate(POLICIES):
            value = rate(data[name], families, metric)
            ax.barh(y, value, left=i * 1.6, height=0.59, color=color)
            ax.text(i * 1.6 + 1.46, y, f"{value:.1%}", ha="right", va="center", fontsize=9)
        ax.text(i * 1.6, -0.8, label, weight="bold", color=color, fontsize=10)
    ax.set_yticks(ys, list(POLICIES.values()))
    ax.set_xlim(-0.04, 6.4)
    ax.set_ylim(len(POLICIES) - 0.5, -1.2)
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Which source does the model follow?  ·  360 development images", weight="bold")
    fig.savefig(ROOT / "sources.png", dpi=170)
    plt.close(fig)


def learning(cfg, data, families):
    fig, axes = plt.subplots(
        2, 3, figsize=(10, 5.9), sharex=True, sharey=True, layout="constrained"
    )
    names = ("sft_random", "sft_hard", "sft_curriculum", "grpo_random", "grpo_hard", "sft_aligned")
    for ax, name in zip(axes.flat, names, strict=True):
        points = list(trajectory(cfg, data, families, name))
        for k, color, label, mark in zip(CORE, COLORS, LABELS, "os^D", strict=True):
            ax.plot(
                [n for n, _ in points],
                [scores[k] for _, scores in points],
                label=label,
                marker=mark,
                color=color,
                markersize=4,
                linewidth=1.7,
            )
        ax.set_title(POLICIES[name], fontsize=11)
        ax.set_xticks([n for n, _ in points])
        ax.set_ylim(-0.04, 1.04)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Accuracy by training batch  ·  same 36 development images", weight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    fig.savefig(ROOT / "curves.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    cfg, data = load()
    families = list(pairs(cfg))
    sources(data, families)
    learning(cfg, data, families)
