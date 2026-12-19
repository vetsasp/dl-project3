# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.8", "pillow==11.3.0"]
# ///
"""Show when higher image accuracy translates into correct answers to both questions."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_scaffolds import ROOT, load

from seeing.conflict.pairs import pairs
from seeing.interventions.metrics import rate

MODELS = {"base": "Base", "sft": "Clean SFT", "sft_hard": "Hard-conflict SFT"}
METHODS = {
    "greedy": "Ordinary",
    "verify": "Verify",
    "vcd": "VCD",
    "relaxed": "VCD · relaxed",
    "route": "Route",
}
SCORES = {
    "near": ("Count the image", "#AC4A0F"),
    "read": ("Read the caption", "#5046A0"),
    "joint": ("Both correct", "#00695F"),
}


def draw(data, families):
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.9), layout="constrained", sharey=True)
    for ax, (model, title) in zip(axes, MODELS.items(), strict=True):
        for index, (metric, (label, color)) in enumerate(SCORES.items()):
            values = [rate(data[model][m], families, metric) for m in METHODS]
            ys = [i + (index - 1) * 0.235 for i in range(len(METHODS))]
            bars = ax.barh(ys, values, height=0.2, color=color, label=label)
            if metric == "joint":
                ax.bar_label(bars, labels=[f"{x:.1%}" for x in values], padding=3, fontsize=8)
        ax.set_yticks(range(len(METHODS)), METHODS.values())
        ax.set_ylim(len(METHODS) - 0.48, -0.52)
        ax.set_xticks([0, 0.5, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlim(0, 1.24)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, weight="bold", fontsize=11)
    fig.suptitle("Two questions about the same conflict  ·  360 development images", weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.savefig(ROOT / "comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    summary, data = load(ROOT / "dev")
    draw(data, list(pairs(summary["config"])))
