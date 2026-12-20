# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.8", "pillow==11.3.0"]
# ///
"""Show individual training seeds for image accuracy, reading and joint source selection."""

import sys
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audit_photos
from audit_source_panel import ROOT, load
from confirmation_report import MANIFEST, SEEDS, check_freeze, photo_scores

from seeing.source.panel import families
from seeing.source.scores import per_family

POLICIES = {
    "clean": "Clean SFT",
    "verify": "Clean + verify",
    "hard": "Hard conflicts",
    "agree": "Agree control",
    "select": "Select training",
    "route": "Clean + route",
}
SPLITS = {"test": "Shapes 1–10", "style": "New style", "count": "Shapes 11–15", "public": "Photos"}
COLORS = {"near": "#AA460B", "read": "#5046A0", "joint": "#00695F"}


def rates(split, seed, freeze):
    folder = ROOT / split / str(seed)
    if split == "public":
        items, data = audit_photos.load(folder, MANIFEST, seed, freeze)
        return {(m, k): mean(photo_scores(items, rs, k)) for m, rs in data.items() for k in COLORS}
    cfg, data = load(folder, MANIFEST, split, seed, freeze)
    pairs = list(families(cfg))
    return {(m, k): mean(per_family(rs, pairs, k)) for m, rs in data.items() for k in COLORS}


def plot_column(ax, split, values):
    for i, name in enumerate(POLICIES):
        if i % 2 == 0:
            ax.axhspan(i - 0.48, i + 0.48, color="#F0F4F6", zorder=0)
        if (name, "joint") not in values[0]:
            ax.text(0.5, i, "No matching template", ha="center", va="center", fontsize=8)
            continue
        for j, (metric, color) in enumerate(COLORS.items()):
            xs = [s[name, metric] for s in values]
            y = i + (j - 1) * 0.235
            ax.hlines(y, min(xs), max(xs), color=color, alpha=0.65, linewidth=1.1)
            ax.scatter(xs, [y] * len(xs), color=color, s=15, alpha=0.5, edgecolor="none")
            ax.scatter(mean(xs), y, marker="D", s=26, color=color, edgecolor="white", linewidth=0.5)
            if metric == "joint":
                ax.text(
                    1.27, y, f"{mean(xs):.1%}", va="center", ha="right", fontsize=8, color=color
                )
    ax.set_title(SPLITS[split], weight="bold", size=11)
    ax.set_yticks(range(len(POLICIES)), POLICIES.values())
    ax.set_xticks([0, 0.5, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlim(-0.04, 1.31)
    ax.set_ylim(len(POLICIES) - 0.5, -0.5)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)


if __name__ == "__main__":
    freeze = check_freeze()
    fig, axes = plt.subplots(1, 4, figsize=(11.8, 5), sharey=True, layout="constrained")
    for ax, split in zip(axes, SPLITS, strict=True):
        plot_column(ax, split, [rates(split, s, freeze) for s in SEEDS])
    labels = ("Count image", "Report caption", "Both correct")
    for color, label in zip(COLORS.values(), labels, strict=True):
        axes[0].scatter([], [], marker="D", color=color, label=label)
    fig.legend(loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("Off-by-one conflicts  ·  dots: individual seeds, diamonds: means", weight="bold")
    fig.savefig(ROOT / "transfer.png", dpi=180)
    plt.close(fig)
