# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.8", "pillow==11.3.0"]
# ///
"""Build the paper's figures and tables from archived data at the repository root."""

import json
import sys
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import evidence
import scaling
from panel_report import load, percent
from review import FULL, outcomes

RESULTS = ROOT / "results/milestone-4"
METHODS = {
    "base": ("Base", "#566579", "o"),
    "sft": ("SFT", "#007669", "s"),
    "grpo": ("GRPO", "#ba4d19", "^"),
    "matched_lr": ("GRPO-H", "#5046a0", "D"),
}


def training_summary(run):
    earlier = {"sft": "milestone-2/sft", "grpo": "milestone-3/grpo"}
    folder = RESULTS.parent / earlier[run] if run in earlier else RESULTS / "training" / run
    return json.loads((folder / "summary.json").read_text())


def counting_scores(data, runs):
    ids = list(data["base"]["normal"])
    for condition in ("normal", "conflict"):
        acc = [mean(data[k][condition][i]["correct"] for i in ids) for k in runs]
        cell = percent(mean(acc))
        if len(acc) > 1:
            cell = rf"${cell}\pm{percent(stdev(acc))}$"
        yield cell
    yield percent(outcomes(data, runs, ids)[1])


def counting_table():
    data = load(RESULTS / "test")
    for key, runs in FULL.items():
        name = METHODS[key][0]
        updates, seconds = "---", "---"
        if key != "base":
            summaries = [training_summary(run) for run in runs]
            updates = "--".join(map(str, sorted({s["updates"] for s in summaries})))
            seconds = f"{mean(s['training_s'] for s in summaries):.0f}"
        yield [name, *counting_scores(data, runs), updates, seconds]
        if key in ("base", "grpo"):
            yield [name + " + tiles", *counting_scores(data, [key + "_tile"]), "---", "---"]


def discrepancies():
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(3.31, 1.97), layout="constrained")
    for ax, title in zip(axes, ("Copied caption", "Counted correctly"), strict=True):
        ax.set_title(title, fontsize=8, fontweight="bold")
        ax.set(ylim=(-0.035, 1.04), yticks=[0, 0.25, 0.5, 0.75, 1])
        ax.set_xticks(range(1, 6))
        ax.tick_params(labelsize=7)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce4e8", linewidth=0.7)
        ax.tick_params(length=0, pad=4)
    for key, values in evidence.discrepancies():
        name, color, marker = METHODS[key]
        for ax, ys in zip(axes, values, strict=True):
            ax.plot(range(1, 6), ys, marker=marker, ms=3, color=color, lw=1.1, label=name)
    fig.supxlabel("Caption shortfall", fontsize=8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=4,
        frameon=False,
        fontsize=7,
        columnspacing=1,
        handlelength=1.4,
        handletextpad=0.4,
    )
    fig.savefig(evidence.OUT / "discrepancies.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    evidence.OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    evidence.tex("training", counting_table())
    discrepancies()
    evidence.development()
    evidence.held_out()
    scaling.scaling(evidence.tex, evidence.OUT)
