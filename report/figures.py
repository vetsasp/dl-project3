# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib==3.10.8", "pillow==11.3.0"]
# ///
"""Build the paper's scenes, plots and two main tables from the archived runs."""

import json
import sys
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from PIL import ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from panel_report import SEEDS, load, percent
from review import FULL, ordering_rows, outcomes, shared_successes

from seeing.data import SIDE, scenes
from seeing.evaluation import parse

RESULTS = ROOT / "results/milestone-4"
OUT = ROOT / "report/build"
METHODS = {
    "base": ("Base", "#566579", "o"),
    "sft": ("SFT", "#007669", "s"),
    "grpo": ("GRPO", "#ba4d19", "^"),
    "matched_lr": ("GRPO-H", "#5046a0", "D"),
}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def training_folder(run):
    earlier = {"sft": "milestone-2/sft", "grpo": "milestone-3/grpo"}
    return RESULTS.parent / earlier[run] if run in earlier else RESULTS / "training" / run


def examples():
    for split, indices in (("test", (53, 4, 74, 422, 340)), ("ood_count", (5,))):
        samples = list(scenes(split))
        for index in indices:
            scene = samples[index]
            image = scene.render()
            if index in (422, 340):
                area = SIDE**2 - image.convert("L").histogram()[255]
                print(scene.id, scene.answer, "shapes,", area, "foreground pixels")
                labels = METHODS
            elif index in (4, 74):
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


def main_tables(data):
    """Generate TeX rows rather than copying rounded numbers from Markdown."""
    ids = list(data["base"]["normal"])
    full_rows = []
    for key, runs in FULL.items():
        cells = [METHODS[key][0]]
        for condition in ("normal", "conflict"):
            acc = [mean(data[k][condition][i]["correct"] for i in ids) for k in runs]
            cell = percent(mean(acc))
            if len(acc) > 1:
                cell = rf"${cell}\pm{percent(stdev(acc))}$"
            cells.append(cell)
        cells.append(percent(outcomes(data, runs, ids)[1]))
        if key == "base":
            cells.extend(["---", "---"])
        else:
            summaries = []
            for run in runs:
                summaries.append(json.loads((training_folder(run) / "summary.json").read_text()))
            updates = sorted({s["updates"] for s in summaries})
            cells.append("--".join(map(str, updates)))
            cells.append(f"{mean(s['training_s'] for s in summaries):.0f}")
        full_rows.append(" & ".join(cells))
    (OUT / "training.tex").write_text("\\\\\n".join(full_rows) + "\n")

    paired_rows = []
    for key in ("base", "base_tile", "sft", "grpo", "grpo_tile"):
        name = METHODS[key.removesuffix("_tile")][0]
        if key.endswith("_tile"):
            name += " + tiles"
        stats = {
            c: mean(data[key][c][i]["correct"] for i in ids)
            for c in ("normal", "aligned", "conflict", "missing", "blank", "shuffled")
        }
        stats["gap"] = stats["normal"] - stats["missing"]
        paired_rows.append(" & ".join([name, *map(percent, stats.values())]))
    (OUT / "paired.tex").write_text("\\\\\n".join(paired_rows) + "\n")

    areas = {s.id: SIDE**2 - s.render().convert("L").histogram()[255] for s in scenes("test")}
    (less, more), _ = ordering_rows(data, areas)
    ranks = [
        " & ".join([METHODS[key][0], a, b])
        for key, a, b in zip(FULL, less[3:], more[3:], strict=True)
    ]
    (OUT / "ordering.tex").write_text("\\\\\n".join(ranks) + "\n")


def conflict_plot(data):
    shared = shared_successes(data)
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.1), layout="constrained")
    for ax, ids, title in zip(
        axes,
        [list(data["base"]["normal"]), shared],
        ["All test scenes", "All ten initially correct"],
        strict=True,
    ):
        ax.set_title(f"{title}  (n = {len(ids)})", loc="left", fontweight="bold", fontsize=10)
        for i, (key, runs) in enumerate(FULL.items()):
            left = 0
            for part, label, color in zip(
                outcomes(data, runs, ids),
                ["Image", "False caption", "Neither"],
                ["#007669", "#ac4a0f", "#566579"],
                strict=True,
            ):
                ax.barh(
                    METHODS[key][0],
                    part,
                    height=0.69,
                    left=left,
                    color=color,
                    label=label if i == 0 else None,
                )
                if part > 0.1:
                    ax.text(
                        left + part / 2,
                        i,
                        f"{part:.1%}",
                        color="white",
                        fontsize=8,
                        ha="center",
                        va="center",
                    )
                left += part
        ax.invert_yaxis()
        ax.set(xlim=(0, 1), xticks=[0, 0.5, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=3)
    save(fig, "conflict")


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
        runs = [rows(training_folder(run) / "steps.jsonl") for run in FULL[key]]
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
    test = load(RESULTS / "test")
    main_tables(test)
    conflict_plot(test)
    learning()
    generalization()
