"""Figure 4 and Table 6: more read-back practice and more wordings (milestone 15)."""

import sys
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from panel_report import percent

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_wording import load, value

INK, MUTED, TEAL = "#173348", "#5F7482", "#00695F"
NAMES = {
    "clean": "Clean",
    "verify": "Verify",
    "select": "Select",
    "select12": "Select-12",
    "select3x3": "Select, 3x",
    "select12x3": "Select-12, 3x",
}
# Vertical label offsets in points; labels sit right of the mean, except Verify under Swap.
NUDGE = {
    ("fresh", "verify"): 4,
    ("fresh", "select12"): 5,
    ("fresh", "select"): -5,
    ("swap", "verify"): 10,
    ("swap", "select3x3"): 4,
    ("swap", "select12"): 6,
    ("swap", "select"): -5,
}


def points(runs, policy, family):
    xs = value(runs, policy, f"{family}_image")
    return xs and (xs, value(runs, policy, f"{family}_text"))


def figure(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.05), sharey=True, layout="constrained")
    titles = {"fresh": "Fresh wording", "swap": "Swap wording"}
    for ax, (family, title) in zip(axes, titles.items(), strict=True):
        ax.plot([0, 1], [1, 0], color="#9FB1BA", lw=1, ls=(0, (4, 3)), zorder=1)
        for policy, name in NAMES.items():
            found = points(runs, policy, family)
            if found is None:
                continue
            color = TEAL if policy.endswith("x3") else MUTED
            ax.scatter(*found, s=11, color=color, alpha=0.5, lw=0, zorder=2)
            x, y = map(mean, found)
            ax.scatter(x, y, s=44, marker="D", color=color, edgecolor="white", lw=0.8, zorder=3)
            left = (family, policy) == ("swap", "verify")
            ax.annotate(
                name,
                (x, y),
                (2 if left else 12, NUDGE.get((family, policy), 0)),
                textcoords="offset points",
                ha="right" if left else "left",
                va="center",
                fontsize=8.5,
                color=INK,
                fontweight="bold" if policy == "select12x3" else "normal",
                zorder=4,
            )
        ax.set_title(title, loc="left", fontweight="bold", fontsize=10, color=INK)
        ax.set(xlim=(0, 1.42), ylim=(0, 1.04), xlabel="Counted image when asked")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_ticks([0, 0.25, 0.5, 0.75, 1])
            axis.set_major_formatter(PercentFormatter(1))
        ax.spines[:].set_visible(False)
        ax.grid(color="#dce4e8", lw=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=4)
    axes[0].set_ylabel("Read caption when asked")
    fig.savefig(out / "practice.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def rows(runs):
    labels = {
        "verify": ("Verify", "---", "---"),
        "select": ("Select", "108", "3"),
        "select12": ("Select-12", "108", "12"),
        "select3x3": (r"Select, $3\times$ (post-hoc)", "324", "3"),
        "select12x3": (r"Select-12, $3\times$", "324", "12"),
    }
    for policy, label in labels.items():
        cells = []
        for key in ("normal", "aligned", "joint", "swap_joint", "fresh_joint", "held"):
            found = value(runs, policy, key)
            cells.append(r"\emph{pend.}" if found is None else percent(mean(found)))
        yield [*label, *cells]


def scaling(tex, out):
    runs = load()
    tex("practice", rows(runs))
    figure(runs, out)
