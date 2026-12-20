"""Paper illustrations and tables for the paired evidence experiments."""

from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from audit_conflict import load as load_claims
from audit_interventions import load as load_training
from audit_scaffolds import load as load_decoding
from audit_source_panel import ROOT, load
from confirmation_report import MANIFEST, SEEDS, check_freeze, trace
from matplotlib.ticker import PercentFormatter
from panel_report import percent
from plot_sources import POLICIES, rates

from seeing.conflict.metrics import agreement, correct, undercounts
from seeing.conflict.pairs import pairs
from seeing.interventions.metrics import rate
from seeing.source.panel import families
from seeing.source.scores import per_family

OUT = Path("report/build")
RESULTS = Path("results")
METRICS = ("normal", "near", "read", "joint", "aligned", "both")


def tex(name, rows):
    text = "\\\\\n".join(" & ".join(map(str, row)) for row in rows)
    (OUT / f"{name}.tex").write_text(text + "\n")


def development():
    cfg, training = load_training()
    _, decoding = load_decoding(RESULTS / "milestone-10/dev")
    dev_pairs = list(pairs(cfg))
    models = {
        "Base": training["base"],
        "Clean SFT": training["sft"],
        "Aligned SFT": training["sft_aligned"],
        "Random SFT": training["sft_random"],
        "Curriculum SFT": training["sft_curriculum"],
        "Hard SFT": training["sft_hard"],
        "Random GRPO": training["grpo_random"],
        "Hard GRPO": training["grpo_hard"],
    }
    methods = {
        "Clean SFT": decoding["sft"]["greedy"],
        "+ Verify": decoding["sft"]["verify"],
        "+ VCD": decoding["sft"]["vcd"],
        "+ VCD, relaxed": decoding["sft"]["relaxed"],
        "+ Route": decoding["sft"]["route"],
        "Hard SFT + Verify": decoding["sft_hard"]["verify"],
    }
    for table, data in (("mixtures", models), ("scaffolds", methods)):
        tex(
            table,
            ([m, *(percent(rate(rs, dev_pairs, k)) for k in METRICS)] for m, rs in data.items()),
        )


def discrepancies():
    _, data = load_claims(RESULTS / "milestone-8/dev")
    for key, rows in data.items():
        curves = [
            [mean(metric(r) for r, _ in undercounts(rows, distance=d)) for d in range(1, 6)]
            for metric in (agreement, correct)
        ]
        yield key, curves


def illustration(pairs_test, first_seed):
    pair = next(p for p in pairs_test if p.before.answer == 8)
    assert pair.key == "edit-test-0007" and pair.after.answer == 9
    assert pair.after.shapes[-1].kind == "circle" and pair.after.shapes[-1].color == "#245cba"
    for scene in (pair.before, pair.after):
        scene.render().save(OUT / f"{scene.id}.png")
    replies = {name: values[:3] for name, *values in trace(first_seed)}
    labels = ("clean", "hard", "verify", "select")
    tex("trace", ([k.title(), *replies[k]] for k in labels))


def confirmation(freeze):
    runs = []
    for seed in SEEDS:
        cfg, data = load(ROOT / "test" / str(seed), MANIFEST, "test", seed, freeze)
        runs.append(data)
    pairs_test = list(families(cfg))
    illustration(pairs_test, runs[0])
    fresh = [
        d["select"][s.id, "fresh_text"]["prediction"] == s.answer
        for d in runs
        for p in pairs_test
        for s in (p.before, p.after)
    ]
    print("Select: image answers to Fresh read-back", sum(fresh), "of", len(fresh))
    original, wordings = [], []
    for method, name in POLICIES.items():
        counts = [name]
        wording = [name]
        for key in (*METRICS, "swap_joint", "fresh_joint", "all_six"):
            if method == "route" and key not in METRICS:
                wording.append("---")
                continue
            scores = [mean(per_family(d[method], pairs_test, key)) for d in runs]
            cell = percent(mean(scores))
            if key == "joint":
                wording.extend(map(percent, scores))
                cell = rf"${cell}\pm{percent(stdev(scores))}$"
            (counts if key in METRICS else wording).append(cell)
        original.append(counts)
        wordings.append(wording)
    tex("confirmed", original)
    tex("wordings", wordings)


def shifts(freeze):
    splits = {"style": "New style", "count": "11–15 shapes", "public": "CountBenchQA"}
    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.2), sharey=True, layout="constrained")
    labels = [label for name, label in POLICIES.items() if name != "route"]
    for ax, (split, title) in zip(axes, splits.items(), strict=True):
        runs = [rates(split, seed, freeze) for seed in SEEDS]
        for i, name in enumerate(m for m in POLICIES if m != "route"):
            scores = [run[name, "joint"] for run in runs]
            color = "#00695F" if name == "select" else "#485F70"
            ax.hlines(i, min(scores), max(scores), color=color, linewidth=1.3)
            ax.scatter(scores, [i] * len(scores), color=color, s=13, alpha=0.6)
            ax.scatter(mean(scores), i, marker="D", color=color, s=32, edgecolor="white", lw=0.5)
            ax.text(1.32, i, f"{mean(scores):.1%}", va="center", ha="right", size=8, color=color)
        ax.set_title(title, weight="bold", loc="left", size=10)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xlim(-0.04, 1.35)
        ax.set_xticks([0, 0.5, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x", color="#dce4e8", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=4)
    fig.savefig(OUT / "shifts.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def held_out():
    freeze = check_freeze()
    confirmation(freeze)
    shifts(freeze)
