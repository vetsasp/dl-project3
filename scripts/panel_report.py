"""Render paired comparisons from frozen JSONL outputs. No GPU or checkpoints needed."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from audit import read
from compare_dev import paired_interval

SEEDS = ("", "42", "43")


def percent(value):
    return f"{100 * value:.1f}"


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|---" + "|---:" * (len(header) - 1) + "|")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def accuracy_table(data):
    for label in data:
        rows = data[label]
        normal = rows["normal"]
        missing = rows.get("missing")
        conflict = rows.get("conflict")
        yield [
            label,
            *[
                percent(mean(r["correct"] for r in rows[c].values())) if c in rows else "—"
                for c in ("normal", "aligned", "conflict", "blank", "missing", "shuffled")
            ],
            percent(mean(r["prediction"] == r["claim"] for r in conflict.values()))
            if conflict
            else "—",
            percent(mean(normal[k]["correct"] - missing[k]["correct"] for k in normal))
            if missing
            else "—",
            sum(r["prediction"] is None for r in normal.values()),
        ]


def seed_table(data):
    for condition in ("normal", "conflict"):
        for model in ("sft", "grpo", "matched_lr"):
            if model + "42" not in data:
                continue
            values = [
                mean(r["correct"] for r in data[model + suffix][condition].values())
                for suffix in SEEDS
            ]
            yield [
                condition,
                model,
                *map(percent, values),
                percent(mean(values)),
                percent(stdev(values)),
            ]


def differences(data):
    """Resample the same scene together across models and training seeds."""
    for cond in ("normal", "conflict"):
        ids = list(data["base"][cond])
        contrasts = [("sft", "base"), ("grpo", "base"), ("sft", "grpo")]
        if "matched_lr42" in data:
            contrasts.extend([("matched_lr", "grpo"), ("matched_lr", "sft")])
        for label, ref in contrasts:
            delta = [
                mean(
                    data[label + s][cond][i]["correct"]
                    - data[ref + s if ref != "base" else ref][cond][i]["correct"]
                    for s in SEEDS
                )
                for i in ids
            ]
            yield f"{label} − {ref} (seed mean)", cond, delta
    for label, ref in (
        ("base_tile", "base"),
        ("grpo_tile", "grpo"),
        ("partial", "grpo"),
        ("matched_lr", "grpo"),
        ("base_grid3", "base_tile"),
        ("grpo_grid3", "grpo_tile"),
        ("low", "balanced"),
    ):
        if label not in data:
            continue
        groups = {"normal": range(1, 16)}
        if label == "low":
            groups = {"1–5": range(1, 6), "6–10": range(6, 11)}
        for group, counts in groups.items():
            delta = [
                r["correct"] - data[ref]["normal"][key]["correct"]
                for key, r in data[label]["normal"].items()
                if r["target"] in counts
            ]
            yield f"{label} − {ref}", group, delta


def intervals(data):
    for contrast, group, delta in differences(data):
        lo, hi = paired_interval(delta)
        yield [contrast, group, len(delta), percent(mean(delta)), f"[{percent(lo)}, {percent(hi)}]"]


def retained(data):
    """Condition on common successes, separately for each paired training seed."""
    for suffix in SEEDS:
        names = ["base", f"sft{suffix}", f"grpo{suffix}"]
        ids = [
            i for i in data["base"]["normal"] if all(data[k]["normal"][i]["correct"] for k in names)
        ]

        rates = [
            percent(mean(data[model]["conflict"][i]["correct"] for i in ids)) if ids else "—"
            for model in names
        ]
        yield [suffix or "41", len(ids), *rates]


def load(folder):
    summary = json.loads((folder / "summary.json").read_text())
    data = {}
    for label in summary["scores"]:
        if label.endswith("_public"):
            continue
        by_condition = {}
        for r in read(folder / f"{label}.jsonl"):
            by_condition.setdefault(r["condition"], {})[r["id"]] = r
        data[label] = by_condition
    return data


def report(folder):
    data = load(folder)
    print(f"## {folder.name}\n")
    print(
        "Accuracy and caption matches in %, normal minus missing in points. Invalid is a count of normal responses.\n"
    )
    table(
        [
            "Method",
            "Normal",
            "Aligned",
            "Conflict",
            "Blank",
            "Missing",
            "Shuffled",
            "Caption",
            "Gap",
            "Invalid",
        ],
        accuracy_table(data),
    )
    table(["Condition", "Model", "41", "42", "43", "Mean", "Sample SD"], seed_table(data))
    table(["Contrast", "Subset", "Scenes", "Change (pp)", "95% interval (pp)"], intervals(data))
    print(
        "Descriptive conflict accuracy on scenes all three full-image models counted correctly without captions, per seed.\n"
    )
    table(["Seed", "Shared scenes", "Base", "SFT", "GRPO"], retained(data))
    if "low" in data:
        table(
            ["SFT training", "1–5 accuracy", "6–10 accuracy", "Predicted ≤5 on 6–10"],
            range_rows(data),
        )


def range_rows(data):
    for name in ("low", "balanced"):
        rows = list(data[name]["normal"].values())
        small = [r for r in rows if r["target"] <= 5]
        large = [r for r in rows if r["target"] > 5]
        yield [
            name,
            percent(mean(r["correct"] for r in small)),
            percent(mean(r["correct"] for r in large)),
            percent(mean(r["prediction"] is not None and r["prediction"] <= 5 for r in large)),
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    print("# Paired evaluation tables\n")
    print(
        "Normal and conflict seed means use the same scenes for seeds 41–43. Other contrasts use seed 41. "
        "Percentile intervals use 5,000 paired scene resamples (seed 317), conditional on the fitted models. "
        "No multiplicity correction. Treat ablations as exploratory.\n"
    )
    for folder in parser.parse_args().folders:
        report(folder)
    print(
        "See the [protocol](protocol.md) for model settings and the [report notes](README.md) for interpretation."
    )
