"""Render the development contrasts from the archived free replies and log scores."""

import sys
from pathlib import Path
from statistics import mean

from audit_conflict import load
from conflict_margins import margin_table
from conflict_transfer import comparisons
from panel_report import percent, table

from seeing.conflict.metrics import (
    MATCHED,
    agreement,
    correct,
    direction,
    edit_rates,
    effect_interval,
    family_effects,
    outcomes,
    undercounts,
)
from seeing.conflict.prompts import FRAMES


def effects(families, data):
    for model, rows in data.items():
        values = []
        for matched in (False, True):
            strata = family_effects(rows, families, matched)
            delta, lo, hi = map(percent, effect_interval(strata))
            values.append(f"{delta} [{lo}, {hi}]")
        yield [model, *values]


def counts(data):
    for model, rows in data.items():
        for distance in (1, 5):
            result = outcomes(rows, distance)
            yield [
                model,
                f"−{distance}",
                percent(result["image"]),
                percent(result["number"]),
                percent(result["other"]),
                f"{result['switches']}/{result['normal']}",
                f"{result['before']:.2f}",
                f"{result['after']:.2f}",
            ]


def cues(data):
    for model, rows in data.items():
        for frame in ("caption", *FRAMES):
            rates = []
            for distance in (1, 5):
                subset = [row for row, _ in undercounts(rows, frame, distance)]
                rates.extend(percent(mean(map(f, subset))) for f in (agreement, correct))
            yield [model, frame, *rates]


def edits(families, data):
    for model, rows in data.items():
        normal = [r for r in rows.values() if r["frame"] == "normal"]
        aligned = [r for r in rows.values() if r["number"] == r["target"]]
        scores = [mean(map(correct, group)) for group in (normal, aligned)]
        for captioned in (False, True):
            scores.extend(edit_rates(rows, families, captioned))
        yield [model, *map(percent, scores)]


def matched(data):
    for model, rows in data.items():
        rates = []
        for index in (0, 1):
            by_count = []
            for n, claims in MATCHED.items():
                subset = [
                    r
                    for r in rows.values()
                    if r["frame"] == "caption" and r["target"] == n and r["number"] == claims[index]
                ]
                by_count.append(mean(map(agreement, subset)))
            rates.append(percent(mean(by_count)))
        yield [model, *rates]


def signs(data):
    for model, rows in data.items():
        rates = (*direction(rows, -1), *direction(rows, 1))
        yield [model, *map(percent, rates)]


def main(folder):
    families, data = load(folder)
    print("# Caption experiments: development results\n")
    print(f"{len(families)} one-object edits. Seed 41 adapters. Rates in %.\n")
    print("## Near minus far number agreement\n")
    print("Percentage points, paired 95% intervals from 5,000 family resamples within")
    print("each transition (seed 823). Conditional on these checkpoints, exploratory.\n")
    table(["Policy", "Underestimate: 1 vs 5", "Matched: ±1 vs ±4"], effects(families, data))
    print("Matched number frequencies: equal weight on 5, 6, 9 and 10.\n")
    table(["Policy", "Near", "Far"], matched(data))
    print("## Same images with 6–10 shapes\n")
    print("Switch = copied the incorrect number among originally correct replies.")
    print("Margins: mean log P(true) − log P(claim), in nats, without and with caption.\n")
    table(
        ["Policy", "Error", "Image", "Number", "Other", "Switch", "Before", "After"], counts(data)
    )
    print("Unit errors in either direction on the same 6–9 shape images. The 10s")
    print("are excluded because the sweep ends at 10. This contrast is exploratory.\n")
    table(["Policy", "−1: number", "−1: image", "+1: number", "+1: image"], signs(data))
    margin_table(data, families)
    print("## Change the source of the same number\n")
    print("The number control is an unrelated identifier. Near = −1; far = −5.\n")
    table(["Policy", "Cue", "Near: number", "Near: image", "Far: number", "Far: image"], cues(data))
    print("## Change the image, hold the text fixed\n")
    print("Normal and aligned score single images. Both = both counts exact; +1 = answer")
    print("increased by one. Fixed captions average both endpoint claims per pair.\n")
    table(
        ["Policy", "Normal", "Aligned", "Both", "+1", "Fixed: both", "Fixed: +1"],
        edits(families, data),
    )
    comparisons(data, families)
    print("See the [protocol](protocol.md) and [interpretation](README.md).")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/milestone-8/dev"))
