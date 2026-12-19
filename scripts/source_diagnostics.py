"""Separate cue switching from fixed-source behavior and check baseline replay."""

import json
from pathlib import Path
from statistics import mean

from panel_report import percent, table


def source_choices(rows):
    """Classify the ordered pair (image question, caption question) on one picture."""
    modes = {"switch": 0, "image": 0, "text": 0, "reverse": 0, "other": 0}
    for (key, condition), row in rows.items():
        if condition != "near":
            continue
        truth, claim = row["target"], row["number"]
        choices = {
            (truth, claim): "switch",
            (truth, truth): "image",
            (claim, claim): "text",
            (claim, truth): "reverse",
        }
        pair = row["prediction"], rows[key, "read"]["prediction"]
        modes[choices.get(pair, "other")] += 1
    return modes


def replay(name, rows):
    archive = Path("results/milestone-8/dev") / f"{name}.jsonl"
    earlier = {
        (row["id"], row["number"]): row["prediction"]
        for row in map(json.loads, archive.read_text().splitlines())
        if row["frame"] in {"normal", "caption"}
    }
    for cond in ("normal", "aligned", "near", "far"):
        sample = [r for r in rows.values() if r["condition"] == cond]
        changed = [r["prediction"] != earlier[r["id"], r["number"]] for r in sample]
        yield sum(changed)


def sign(rows, delta):
    return percent(
        mean(
            r["prediction"] == r["target"]
            for r in rows.values()
            if r["condition"] == "near" and r["number"] - r["target"] == delta
        )
    )


def edit_trace(rows):
    """Reuse the illustrated edit from the earlier discrepancy study."""
    before, after = "edit-dev-0016-a", "edit-dev-0016-b"
    keys = ((before, "aligned"), (after, "near"), (after, "read"), (after, "normal"))
    assert [rows[k]["number"] for k in keys] == [8, 8, 8, None]
    assert [rows[k]["target"] for k in keys] == [8, 9, 8, 9]
    return [rows[k]["prediction"] for k in keys]


def replace_aligned(rows):
    """Change a true caption to the neighboring count with the image fixed."""
    repaired = harmed = other = 0
    for (key, condition), near in rows.items():
        if condition != "near":
            continue
        before = rows[key, "aligned"]["prediction"]
        after = near["prediction"]
        if before == after:
            continue
        if after == near["target"]:
            repaired += 1
        elif before == near["target"]:
            harmed += 1
        else:
            other += 1
    return repaired, harmed, other


def diagnostics(models, data):
    print("## Responses to the two questions\n")
    print("Counts out of 360. Switch = both correct. Image/text = that source on both")
    print("questions. Reverse = both sources swapped. Other includes any third answer.\n")
    table(
        ["Policy", "Switch", "Image", "Text", "Reverse", "Other"],
        ([name, *source_choices(data[name]).values()] for name in models),
    )
    print("Near-conflict image accuracy by direction (%). Each direction has 180 images.")
    print("Underestimates use 2–10 shapes and overestimates 1–9, on opposite views.\n")
    table(
        ["Policy", "Under by 1", "Over by 1"],
        ([name, sign(data[name], -1), sign(data[name], 1)] for name in models),
    )
    print("## Replacing an accurate caption with a near error\n")
    print("Exploratory. Same image and count question. Among 360 images, count changes")
    print("from wrong to right, right to wrong, and one wrong answer to another.\n")
    table(
        ["Policy", "Repaired", "Harmed", "Other change"],
        ([name, *replace_aligned(data[name])] for name in models),
    )
    print("## One edit, three requests and a clean control\n")
    print("Same [pair 0016](../milestone-8/edit.png) selected in Milestone 8 for a clean-SFT")
    print("failure with a different claim. Here the caption stays at **8** as a ninth")
    print("object appears. Each question is a separate model call. Cells are replies.\n")
    table(
        ["Policy", "Count before (8)", "Count after (9)", "Read after (8)", "No caption after (9)"],
        ([name, *edit_trace(data[name])] for name in models),
    )
    print("## Repeatability on the original four policies\n")
    print("Changed parsed answers vs the Milestone 8 archive out of 360 per cell.")
    print("Same pictures, prompts, weights and greedy settings, different batch packing.\n")
    table(
        ["Policy", "Normal", "Aligned", "Near", "Far"],
        ([name, *replay(name, data[name])] for name in ("base", "sft", "grpo", "matched_lr")),
    )
