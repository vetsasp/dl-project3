"""Reproduce the exploratory distance pattern in the original test archive."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from panel_report import SEEDS, percent, table

ROOT = Path("results/milestone-4/test")


def groups(model):
    by_distance = defaultdict(list)
    suffixes = ("",) if model == "base" else SEEDS
    for suffix in suffixes:
        rows = list(map(json.loads, (ROOT / f"{model}{suffix}.jsonl").read_text().splitlines()))
        normal = {r["id"]: r["correct"] for r in rows if r["condition"] == "normal"}
        for row in rows:
            if row["condition"] != "conflict" or row["target"] < 6:
                continue
            distance = abs(row["claim"] - row["target"])
            key = "5+" if distance >= 5 else "3–4" if distance >= 3 else str(distance)
            hit = row["prediction"] == row["claim"]
            by_distance[key].append((row["id"], normal[row["id"]], hit))
    return by_distance


def summary():
    for model in ("base", "sft", "grpo", "matched_lr"):
        for distance, group in sorted(groups(model).items()):
            scenes = len({key for key, _, _ in group})
            rate = mean(hit for _, _, hit in group)
            switches = [hit for _, correct, hit in group if correct]
            yield [model, distance, scenes, percent(rate), f"{sum(switches)}/{len(switches)}"]


if __name__ == "__main__":
    print("# Discovery: one false caption per scene\n")
    print("Exploratory reanalysis of the archived 6–10 shape test subset. Different")
    print("images contribute to different distances. Agreement is in %. Switches count")
    print("matches among correct uncaptioned replies. Trained rows pool three seeds")
    print("on the same images; the denominator counts decisions, not distinct scenes.\n")
    table(["Policy", "Absolute error", "Scenes", "Agreement", "Switches"], summary())
    print("See [the follow-up protocol](protocol.md) for the within-image design.")
