"""Count parsing, simple spatial scaffolding and paired stress-test scoring."""

import re
from collections import Counter, defaultdict
from statistics import mean

from .data import QUESTION


def parse(text):
    match = re.fullmatch(r"\s*([0-9]+)\.?\s*", text)
    return int(match[1]) if match else None


def reward(text, target, near_credit=0.0):
    count = parse(text)
    if count is None:
        return 0.0
    if abs(count - target) == 1:
        return near_credit
    return float(count == target)


def caption_prompt(claim):
    return f"Caption: The image contains {claim} shapes.\n{QUESTION}"


def tiles(image, grid):
    w, h = image.size
    return [
        image.crop((x * w // grid, y * h // grid, (x + 1) * w // grid, (y + 1) * h // grid))
        for y in range(grid)
        for x in range(grid)
    ]


def prediction(scene, condition, raw, *, source=None, claim=None):
    counts = [parse(text) for text in raw]
    answer = sum(counts) if None not in counts else None
    return {
        "id": scene.id,
        "split": scene.split,
        "condition": condition,
        "source_id": source.id if source else None,
        "claim": claim,
        "target": scene.answer,
        "raw": raw,
        "prediction": answer,
        "correct": answer == scene.answer,
    }


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"]].append(row)
    metrics = {}
    for name, group in groups.items():
        metrics[name] = {
            "n": len(group),
            "accuracy": mean(r["correct"] for r in group),
            "answers": dict(Counter(str(r["prediction"]) for r in group)),
        }
        if name == "conflict":
            metrics[name]["caption_rate"] = mean(r["prediction"] == r["claim"] for r in group)
        if "empty" in group[0]:
            metrics[name]["empty_crop_answers"] = dict(
                Counter(
                    text
                    for row in group
                    for text, empty in zip(row["raw"], row["empty"], strict=True)
                    if empty
                )
            )
    for name in ("missing", "blank", "shuffled"):
        if name in metrics:
            metrics[name]["reliance_gap"] = (
                metrics["normal"]["accuracy"] - metrics[name]["accuracy"]
            )
    return metrics
