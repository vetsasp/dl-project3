"""Rebuild the paired dev comparison from saved predictions, without GPU dependencies."""

import argparse
import json
import random
from pathlib import Path

from seeing.evaluation import summarize


def load_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if any(row["split"] != "dev" for row in rows):
        raise ValueError("Expected only development examples")
    return rows


def paired_interval(deltas):
    """Resample scenes with both models' answers held together."""
    rng = random.Random(317)
    n = len(deltas)
    estimates = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(5000))
    return estimates[125], estimates[4874]


def compare(base, trained):
    metrics = [summarize(rows) for rows in (base, trained)]
    indexed = [{(r["condition"], r["id"]): r for r in rows} for rows in (base, trained)]
    if (
        indexed[0].keys() != indexed[1].keys()
        or len(indexed[0]) != len(base)
        or len(base) != len(trained)
    ):
        raise ValueError("Missing or duplicate paired predictions")
    for key, first in indexed[0].items():
        second = indexed[1][key]
        if any(first[k] != second[k] for k in ("target", "source_id", "claim")):
            raise ValueError(f"Different model inputs or labels: {key}")
    print("| Condition | Base | SFT | Change (pp) | 95% paired interval (pp) | Fixed / lost |")
    print("|---|---:|---:|---:|---:|---:|")
    for name in metrics[0]:
        a, b = (m[name]["accuracy"] for m in metrics)
        deltas = [
            indexed[1][k]["correct"] - r["correct"] for k, r in indexed[0].items() if k[0] == name
        ]
        lo, hi = paired_interval(deltas)
        print(
            f"| {name} | {a:.1%} | {b:.1%} | {100 * (b - a):+.1f} | "
            f"[{100 * lo:+.1f}, {100 * hi:+.1f}] | {deltas.count(1)} / {deltas.count(-1)} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("sft", type=Path)
    args = parser.parse_args()
    compare(load_rows(args.base), load_rows(args.sft))
