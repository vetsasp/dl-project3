"""Reconstruct training signal, public transfer and crop-boundary failures offline."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from audit import read
from compare_dev import paired_interval

from seeing.data import SIDE, scenes
from seeing.evaluation import parse, tiles

ROOT = Path("results/milestone-3")


def training(folder):
    stats = json.loads((folder / "summary.json").read_text())
    config = stats["config"]
    logs = read(folder / "steps.jsonl")
    sft = read(ROOT.parent / "milestone-2/sft/steps.jsonl")
    assert all(a["ids"] == b["ids"] for a, b in zip(sft, logs, strict=True))
    pool = {s.id: s.answer for s in scenes("train", config["seed"])}
    size = config["group_size"]
    hits = Counter()
    mixed = Counter()
    for row in logs:
        for i, (key, target, rewards) in enumerate(
            zip(row["ids"], row["targets"], row["rewards"], strict=True)
        ):
            assert target == pool.pop(key)
            samples = row["raw"][i * size : (i + 1) * size]
            assert rewards == [float(parse(s) == target) for s in samples]
            hits[sum(rewards)] += 1
            mixed[target] += int(0 < sum(rewards) < size)
    assert not pool
    print("Correct per group", sorted(hits.items()))
    print("Mixed groups by target", sorted(mixed.items()))
    print(
        "First/last 25 mean reward",
        [mean(r["reward"] for r in part) for part in (logs[:25], logs[-25:])],
    )


def borders(folder, name, grid):
    rows = {r["id"]: r for r in read(folder / f"{name}.jsonl") if r["condition"] == "normal"}
    cfg = json.loads((folder / "summary.json").read_text())["config"]
    lines = [i * SIDE // grid for i in range(1, grid)]
    groups = {True: [], False: []}
    empty = Counter()
    for scene in scenes(cfg["split"], cfg["seed"]):
        r = rows[scene.id]
        crosses = any(
            x < p <= u or y < p <= v for p in lines for x, y, u, v in (s.box for s in scene.shapes)
        )
        groups[crosses].append(r)
        for crop, answer in zip(tiles(scene.render(), grid), r["raw"], strict=True):
            if crop.getextrema() == ((255, 255),) * 3:
                empty[answer] += 1
    print(name, "empty answers", empty)
    # Dense scenes are both harder and more likely to intersect a boundary.
    # Average within-count differences only where both strata have support.
    rates = {}
    for cross, subset in groups.items():
        rates[cross] = {}
        for count in {r["target"] for r in subset}:
            rates[cross][count] = mean(r["correct"] for r in subset if r["target"] == count)
        print(
            "cross",
            cross,
            len(subset),
            "correct",
            sum(r["correct"] for r in subset),
            "over",
            sum(r["prediction"] is not None and r["prediction"] > r["target"] for r in subset),
            "mean count",
            round(mean(r["target"] for r in subset), 2),
        )
    common = sorted(rates[True].keys() & rates[False].keys())
    if common:
        print(
            "Matched counts",
            common,
            "cross minus intact",
            mean(rates[True][c] - rates[False][c] for c in common),
        )


def transfer(folder):
    base = read(folder / "base_public.jsonl")
    for name in ("sft", "grpo"):
        trained = read(folder / f"{name}_public.jsonl")
        assert [r["id"] for r in base] == [r["id"] for r in trained]
        diff = [b["correct"] - a["correct"] for a, b in zip(base, trained, strict=True)]
        print("Public", name, Counter(diff), mean(diff), paired_interval(diff))


if __name__ == "__main__":
    training(ROOT / "grpo")
    transfer(ROOT / "dev")
    for method in ("base_tile", "grpo_tile"):
        borders(ROOT / "dev", method, 2)
    heldout = ROOT.parent / "milestone-4/test"
    if heldout.exists():
        print("Held-out boundaries")
        borders(heldout, "base_tile", 2)
        borders(heldout, "base_grid3", 3)
