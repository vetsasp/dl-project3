"""Inspect reward variation and pilot repeatability from raw training outputs."""

import json
from collections import defaultdict
from statistics import mean

from audit_interventions import ROOT
from panel_report import percent, table

from seeing.evaluation import parse

GRPO = ("grpo_random", "grpo_hard")


def steps(name, folder="training"):
    path = ROOT / folder / name / "steps.jsonl"
    return list(map(json.loads, path.read_text().splitlines()))


def groups(rows):
    for row in rows:
        for target, claim, rewards, replies in zip(
            row["targets"], row["claims"], row["rewards"], row["raw"], strict=True
        ):
            kind = "normal" if claim is None else "aligned" if claim == target else "conflict"
            copies = sum(parse(r) == claim for r in replies) if kind == "conflict" else 0
            yield kind, sum(rewards), copies


def counts(hits):
    return [len(hits), hits.count(0), sum(0 < n < 8 for n in hits), hits.count(8)]


def rollout_signals():
    for name in GRPO:
        grouped = defaultdict(list)
        for kind, hits, _ in groups(steps(name)):
            grouped[kind].append(hits)
        for kind in ("normal", "aligned", "conflict"):
            hits = grouped[kind]
            yield [name, kind, *counts(hits), percent(mean(hits) / 8)]


def conflicts():
    for name in GRPO:
        rows = steps(name)
        for end in range(25, len(rows) + 1, 25):
            block = groups(rows[end - 25 : end])
            records = [(n, c) for kind, n, c in block if kind == "conflict"]
            hits, copies = zip(*records, strict=True)
            yield [name, end, *counts(hits), copies.count(8)]


def repeatability():
    """Compare the same images in the pilots and in the main runs before their first save."""
    for name in ("sft_hard", "grpo_hard"):
        pilot = steps(name, "smoke")
        main = steps(name)[: len(pilot)]
        difference = []
        changed = 0
        for a, b in zip(pilot, main, strict=True):
            assert all(a[k] == b[k] for k in ("ids", "targets", "claims"))
            if name == "sft_hard":
                difference.append(abs(a["loss"] - b["loss"]))
            else:
                for x, y in zip(a["raw"], b["raw"], strict=True):
                    changed += sum(i != j for i, j in zip(x, y, strict=True))
        if difference:
            print(f"Maximum absolute difference in the three SFT losses: {max(difference):.5f}.")
        else:
            print(f"Changed GRPO replies: {changed}/384. Same seed; not bitwise reproducible.\n")


def training_diagnostics():
    print("## GRPO learning signal\n")
    print("Eight replies per training image. Only mixed groups have nonzero advantages.")
    print("Hit rate (%) pools rollouts throughout training, not development predictions.\n")
    header = ["Images", "All wrong", "Mixed", "All right"]
    table(["Policy", "Prompt", *header, "Hit rate"], rollout_signals())
    print("Conflicts only, per consecutive 25 batches. All copy is the subset of all-wrong")
    print("groups where every reply matches the false claim. The images change by block.\n")
    table(["Policy", "Through batch", *header, "All copy"], conflicts())
    for name in GRPO:
        skipped = [str(row["step"]) for row in steps(name) if not row["mixed_groups"]]
        print(f"- {name}: no update on batches {', '.join(skipped)}.")
    print("\n## Pilot versus independent restart on the hard mixture\n")
    repeatability()
