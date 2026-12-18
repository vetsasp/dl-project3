"""Decompose answer preferences into initial margins and changes after a claim."""

from collections import defaultdict
from statistics import mean

from panel_report import table

from seeing.conflict.metrics import effect_interval, margin, undercounts


def shifts(rows, distance):
    """Positive means the caption moved log odds towards its own number."""
    return {
        trial["id"]: margin(normal, trial["number"]) - margin(trial, trial["number"])
        for trial, normal in undercounts(rows, distance=distance)
    }


def paired_shifts(rows, pairs):
    near, far = (shifts(rows, d) for d in (1, 5))
    assert near.keys() == far.keys()
    strata = defaultdict(list)
    for pair in pairs:
        ids = [s.id for s in (pair.before, pair.after) if s.id in near]
        if ids:
            delta = sum(near[key] - far[key] for key in ids)
            strata[pair.before.answer].append(delta / len(near))
    diff, lo, hi = effect_interval(list(strata.values()))
    moved = sum(x > 0 for d in (near, far) for x in d.values())
    return [
        f"{mean(near.values()):.2f}",
        f"{mean(far.values()):.2f}",
        f"{diff:.2f} [{lo:.2f}, {hi:.2f}]",
        f"{moved}/{len(near) + len(far)}",
    ]


def margin_table(data, pairs):
    print("## How much did the claim move the scores?\n")
    print("Initial margin minus captioned margin, in nats. Positive means a shift")
    print("toward the claim relative to truth. Exploratory paired intervals as above.")
    print("A large shift need not change the greedy answer if the initial margin is large.\n")
    table(
        ["Policy", "Shift: −1", "Shift: −5", "Near minus far", "Moved toward claim"],
        ([name, *paired_shifts(rows, pairs)] for name, rows in data.items()),
    )
