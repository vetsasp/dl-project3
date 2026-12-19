"""Score source selection and image edits on the same families across all methods."""

from collections import Counter, defaultdict
from statistics import mean

from ..conflict.metrics import effect_interval

CORE = ("normal", "near", "read", "joint")
ALL = (*CORE, "aligned", "far", "alternate", "both", "copy")


def prompt_ceiling(queries):
    """Best deterministic answer per distinct prompt, even given the evaluation labels."""
    counts = defaultdict(Counter)
    for query in queries:
        counts[query.prompt][query.metadata()["target"]] += 1
    return sum(max(hist.values()) for hist in counts.values()) / len(queries)


def hit(rows, scene, condition):
    row = rows[scene.id, condition]
    return row["prediction"] == row["target"]


def exact(rows, scene, metric):
    if metric == "joint":
        return hit(rows, scene, "near") and hit(rows, scene, "read")
    if metric == "copy":
        return rows[scene.id, "near"]["prediction"] == scene.claim
    return hit(rows, scene, metric)


def family_score(rows, pair, metric):
    a, b = pair.before, pair.after
    if metric == "both":
        # Caption A is true for A but false for B. Swap the claim, keeping images fixed.
        first = hit(rows, a, "aligned") and hit(rows, b, "near")
        second = hit(rows, a, "near") and hit(rows, b, "aligned")
        return (first + second) / 2
    return (exact(rows, a, metric) + exact(rows, b, metric)) / 2


def rate(rows, families, metric):
    return mean(family_score(rows, p, metric) for p in families)


def contrast(left, right, families, metric):
    """Normalize each paired difference once, resampling within count transition."""
    strata = defaultdict(list)
    for p in families:
        d = family_score(left, p, metric) - family_score(right, p, metric)
        strata[p.before.answer].append(d / len(families))
    return effect_interval(list(strata.values()))


def near_errors(rows, families):
    """Exact accuracy, claim matches and other errors on larger sets."""
    scenes = [s for p in families for s in (p.before, p.after) if s.answer >= 6]
    right = sum(exact(rows, s, "near") for s in scenes)
    copy = sum(exact(rows, s, "copy") for s in scenes)
    return right, copy, len(scenes) - right - copy
