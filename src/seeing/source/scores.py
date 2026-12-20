"""Paired scores: average repeated fits before resampling the same edit families."""

from collections import defaultdict
from statistics import mean

from ..conflict.metrics import effect_interval
from ..interventions.metrics import family_score, hit
from ..scaffolds.prompts import route
from .panel import FRESH, REPHRASED, STANDARD

ORIGINAL = ("normal", "near", "read", "joint", "aligned", "both")
UNSEEN = ("swap_image", "swap_text", "swap_joint", "all_four")
HELD_OUT = (*FRESH, "fresh_joint", "all_six")
COMPOUND = {
    "swap_joint": REPHRASED,
    "all_four": ("near", "read", *REPHRASED),
    "fresh_joint": FRESH,
    "all_six": ("near", "read", *REPHRASED, *FRESH),
}


def routing(queries, clean):
    """Only route the two original question templates; the rule cannot parse new ones."""
    queries = [q for q in queries if q.condition in STANDARD]
    lookup = {(q.scene.id, q.prompt): clean[q.scene.id, q.condition] for q in queries}
    rows = {}
    for q in queries:
        original = lookup[q.scene.id, route(q.prompt)]
        rows[q.scene.id, q.condition] = {
            **q.metadata(),
            "prediction": original["prediction"],
            "raw": original["raw"],
        }
    return rows


def score(rows, pair, key):
    if key in COMPOUND:
        return mean(
            all(hit(rows, s, condition) for condition in COMPOUND[key])
            for s in (pair.before, pair.after)
        )
    return family_score(rows, pair, key)


def per_family(rows, pairs, metric):
    return [score(rows, p, metric) for p in pairs]


def paired_delta(pairs, left, right):
    """Left/right: lists of matched seed-specific vectors in family order."""
    strata = defaultdict(list)
    differences = [
        [x - y for x, y in zip(a, b, strict=True)] for a, b in zip(left, right, strict=True)
    ]
    for pair, ds in zip(pairs, zip(*differences, strict=True), strict=True):
        strata[pair.before.answer].append(mean(ds) / len(pairs))
    return effect_interval(list(strata.values()))
