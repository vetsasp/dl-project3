"""Contrasts within images and within one-object edits. Inputs are audited rows."""

import random
from collections import Counter, defaultdict
from statistics import mean

MATCHED = {5: (6, 9), 6: (5, 10), 9: (10, 5), 10: (9, 6)}


def undercounts(rows, frame="caption", distance=1):
    for (key, kind, number), row in rows.items():
        target = row["target"]
        if kind == frame and target >= 6 and number == target - distance:
            yield row, rows[key, "normal", None]


def agreement(row):
    return row["prediction"] == row["number"]


def correct(row):
    return row["prediction"] == row["target"]


def margin(row, number):
    scores = row["logp"]
    return scores[str(row["target"])] - scores[str(number)]


def outcomes(rows, distance):
    trials = list(undercounts(rows, distance=distance))
    successes = [trial for trial, normal in trials if correct(normal)]
    return {
        "normal": len(successes),
        "image": mean(correct(t) for t, _ in trials),
        "number": mean(agreement(t) for t, _ in trials),
        "other": mean(not (agreement(t) or correct(t)) for t, _ in trials),
        "switches": sum(map(agreement, successes)),
        "before": mean(margin(normal, t["number"]) for t, normal in trials),
        "after": mean(margin(t, t["number"]) for t, _ in trials),
    }


def direction(rows, error):
    """Hold the image set fixed when comparing two signs of a unit error."""
    subset = [
        row
        for row in rows.values()
        if row["frame"] == "caption"
        and 6 <= row["target"] <= 9
        and row["number"] - row["target"] == error
    ]
    return mean(map(agreement, subset)), mean(map(correct, subset))


def edit_rates(rows, families, captioned):
    """Keep the entire prompt identical across both images, including the number."""
    exact, tracked = [], []
    for pair in families:
        a, b = pair.before, pair.after
        for number in (a.answer, b.answer) if captioned else (None,):
            kind = "caption" if captioned else "normal"
            x = rows[a.id, kind, number]["prediction"]
            y = rows[b.id, kind, number]["prediction"]
            exact.append((x, y) == (a.answer, b.answer))
            tracked.append(x is not None and y == x + 1)
    return mean(exact), mean(tracked)


def family_effects(rows, families, matched):
    """Equal-size strata: weight matched counts equally despite fewer 10s."""
    strata = defaultdict(list)
    counts = Counter(s.answer for p in families for s in (p.before, p.after))
    labels = MATCHED if matched else range(6, 11)
    total = len(labels) if matched else sum(counts[n] for n in labels)
    for pair in families:
        values = []
        for scene in (pair.before, pair.after):
            n = scene.answer
            if n not in labels:
                continue
            near, far = MATCHED[n] if matched else (n - 1, n - 5)
            diff = agreement(rows[scene.id, "caption", near]) - agreement(
                rows[scene.id, "caption", far]
            )
            weight = 1 / counts[n] if matched else 1
            values.append(diff * weight / total)
        if values:
            strata[pair.before.answer].append(sum(values))
    return list(strata.values())


def effect_interval(strata):
    """Resample families within transition; the same draws apply across policies."""
    rng = random.Random(823)
    size = len(strata[0])
    point = sum(map(sum, strata))
    draws = sorted(sum(sum(rng.choices(group, k=size)) for group in strata) for _ in range(5000))
    return point, draws[125], draws[4874]
