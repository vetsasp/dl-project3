"""Post hoc: where Select fails on fresh wordings, by true object count. Saved replies only.

python scripts/failure_by_count.py > results/milestone-16/tables.md

Each test image has one caption, one object off. A reply is correct when prediction ==
target. In fresh_text the target is the caption's number, so the true count comes from the
same image's "normal" row. Intervals average the three seeds per image, then resample edit
pairs (-a and -b together) within count transitions, as in src/seeing/source/scores.py.
"""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from seeing.conflict.metrics import effect_interval

SEEDS = (41, 42, 43)
MODELS = {
    "Select (M11)": "results/milestone-11/test/{seed}/select.jsonl",
    "Select (M15)": "results/milestone-15/test/{seed}/select.jsonl",
    "Select-12 3x (M15)": "results/milestone-15/test/{seed}/select12x3.jsonl",
}
CONDITIONS = {"fresh_text": "Read caption", "fresh_image": "Count image"}
BINS = {"1-3": range(1, 4), "4-6": range(4, 7), "7-10": range(7, 11)}
CLAIMS = range(2, 10)  # claimed numbers that occur both one above and one below the truth


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    return {(r["id"], r["condition"]): r for r in rows}


def truth(rows):
    return {i: r["target"] for (i, c), r in rows.items() if c == "normal"}


def hits(rows, condition, counts):
    out = {}
    for i, n in counts.items():
        row = rows[i, condition]
        if condition == "fresh_image" and row["target"] != n:
            raise ValueError(f"{i}: fresh_image target differs from the normal row")
        out[i] = row["prediction"] == row["target"]
    return out


def pairs(counts):
    """(transition, a, b) for each edit; b adds one object to a."""
    out = []
    for key in sorted({i.removesuffix("-a").removesuffix("-b") for i in counts}):
        a, b = key + "-a", key + "-b"
        if counts[b] != counts[a] + 1:
            raise ValueError(f"{key}: views are not one object apart")
        out.append((counts[a], a, b))
    return out


def groups(counts):
    """Image sets. Resampling within transitions keeps every set's size fixed."""
    out = {name: {i for i, n in counts.items() if n in r} for name, r in BINS.items()}
    out["overall"] = set(counts)
    # Within a pair, the caption for a is b's count and vice versa.
    out["claim above"] = {i for i, n in counts.items() if i.endswith("-a") and n + 1 in CLAIMS}
    out["claim below"] = {i for i, n in counts.items() if i.endswith("-b") and n - 1 in CLAIMS}
    return out


def strata(values, edits, weights):
    """Per-pair contributions that sum to the statistic; weights map image -> coefficient."""
    out = defaultdict(list)
    for transition, a, b in edits:
        out[transition].append(sum(values[i] * weights.get(i, 0) for i in (a, b)))
    return list(out.values())


def share(members):
    return {i: 1 / len(members) for i in members}


def difference(left, right):
    return {**share(left), **{i: -w for i, w in share(right).items()}}


def statistics(sets):
    out = {name: share(members) for name, members in sets.items()}
    out["above minus below"] = difference(sets["claim above"], sets["claim below"])
    return out


def per_claim(values, counts):
    table = {}
    for k in CLAIMS:
        above = [values[i] for i, n in counts.items() if i.endswith("-a") and n + 1 == k]
        below = [values[i] for i, n in counts.items() if i.endswith("-b") and n - 1 == k]
        table[k] = mean(above), mean(below)
    return table


def analyse(model):
    seeds = {s: load(MODELS[model].format(seed=s)) for s in SEEDS}
    counts = truth(seeds[SEEDS[0]])
    if any(truth(rows) != counts for rows in seeds.values()):
        raise ValueError(f"{model}: seeds disagree on the true counts")
    edits = pairs(counts)
    stats = statistics(groups(counts))
    out = {}
    for condition in CONDITIONS:
        per_seed = {s: hits(rows, condition, counts) for s, rows in seeds.items()}
        averaged = {i: mean(per_seed[s][i] for s in SEEDS) for i in counts}
        out[condition] = {
            "seeds": {
                s: {k: sum(h[i] * w for i, w in weights.items()) for k, weights in stats.items()}
                for s, h in per_seed.items()
            },
            "mean": {k: effect_interval(strata(averaged, edits, w)) for k, w in stats.items()},
            "claims": per_claim(averaged, counts),
        }
    return out, groups(counts)


def pct(x):
    return f"{100 * x:.1f}"


def cell(estimate):
    point, low, high = estimate
    return f"{pct(point)} [{pct(low)}, {pct(high)}]"


def points(estimate):
    point, low, high = estimate
    return f"{100 * point:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"


def report(results, sets):
    cols = [*BINS, "overall"]
    sizes = ", ".join(f"{k}: {len(sets[k])}" for k in cols)
    print("# Milestone 16: failures by object count (post hoc)\n")
    print("Generated by `scripts/failure_by_count.py` from saved test replies, seeds 41-43.")
    print(f"Images per set: {sizes}. Percent correct; 95% intervals resample edit pairs")
    print("within count transitions after averaging seeds (5,000 draws, seed 823).\n")
    for condition, label in CONDITIONS.items():
        print(f"## {label} (`{condition}`), by true count\n")
        print("| Model | " + " | ".join(cols) + " |")
        print("|---" + "|---:" * len(cols) + "|")
        for model, res in results.items():
            r = res[condition]["mean"]
            print(f"| {model} | " + " | ".join(cell(r[c]) for c in cols) + " |")
        print("\nPer seed:\n")
        print("| Model | Seed | " + " | ".join(cols) + " |")
        print("|---|---:" + "|---:" * len(cols) + "|")
        for model, res in results.items():
            for seed, r in res[condition]["seeds"].items():
                print(f"| {model} | {seed} | " + " | ".join(pct(r[c]) for c in cols) + " |")
        print()
    above, below = len(sets["claim above"]), len(sets["claim below"])
    print("## Same claimed number, true count one below or one above\n")
    print("Claims 2-9. *Claim above*: the caption says one more than the image shows")
    print(f"({above} images, true counts 1-8). *Claim below*: one fewer ({below} images,")
    print("true counts 3-10). At a fixed claim the two sets differ by two objects, so")
    print("count and claim direction cannot be separated.\n")
    print("| Model | Request | Claim above | Claim below | Above minus below (points) |")
    print("|---|---|---:|---:|---:|")
    for model, res in results.items():
        for condition, label in CONDITIONS.items():
            r = res[condition]["mean"]
            print(
                f"| {model} | {label} | {cell(r['claim above'])} | {cell(r['claim below'])} "
                f"| {points(r['above minus below'])} |"
            )
    print("\nPer claimed number (seed average, above / below):\n")
    print("| Model | Request | " + " | ".join(str(k) for k in CLAIMS) + " |")
    print("|---|---" + "|---:" * len(CLAIMS) + "|")
    for model, res in results.items():
        for condition, label in CONDITIONS.items():
            claims = res[condition]["claims"]
            cells = [f"{pct(a)} / {pct(b)}" for a, b in claims.values()]
            print(f"| {model} | {label} | " + " | ".join(cells) + " |")


def main():
    results, sets = {}, None
    for model in MODELS:
        results[model], sets = analyse(model)
    report(results, sets)


if __name__ == "__main__":
    main()
