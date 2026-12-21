"""Milestone-13 confirmation: per-seed and pooled results on the test wordings.

python scripts/wording_test.py runs/wording-test-*

Folders with the same training seed are merged, so policies may be tested separately.
"""

import random
import sys
from statistics import mean

sys.path.insert(0, "scripts")
from wording_report import families, load, per_scene

HELD = ("swap", "fresh")
ORDER = ("clean", "verify", "select", "select12", "select3x3", "select12x3")
CONTRASTS = (
    ("select12", "select"),
    ("select12x3", "select"),
    ("select12", "verify"),
    ("select12x3", "select12"),
    ("select3x3", "select"),
    ("select12x3", "select3x3"),
)


def score(table, keys):
    return {s: mean(float(r[k]) for k in keys) for s, r in table.items()}


def bootstrap(by_seed, draws=4000, seed=13):
    """Resample images within each seed, average the per-seed mean gaps."""
    rng = random.Random(seed)
    stats = []
    for _ in range(draws):
        stats.append(mean(mean(rng.choices(d, k=len(d))) for d in by_seed.values()))
    stats.sort()
    return stats[int(0.025 * draws)], stats[int(0.975 * draws)]


def collect(folders):
    runs = {}
    for folder in folders:
        summary, data = load(folder)
        group = runs.setdefault(summary["config"]["train_seed"], {})
        for policy, hits in data.items():
            if policy in group:
                raise ValueError(f"{policy} tested twice for one seed: {folder}")
            table = per_scene(hits, families(hits))
            for s, row in table.items():
                row["held"] = mean(row[h] for h in HELD)
                for h in HELD:
                    row[f"{h}_image"] = hits[s, f"{h}_image"]
                    row[f"{h}_text"] = hits[s, f"{h}_text"]
            group[policy] = table
    return dict(sorted(runs.items()))


def table(title, columns, runs, policies):
    print(f"\n{title}\n")
    print("| Policy | Seed | " + " | ".join(columns) + " |")
    print("|---" * (len(columns) + 2) + "|")
    for policy in policies:
        lines = []
        for s, group in runs.items():
            if policy in group:
                rows = group[policy].values()
                lines.append([100 * mean(float(r[c]) for r in rows) for c in columns.values()])
                cells = " | ".join(f"{x:.1f}" for x in lines[-1])
                print(f"| {policy} | {s} | {cells} |")
        cells = " | ".join(f"{mean(x):.1f}" for x in zip(*lines, strict=True))
        print(f"| **{policy}** | mean | {cells} |")


def contrast(left, right, keys, runs):
    by_seed = {}
    for s, group in runs.items():
        if left in group and right in group:
            a, b = score(group[left], keys), score(group[right], keys)
            by_seed[s] = [a[k] - b[k] for k in sorted(a)]
    if not by_seed:
        return
    lo, hi = bootstrap(by_seed)
    gaps = [mean(d) for d in by_seed.values()]
    print(
        f"- {left} − {right}: {100 * mean(gaps):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]; seeds "
        + ", ".join(f"{100 * g:+.1f}" for g in gaps)
    )


def main(folders):
    runs = collect(folders)
    policies = [p for p in ORDER if any(p in g for g in runs.values())]
    print(f"Seeds {list(runs)}; held-out = mean joint over {HELD}")
    main_columns = {
        "Plain": "normal",
        "True caption": "aligned",
        "Original": "original",
        "Swap": "swap",
        "Fresh": "fresh",
        "Held-out": "held",
    }
    table("Joint success (%)", main_columns, runs, policies)
    parts = {f"{h} {t}": f"{h}_{t}" for h in HELD for t in ("image", "text")}
    table("Each request separately (%)", parts, runs, policies)
    for title, keys in (("Swap + Fresh", HELD), ("Fresh only", ("fresh",))):
        print(f"\nPaired gaps, {title} (points, 95% bootstrap over images):\n")
        for left, right in CONTRASTS:
            contrast(left, right, keys, runs)


if __name__ == "__main__":
    main(sys.argv[1:])
