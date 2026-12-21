"""Milestone-13 confirmation: per-seed and pooled gaps on held-out test wordings.

python scripts/wording_test.py runs/wording-test-A runs/wording-test-B runs/wording-test-C
"""

import random
import sys
from statistics import mean

sys.path.insert(0, "scripts")
from wording_report import families, load, per_scene

HELD = ("swap", "fresh")
ARMS = ("select12", "select12x3", "verify", "clean")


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


def main(folders):
    runs = {}
    for folder in folders:
        summary, data = load(folder)
        names = families(next(iter(data.values())))
        held = [h for h in HELD if h in names]
        tables = {p: per_scene(h, names) for p, h in data.items()}
        runs[summary["config"]["train_seed"]] = (held, tables)
    seeds = sorted(runs)
    print(f"Seeds {seeds}; held-out families {runs[seeds[0]][0]}\n")
    print("| Policy | Seed | Plain | True caption | Original | Held-out (Swap+Fresh) |")
    print("|---|---|---|---|---|---|")
    for policy in ("select", *ARMS):
        for s in seeds:
            held, tables = runs[s]
            if policy not in tables:
                continue
            t = tables[policy]
            cells = [
                mean(float(r[c]) for r in t.values()) for c in ("normal", "aligned", "original")
            ]
            cells.append(mean(score(t, held).values()))
            print(f"| {policy} | {s} | " + " | ".join(f"{100 * c:.1f}" for c in cells) + " |")
    for arm in ARMS[:2]:
        print(f"\n{arm} − select on held-out joint (points):")
        by_seed = {}
        for s in seeds:
            held, tables = runs[s]
            if arm not in tables:
                continue
            a, b = score(tables[arm], held), score(tables["select"], held)
            by_seed[s] = [a[k] - b[k] for k in sorted(a)]
            print(f"  seed {s}: {100 * mean(by_seed[s]):+.1f}")
        if by_seed:
            lo, hi = bootstrap(by_seed)
            pooled = mean(mean(d) for d in by_seed.values())
            ahead = all(mean(d) > 0 for d in by_seed.values())
            print(
                f"  pooled {100 * pooled:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]; "
                f"ahead on every seed: {ahead}"
            )


if __name__ == "__main__":
    sys.path.insert(0, "scripts")
    main(sys.argv[1:])
