"""Rebuild every milestone-15 test request, check the archive, and print the tables.

    uv run python scripts/audit_wording.py

``test/<seed>`` holds the frozen comparison. ``control/<seed>`` holds the post-hoc volume
control and may be absent while it is running.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from audit_interventions import index

from milestone13.panel import families, panel
from seeing.scaffolds.prompts import verify
from seeing.source.scores import paired_delta, per_family, score

RESULTS = ROOT / "results/milestone-15"
SEEDS = (41, 42, 43)
POLICIES = {
    "clean": "Clean SFT",
    "verify": "Clean + verify",
    "select": "Select",
    "select12": "Select-12",
    "select3x3": "Select, 3x",
    "select12x3": "Select-12, 3x",
}
COLUMNS = {
    "normal": "Plain",
    "aligned": "Aligned",
    "joint": "Original joint",
    "swap_joint": "Swap joint",
    "fresh_joint": "Fresh joint",
    "held": "Held-out",
}
PARTS = ("swap_image", "swap_text", "fresh_image", "fresh_text")
CONTRASTS = (
    ("select12", "select"),
    ("select12", "verify"),
    ("select12x3", "select"),
    ("select12x3", "select12"),
    ("select3x3", "select"),
    ("select12x3", "select3x3"),
)


def load():
    """Per seed, the edit pairs and each policy's replies, checked against the prompts."""
    runs, commits = {}, {}
    for stage in ("test", "control"):
        for seed in SEEDS:
            folder = RESULTS / stage / str(seed)
            if not folder.exists():
                continue
            cfg = json.loads((folder / "summary.json").read_text())["config"]
            assert (cfg["split"], cfg["train_seed"]) == ("test", seed)
            commits.setdefault(stage, set()).add(cfg["commit"])
            queries = panel(cfg)
            _, data = runs.setdefault(seed, (list(families(cfg)), {}))
            assert {p.stem for p in folder.glob("*.jsonl")} == set(cfg["policies"])
            for policy in cfg["policies"]:
                assert policy not in data
                asked = queries
                if policy == "verify":
                    asked = [replace(q, prompt=verify(q.prompt)) for q in queries]
                data[policy] = index(folder / f"{policy}.jsonl", asked)
    assert all(len(c) == 1 for c in commits.values()), "one commit per stage"
    return runs


def vector(rows, pairs, key):
    if key == "held":
        return [mean((score(rows, p, "swap_joint"), score(rows, p, "fresh_joint"))) for p in pairs]
    return per_family(rows, pairs, key)


def value(runs, policy, key, seeds=SEEDS):
    """One score per seed, or None until every requested seed is archived."""
    if not all(s in runs and policy in runs[s][1] for s in seeds):
        return None
    return [mean(vector(runs[s][1][policy], runs[s][0], key)) for s in seeds]


def gap(runs, left, right, key):
    seeds = [s for s in SEEDS if s in runs and {left, right} <= set(runs[s][1])]
    if not seeds:
        return None
    sides = [[vector(runs[s][1][p], runs[s][0], key) for s in seeds] for p in (left, right)]
    each = [mean(a) - mean(b) for a, b in zip(*sides, strict=True)]
    return seeds, each, paired_delta(runs[seeds[0]][0], *sides)


def table(runs, columns):
    print("| Policy | " + " | ".join(columns.values()) + " |")
    print("|---" + "|---:" * len(columns) + "|")
    for policy, name in POLICIES.items():
        cells = []
        for key in columns:
            found = value(runs, policy, key)
            cells.append(
                "pending"
                if found is None
                else f"{100 * mean(found):.1f} ({', '.join(f'{100 * x:.1f}' for x in found)})"
            )
        print(f"| {name} | " + " | ".join(cells) + " |")


def main():
    runs = load()
    replies = sum(len(rows) for _, data in runs.values() for rows in data.values())
    bad = sum(
        r["prediction"] is None
        for _, data in runs.values()
        for rows in data.values()
        for r in rows.values()
    )
    print(f"# Milestone 15 test tables\n\n{replies:,} replies, {bad} unparsed.")
    print("Accuracy in percent: mean over seeds, then seeds 41, 42, 43.\n")
    table(runs, COLUMNS)
    print("\nEach held-out request on its own.\n")
    table(runs, {k: k.replace("_", " ") for k in PARTS})
    print("\nPaired differences in points. Intervals resample edit pairs within transitions")
    print("after averaging seeds, as in milestone 11. Only the first row had a decision rule.\n")
    print("| Contrast | Wording | Difference | 95% interval | By seed |\n|---|---|---:|---|---|")
    for left, right in CONTRASTS:
        for key in ("held", "fresh_joint"):
            found = gap(runs, left, right, key)
            if found is None:
                continue
            seeds, each, (d, lo, hi) = found
            by = ", ".join(f"{s}: {100 * x:+.1f}" for s, x in zip(seeds, each, strict=True))
            print(
                f"| {POLICIES[left]} − {POLICIES[right]} | {COLUMNS[key]} | {100 * d:+.1f} "
                f"| [{100 * lo:+.1f}, {100 * hi:+.1f}] | {by} |"
            )


if __name__ == "__main__":
    main()
