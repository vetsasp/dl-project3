"""Summarize a wording panel: guards, joint success per wording, and paired gaps vs Select.

python scripts/wording_report.py runs/wording-dev-<commit>-<time>
"""

import json
import random
import sys
from pathlib import Path
from statistics import mean

PAIRS = {"original": ("near", "read"), "swap": ("swap_image", "swap_text")}


def load(folder):
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text())
    data = {}
    for policy in summary["config"]["policies"]:
        rows = [json.loads(x) for x in (folder / f"{policy}.jsonl").read_text().splitlines()]
        data[policy] = {(r["id"], r["condition"]): r["prediction"] == r["target"] for r in rows}
    return summary, data


def families(hits):
    names = dict(PAIRS)
    for _, condition in hits:
        if condition.endswith("_image") and not condition.startswith("swap"):
            stem = condition.removesuffix("_image")
            names[stem] = (f"{stem}_image", f"{stem}_text")
    return names


def joint(hits, scene, pair):
    return hits[scene, pair[0]] and hits[scene, pair[1]]


def per_scene(hits, names):
    scenes = sorted({s for s, c in hits if c == "near"})
    held = [n for n in names if n != "original"]
    table = {}
    for s in scenes:
        row = {n: joint(hits, s, p) for n, p in names.items()}
        row["held_out"] = mean(row[n] for n in held)
        row["normal"] = hits[s, "normal"]
        row["aligned"] = hits[s, "aligned"]
        table[s] = row
    return table


def interval(left, right, keys, draws=2000, seed=13):
    rng = random.Random(seed)
    diffs = [left[k] - right[k] for k in keys]
    boots = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(draws))
    return mean(diffs), boots[int(0.025 * draws)], boots[int(0.975 * draws)]


def main(folder, reference="select"):
    summary, data = load(folder)
    names = families(next(iter(data.values())))
    tables = {p: per_scene(h, names) for p, h in data.items()}
    cols = ["normal", "aligned", *names, "held_out"]
    print(
        f"{summary['config']['split']} · {summary['gpu']} · images per policy: "
        f"{len(next(iter(tables.values())))}\n"
    )
    print("| Policy | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for policy, table in tables.items():
        cells = [f"{100 * mean(float(r[c]) for r in table.values()):.1f}" for c in cols]
        print(f"| {policy} | " + " | ".join(cells) + " |")
    if reference in tables:
        print(f"\nPaired gap vs {reference} (points, 95% bootstrap over images):\n")
        ref = tables[reference]
        for policy, table in tables.items():
            if policy == reference:
                continue
            out = []
            for c in ("original", "held_out", "normal"):
                d, lo, hi = interval(
                    {s: float(r[c]) for s, r in table.items()},
                    {s: float(r[c]) for s, r in ref.items()},
                    sorted(table),
                )
                out.append(f"{c} {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
            print(f"- {policy}: " + "; ".join(out))


if __name__ == "__main__":
    main(*sys.argv[1:])
