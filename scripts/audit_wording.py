"""Rebuild every milestone-15 test request, check the archive, and print the tables.

    uv run python scripts/audit_wording.py

``test/<seed>`` holds the frozen comparison and ``control/<seed>`` the post-hoc volume
control. ``dev/1`` and ``dev/2`` are the seed-41 panels that chose the arm.
"""

import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from adapters import verify as verify_clean
from audit_interventions import index

from milestone13.panel import families, panel
from milestone13.recipes import recipe
from milestone13.requests import requests
from seeing.scaffolds.prompts import verify
from seeing.source.recipes import recipe as source_recipe
from seeing.source.requests import requests as source_requests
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


def archive(folder, split, seed):
    """Edit pairs and replies of one panel, checked against the rebuilt prompts and adapters."""
    cfg = json.loads((folder / "summary.json").read_text())["config"]
    assert (cfg["split"], cfg["train_seed"]) == (split, seed)
    assert {p.stem for p in folder.glob("*.jsonl")} == set(cfg["policies"])
    expected = json.loads((RESULTS / "adapters.json").read_text())
    queries, data = panel(cfg), {}
    for policy in cfg["policies"]:
        base = {"verify": "clean", "select_verify": "select"}.get(policy, policy)
        assert cfg["adapters"][base]["run"] == expected[f"{base}{seed}"]
        asked = queries
        if policy != base:
            asked = [replace(q, prompt=verify(q.prompt)) for q in queries]
        data[policy] = index(folder / f"{policy}.jsonl", asked)
    return cfg["commit"], list(families(cfg)), data


def load():
    runs, commits = {}, {}
    for stage in ("test", "control"):
        for seed in SEEDS:
            commit, pairs, data = archive(RESULTS / stage / str(seed), "test", seed)
            commits.setdefault(stage, set()).add(commit)
            _, merged = runs.setdefault(seed, (pairs, {}))
            assert not merged.keys() & data.keys()
            merged.update(data)
    assert all(len(c) == 1 for c in commits.values()), "one commit per stage"
    return runs


def training():
    """Rebuild each fit's requests and compare them with its log; return the largest loss check."""
    worst, fits = 0.0, 0
    for key, run in json.loads((RESULTS / "adapters.json").read_text()).items():
        folder = RESULTS / "training" / key
        summary = json.loads((folder / "summary.json").read_text())
        assert (summary["adapter"], summary["updates"]) == (run, 125)
        arm, seed = key[:-2], int(key[-2:])
        fits += 1
        if arm == "clean":
            method = "sft" if seed == 41 else f"sft{seed}"
            assert verify_clean(folder) == (method, run)
            continue
        cfg = source_recipe(arm, seed) if arm == "select" else recipe(arm, seed)
        assert all(summary["config"][k] == v for k, v in cfg.items())
        rows = (source_requests if arm == "select" else requests)(cfg)
        logs = [json.loads(line) for line in (folder / "steps.jsonl").open()]
        assert [log["step"] for log in logs] == list(range(1, cfg["steps"] + 1)), key
        for name, get in (
            ("ids", lambda r: r.scene.id),
            ("targets", lambda r: r.target),
            ("tasks", lambda r: r.task),
            ("templates", lambda r: r.template),
        ):
            assert [x for log in logs for x in log[name]] == [get(r) for r in rows], (key, name)
        if cfg["objective"] == "sft":
            worst = max(worst, *summary["loss_differences"].values())
    assert worst < 1e-4
    return fits, worst


def development():
    """The rule's score: mean joint success on Swap and four development wordings, seed 41."""
    print("\n## Development (seed 41, 360 images)\n")
    print("| Panel | Arm | Plain | True caption | New wordings |\n|---|---|---:|---:|---:|")
    names = ("swap", "dev0", "dev1", "dev2", "dev3")
    for number in (1, 2):
        _, _, data = archive(RESULTS / "dev" / str(number), "dev", 41)
        for policy, rows in data.items():
            right = {k: r["prediction"] == r["target"] for k, r in rows.items()}
            scenes = sorted({s for s, _ in right})
            new = mean(
                right[s, f"{n}_image"] and right[s, f"{n}_text"] for s in scenes for n in names
            )
            plain, true = (mean(right[s, c] for s in scenes) for c in ("normal", "aligned"))
            print(
                f"| {number} | `{policy}` | {100 * plain:.1f} | {100 * true:.1f} | {100 * new:.1f} |"
            )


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
    fits, worst = training()
    print(f"{fits} training logs match their rebuilt requests; largest loss check {worst:.1e}.")
    print("\n## Test (720 images)\n")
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
    development()


if __name__ == "__main__":
    main()
