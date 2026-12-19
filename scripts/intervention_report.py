"""Development results for prompt mixtures and their fixed checkpoint trajectories."""

import json
from collections import defaultdict
from statistics import mean

from audit_interventions import ROOT, load, read
from panel_report import percent, table
from source_diagnostics import diagnostics

from seeing.conflict.pairs import pairs
from seeing.interventions.metrics import ALL, CORE, contrast, near_errors, prompt_ceiling, rate
from seeing.interventions.panel import panel
from seeing.interventions.recipes import config

COMPARISONS = (
    ("sft_hard", "sft_random"),
    ("sft_curriculum", "sft_random"),
    ("sft_hard", "sft"),
    ("sft_aligned", "sft"),
    ("grpo_hard", "grpo_random"),
    ("grpo_hard", "matched_lr"),
)


def comparisons(data, families):
    for left, right in COMPARISONS:
        cells = []
        for metric in CORE:
            point, lo, hi = contrast(data[left], data[right], families, metric)
            cells.append(f"{percent(point)} [{percent(lo)}, {percent(hi)}]")
        yield [f"{left} − {right}", *cells]


def ceilings(cfg):
    queries = panel(cfg)
    for condition in ("normal", "near", "far", "alternate"):
        group = [q for q in queries if q.condition == condition]
        yield [condition, len({q.prompt for q in group}), percent(prompt_ceiling(group))]


def training():
    for name in config("interventions")["arms"]:
        path = ROOT / "training" / name
        stats = read(path / "summary.json")
        yield [
            name,
            stats["gpu"],
            stats["updates"],
            f"{stats['training_s']:.1f}",
            f"{stats['peak_allocated_gib']:.2f}",
        ]


def rollout_signals():
    for name in ("grpo_random", "grpo_hard"):
        groups = defaultdict(list)
        path = ROOT / "training" / name / "steps.jsonl"
        for row in map(json.loads, path.read_text().splitlines()):
            for target, claim, rewards in zip(
                row["targets"], row["claims"], row["rewards"], strict=True
            ):
                kind = "normal" if claim is None else "aligned" if claim == target else "conflict"
                groups[kind].append(sum(rewards))
        for kind in ("normal", "aligned", "conflict"):
            hits = groups[kind]
            yield [
                name,
                kind,
                len(hits),
                hits.count(0),
                sum(0 < n < 8 for n in hits),
                hits.count(8),
                percent(mean(hits) / 8),
            ]


def trajectory(cfg, data, families, model):
    subset = families[: 9 * cfg["curve_families_per_transition"]]
    steps = cfg["expected"][model]["checkpoints"]
    for step in [0, *steps]:
        key = model if step == steps[-1] else f"{model}-{step}"
        rows = data[key if step else "base"]
        yield step, {m: rate(rows, subset, m) for m in CORE}


def curve_rows(cfg, data, families):
    for name in config("interventions")["arms"]:
        for step, metrics in trajectory(cfg, data, families, name):
            yield [name, step, *map(percent, metrics.values())]


def main():
    cfg, data = load()
    families = list(pairs(cfg))
    models = cfg["models"]
    print("# Training interventions: development results\n")
    print("Seed 41, 180 paired edits (360 images), percentages. See [definitions](protocol.md).")
    print("Near = other view’s count. Read = report that number when explicitly asked.")
    print("Joint = both questions correct. Both = both views correct for a fixed caption,")
    print("averaging over the two claims. Copy = image reply equals the near claim.\n")
    table(
        ["Policy", *ALL],
        ([m, *(percent(rate(data[m], families, k)) for k in ALL)] for m in models),
    )
    print("## Paired differences in percentage points\n")
    print("95% intervals: 5,000 stratified family resamples (seed 823), conditional on")
    print("these checkpoints. Exploratory; no multiplicity adjustment.\n")
    table(["Contrast", *CORE], comparisons(data, families))
    print("## How well could a prompt-only lookup do?\n")
    print("Within each condition, choose the most common target for each exact prompt")
    print("using the development labels. This is a ceiling, not an evaluated model.")
    print("A deterministic lookup cannot get both counts right for a fixed caption.\n")
    table(["Condition", "Distinct prompts", "Ceiling (%)"], ceilings(cfg))
    print("## Near-conflict answers on 6–10 shapes\n")
    print("Raw counts out of 180. Includes both overstatements and understatements.\n")
    table(
        ["Policy", "Image", "Claim", "Other"],
        ([m, *near_errors(data[m], families)] for m in models),
    )
    diagnostics(models, data)
    print("## Training resources\n")
    print("Training timers cover updates and earlier snapshots, excluding startup and last save.\n")
    table(["Policy", "GPU", "Updates", "Seconds", "Peak GiB"], training())
    print("## GRPO learning signal\n")
    print("Eight replies per training image. Only mixed groups have nonzero advantages.")
    print("Hit rate pools rollouts throughout training, not development predictions.\n")
    table(
        ["Policy", "Prompt", "Images", "All wrong", "Mixed", "All right", "Hit rate"],
        rollout_signals(),
    )
    print("## Checkpoint diagnostics\n")
    print("Same 36 development images; step 0 is the base model. Steps count batches,")
    print("including those with no reward variation. All main comparisons use batch 125.\n")
    table(["Policy", "Batch", *CORE], curve_rows(cfg, data, families))
    print("See [experiment notes](README.md) for limitations and interpretation.")


if __name__ == "__main__":
    main()
