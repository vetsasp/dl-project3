"""Pair full development runs and intermediate snapshots with the trained recipes."""

from pathlib import Path

from .recipes import config, recipes


def settings(seed, selected, reference, commit):
    spec = config("interventions")
    expected = recipes(seed)
    if set(selected) != set(expected) or len(set(selected.values())) != len(expected):
        raise ValueError("Need one distinct main adapter per intervention")
    for key, run in selected.items():
        if Path(run).name != run or not run.startswith(f"caption-{key}-{seed}-"):
            raise ValueError(f"Bad adapter ID for {key}")
    baseline = {m: reference["models"][m] for m in config("conflict")["models"]}
    return {
        **config("conflict"),
        "model": reference["model"],
        "revision": reference["revision"],
        "max_new_tokens": reference["max_new_tokens"],
        "models": {**baseline, **selected},
        "expected": {
            **{m: reference["expected"][m] for m in baseline if m != "base"},
            **expected,
        },
        "train_seed": seed,
        "split": "dev",
        "curve_families_per_transition": spec["curve_families_per_transition"],
        "commit": commit,
    }


def snapshots(cfg):
    """The last checkpoint always receives the full panel, regardless of curve shape."""
    for name, run in cfg["models"].items():
        recipe = cfg["expected"].get(name, {})
        if "checkpoints" not in recipe:
            yield name, run, None, False
            continue
        for step in recipe["checkpoints"]:
            compact = step != recipe["steps"]
            key = f"{name}-{step}" if compact else name
            yield key, run, step, compact
