"""Reuse the paired source questions with matched prompt and decoding controls."""

from dataclasses import replace

from ..interventions.panel import panel
from ..interventions.recipes import config
from .prompts import route, verify

METHODS = ("greedy", "verify", "vcd", "relaxed")


def settings(reference, split, source):
    if split not in ("smoke", "dev"):
        raise ValueError("Only smoke and development are open")
    spec = config("scaffolds")
    names = spec.pop("policies")
    common = ("model", "revision", "max_new_tokens", "train_seed", "seed", "pairs_per_transition")
    return {
        **{k: reference[k] for k in common},
        **spec,
        "split": split,
        "batch_size": reference["batch_size"],
        "models": {name: reference["models"][name] for name in names},
        "expected": {m: reference["expected"][m] for m in names if m != "base"},
        "commit": source,
    }


def prompts(cfg, method):
    if method not in METHODS:
        raise ValueError(method)
    queries = panel(cfg)
    if method == "verify":
        return [replace(q, prompt=verify(q.prompt)) for q in queries]
    return queries


def routed(cfg, greedy):
    """Reuse only exact model inputs after a text-only transformation."""
    queries = prompts(cfg, "greedy")
    index = {(q.scene.id, q.prompt): greedy[q.scene.id, q.condition] for q in queries}
    rows = {}
    for q in queries:
        source = index[q.scene.id, route(q.prompt)]
        rows[q.scene.id, q.condition] = {
            **q.metadata(),
            "prediction": source["prediction"],
            "raw": source["raw"],
        }
    return rows
