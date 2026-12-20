"""Reload each frozen adapter on a shared unmerged backbone, one seed at a time."""

import time
from collections import defaultdict

import torch
from peft import PeftModel

from ..interventions.evaluate import adapter_path, evaluate, unload
from ..model import load
from .panel import families, panel


def attach(model, cfg, policy):
    choice = cfg["adapters"]["clean" if policy == "verify" else policy]
    recipe = choice["recipe"]
    method = recipe["method"]
    step = recipe["steps"] if "checkpoints" in recipe else None
    expected = {"expected": {method: recipe}}
    path = adapter_path(method, choice["run"], step, expected)
    return PeftModel.from_pretrained(model, path).eval()


def verified_replies(model, processor, images, cfg):
    # These inputs have no reuse across policies. Limit the extra GPU cache to one
    # condition at a time, preserving the condition/number-width batching order.
    groups = defaultdict(list)
    for query in panel(cfg, verification=True):
        groups[query.condition].append(query)
    rows = []
    for queries in groups.values():
        rows.extend(evaluate(model, processor, queries, images, {}, cfg))
    return rows


def study(cfg, public=None):
    model, processor = load(cfg)
    records, seconds, cache = {}, {}, {}
    if public is None:
        images = {s.id: s.render() for p in families(cfg) for s in (p.before, p.after)}
    for policy in cfg["policies"]:
        model = attach(model, cfg, policy)
        start = time.monotonic()
        if public is not None:
            rows = public(model, processor, policy == "verify")
        elif policy == "verify":
            rows = verified_replies(model, processor, images, cfg)
        else:
            rows = evaluate(model, processor, panel(cfg), images, cache, cfg)
        seconds[policy] = time.monotonic() - start
        records[policy] = rows
        print(cfg["split"], policy, len(rows), round(seconds[policy], 1), flush=True)
        model = unload(model)
    return records, {
        "config": cfg,
        "seconds": seconds,
        "gpu": torch.cuda.get_device_name(),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
