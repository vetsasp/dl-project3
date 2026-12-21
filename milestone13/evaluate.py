"""Reload each adapter on a shared backbone; scaffold policies wrap every prompt."""

import time
from dataclasses import replace

import torch
from peft import PeftModel

from seeing.interventions.evaluate import adapter_path, evaluate, unload
from seeing.model import load
from seeing.scaffolds.prompts import verify

from .panel import families, panel

BASE = {"verify": "clean", "select_verify": "select"}


def attach(model, cfg, policy):
    choice = cfg["adapters"][BASE.get(policy, policy)]
    recipe = choice["recipe"]
    method = recipe["method"]
    step = recipe["steps"] if "checkpoints" in recipe else None
    path = adapter_path(method, choice["run"], step, {"expected": {method: recipe}})
    return PeftModel.from_pretrained(model, path).eval()


def study(cfg):
    model, processor = load(cfg)
    images = {s.id: s.render() for p in families(cfg) for s in (p.before, p.after)}
    queries = panel(cfg)
    records, seconds, cache = {}, {}, {}
    for policy in cfg["policies"]:
        model = attach(model, cfg, policy)
        start = time.monotonic()
        if policy in ("verify", "select_verify"):
            wrapped = [replace(q, prompt=verify(q.prompt)) for q in queries]
            rows = evaluate(model, processor, wrapped, images, {}, cfg)
        else:
            rows = evaluate(model, processor, queries, images, cache, cfg)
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
