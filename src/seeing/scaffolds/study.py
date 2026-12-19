"""Compare verification and visual contrast on identical image families."""

import time

import torch
from peft import PeftModel

from ..conflict.inference import inputs_for
from ..conflict.pairs import pairs
from ..evaluation import parse
from ..interventions.evaluate import adapter_path, batches, unload
from ..model import generate, load
from .contrast import contrastive
from .design import METHODS, prompts
from .distort import pair_seeds, retention


def decode(model, processor, inputs, seeds, power, cfg, method):
    if method in ("greedy", "verify"):
        _, raw = generate(model, processor, inputs, cfg["max_new_tokens"])
        return raw, [None] * len(raw)
    alpha = 0.0 if method == "null" else cfg["alpha"]
    beta = {"vcd": cfg["beta"], "relaxed": cfg["relaxed_beta"], "null": 0.0}[method]
    return contrastive(model, processor, inputs, seeds, power, alpha, beta, cfg["max_new_tokens"])


@torch.inference_mode()
def measure(model, processor, queries, images, cache, cfg, method):
    fields = pair_seeds(pairs(cfg), cfg["field_seed"])
    power = retention(cfg["noise_step"])
    rows, elapsed = [], 0.0
    for batch in batches(queries, cfg["batch_size"]):
        inputs = inputs_for(processor, batch, images, cache)
        if not inputs.attention_mask.all():
            raise ValueError("Expected equal prompt lengths")
        seeds = [fields[q.scene.id] for q in batch]
        torch.cuda.synchronize()
        start = time.monotonic()
        replies, gaps = decode(model, processor, inputs, seeds, power, cfg, method)
        torch.cuda.synchronize()
        elapsed += time.monotonic() - start
        for q, text, gap in zip(batch, replies, gaps, strict=True):
            row = {**q.metadata(), "raw": text, "prediction": parse(text)}
            if gap is not None:
                row["first_gaps"] = gap
            rows.append(row)
    return rows, elapsed


def compare(model, processor, images, cfg):
    records, seconds, cache = {}, {}, {}
    methods = [*METHODS, "null"] if cfg["split"] == "smoke" else METHODS
    for method in methods:
        queries = prompts(cfg, "greedy" if method == "null" else method)
        records[method], seconds[method] = measure(
            model, processor, queries, images, cache, cfg, method
        )
        print(method, len(records[method]), round(seconds[method], 1), flush=True)
    return records, seconds


def study(cfg):
    model, processor = load(cfg)
    images = {s.id: s.render() for p in pairs(cfg) for s in (p.before, p.after)}
    summary = {"config": cfg, "gpu": torch.cuda.get_device_name(), "seconds": {}}
    records = {}
    for name, run in cfg["models"].items():
        if run:
            recipe = cfg["expected"][name]
            step = recipe["steps"] if "checkpoints" in recipe else None
            path = adapter_path(name, run, step, cfg)
            model = PeftModel.from_pretrained(model, path).eval()
        print(name, flush=True)
        decisions, seconds = compare(model, processor, images, cfg)
        records.update({f"{name}-{key}": rows for key, rows in decisions.items()})
        summary["seconds"][name] = seconds
        if run:
            model = unload(model)
    summary["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return records, summary
