"""Evaluate development checkpoints with identical unpadded inputs across policies."""

import json
import time
from collections import defaultdict
from itertools import batched
from pathlib import Path

import torch
from peft import PeftModel

from ..conflict.inference import inputs_for
from ..evaluation import parse
from ..model import generate, load
from .panel import panel
from .schedule import snapshots


def batches(queries, width):
    groups = defaultdict(list)
    for q in queries:
        groups[q.condition, len(str(q.number))].append(q)
    for group in groups.values():
        yield from batched(group, width)


@torch.inference_mode()
def evaluate(model, processor, queries, images, cache, cfg):
    records = []
    for batch in batches(queries, cfg["batch_size"]):
        inputs = inputs_for(processor, batch, images, cache)
        if not inputs.attention_mask.all():
            raise ValueError("Expected equal prompt lengths")
        _, raw = generate(model, processor, inputs, cfg["max_new_tokens"])
        for query, answer in zip(batch, raw, strict=True):
            records.append({**query.metadata(), "raw": answer, "prediction": parse(answer)})
    return records


def adapter_path(key, run, step, cfg):
    name = key.split("-")[0]
    path = Path("/adapters") / run
    summary = path / ("summary.json" if step else "run.json")
    info = json.loads(summary.read_text())
    if info["adapter"] != run or info["config"]["method"] != name:
        raise ValueError(f"Mismatched adapter for {name}")
    if any(info["config"][k] != v for k, v in cfg["expected"][name].items()):
        raise ValueError(f"Wrong recipe: {run}")
    return path / str(step) if step else path


def unload(model):
    base = model.unload().eval()
    if any("lora_" in name for name, _ in base.named_parameters()):
        raise ValueError("Unexpected residual adapter parameters")
    if hasattr(base, "peft_config"):
        del base.peft_config
    return base


def compare(cfg):
    model, processor = load(cfg)
    panels = {compact: panel(cfg, compact) for compact in (True, False)}
    scenes = {q.scene.id: q.scene for q in panels[False]}
    images = {key: s.render() for key, s in scenes.items()}
    records, cache = {}, {}
    stats = {"config": cfg, "gpu": torch.cuda.get_device_name(), "seconds": {}}
    for key, run, step, compact in snapshots(cfg):
        if run:
            path = adapter_path(key, run, step, cfg)
            model = PeftModel.from_pretrained(model, path).eval()
        start = time.monotonic()
        records[key] = evaluate(model, processor, panels[compact], images, cache, cfg)
        stats["seconds"][key] = time.monotonic() - start
        print(key, len(records[key]), round(stats["seconds"][key], 2), flush=True)
        if run:
            model = unload(model)
    stats["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return records, stats
