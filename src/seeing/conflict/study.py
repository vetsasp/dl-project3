"""Run the same scene/prompt matrix for each frozen adapter."""

import json
import time
from pathlib import Path

import torch
from peft import PeftModel

from ..model import load
from .gradients import check_gradient
from .inference import predict
from .pairs import pairs
from .prompts import trials


def attach(model, adapter, expected, trainable):
    path = Path("/adapters") / adapter
    recipe = json.loads((path / "run.json").read_text())["config"]
    if any(recipe[k] != v for k, v in expected.items()):
        raise ValueError(f"Unexpected recipe: {adapter}")
    return PeftModel.from_pretrained(model, path, is_trainable=trainable).eval()


def study(config):
    model, processor = load(config)
    scenes = [s for p in pairs(config) for s in (p.before, p.after)]
    images = {s.id: s.render() for s in scenes}
    prompts = [trial for scene in scenes for trial in trials(scene)]
    stats = {"config": config, "gpu": torch.cuda.get_device_name(), "seconds": {}}
    records = {}
    for name, adapter in config["models"].items():
        check = name == "grpo" and config["split"] == "smoke"
        if adapter:
            model = attach(model, adapter, config["expected"][name], check)
        start = time.monotonic()
        records[name] = predict(model, processor, prompts, images, config)
        stats["seconds"][name] = time.monotonic() - start
        print(name, len(prompts), stats["seconds"][name], flush=True)
        if check:
            batch = [s for s in scenes if s.id.endswith("-b") and s.answer >= 7]
            stats["gradient"] = check_gradient(model, processor, batch, config["expected"][name])
        if adapter:
            model = model.unload().eval()
    stats["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return records, stats
