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
    # Cache only processor outputs for these exact trial batches, never model outputs.
    cache = {}
    for name, adapter in config["models"].items():
        if adapter:
            model = attach(model, adapter, config["expected"][name], False)
        start = time.monotonic()
        records[name] = predict(model, processor, prompts, images, config, cache)
        stats["seconds"][name] = time.monotonic() - start
        print(name, len(prompts), stats["seconds"][name], flush=True)
        if adapter:
            model = model.unload().eval()
            if any("lora_" in name for name, _ in model.named_parameters()):
                raise ValueError("Adapter weights remain after unloading")
            if hasattr(model, "peft_config"):
                del model.peft_config
    if config["split"] == "smoke":
        batch = [s for s in scenes if s.id.endswith("-b") and s.answer >= 7]
        recipe = config["expected"]["grpo"]
        model = attach(model, config["models"]["grpo"], recipe, True)
        stats["gradient"] = check_gradient(model, processor, batch, recipe)
    stats["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return records, stats
