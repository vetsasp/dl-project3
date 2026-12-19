"""Derive intervention settings from the archived LoRA and training settings."""

import tomllib
from pathlib import Path


def config(name):
    return tomllib.loads(Path(f"configs/{name}.toml").read_text())


def recipes(seed, smoke=False):
    pilot, train, spec = map(config, ("pilot", "train", "interventions"))
    common = {k: pilot[k] for k in ("model", "revision", "seed", "max_new_tokens")}
    arms = {}
    for name, mixture in spec["arms"].items():
        objective = name.split("_")[0]
        if smoke and mixture != "hard":
            continue
        schedule = [spec["smoke_steps"]] if smoke else spec["checkpoints"]
        arms[name] = {
            **common,
            **train["lora"],
            **train[objective],
            "train_seed": seed,
            "lr": spec["lr"],
            "steps": schedule[-1],
            "checkpoints": schedule,
            "method": name,
            "objective": objective,
            "mixture": mixture,
            "smoke": smoke,
        }
    return arms
