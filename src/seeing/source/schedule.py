"""Resolve explicit run IDs, model recipes and split settings before inference."""

from pathlib import Path

from ..interventions.recipes import config, recipes
from .recipes import recipe


def settings(split, seed, source, manifest):
    study = config("confirmation")
    training = config("source")
    if split not in ("smoke", "dev", "test", "style", "count", "public"):
        raise ValueError("Unknown split")
    if seed not in training["seeds"] or (split in ("smoke", "dev") and seed != 41):
        raise ValueError("Development is restricted to seed 41")
    pilot, train, controls = map(config, ("pilot", "train", "controls"))
    common = {k: pilot[k] for k in ("model", "revision", "max_new_tokens")}
    clean = "sft" if seed == 41 else f"sft{seed}"
    clean_cfg = {
        **common,
        "seed": pilot["seed"],
        **train["lora"],
        **train["sft"],
        **controls.get(clean, {}),
        "method": clean,
    }
    methods = {
        "clean": (clean_cfg, clean + "-"),
        "hard": (recipes(seed)["sft_hard"], f"caption-sft_hard-{seed}-"),
        **{m: (recipe(m, seed), f"source-{m}{seed}-") for m in training["arms"]},
    }
    adapters = {}
    for key, (cfg, prefix) in methods.items():
        run = manifest[f"{key}{seed}"]
        if Path(run).name != run or not run.startswith(prefix):
            raise ValueError(f"Bad adapter for {key} seed {seed}")
        adapters[key] = {"run": run, "recipe": cfg}
    conflict = config("conflict")
    conflict.pop("models")
    return {
        **common,
        **study,
        **conflict,
        "split": split,
        "train_seed": seed,
        "adapters": adapters,
        "benchmark": config("comparison")["benchmark"],
        "original_data_seed": pilot["seed"],
        "commit": source,
    }
