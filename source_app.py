"""Train the matched source selection arms, sequentially on one accelerator."""

import gc
import subprocess
import time
from pathlib import Path

from intervention_app import commit, resources, save
from modal_app import adapters, app, cache

image = resources["image"].add_local_python_source("intervention_app")
gpu = {**resources, "image": image}


def revision():
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "source_app.py"], check=True)
    return commit()


@app.function(**gpu, timeout=540)
def train_source(cfg: dict, name: str):
    import torch

    from seeing.source.fit import fit

    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    cache.reload()
    path = Path("/adapters") / name
    logs, stats = fit(cfg, path)
    save(path, stats, {"steps": logs})
    adapters.commit()
    return logs, stats


@app.local_entrypoint()
def source_train(seeds: str = "41", smoke: bool = False, only: str = ""):
    from seeing.source.recipes import recipe

    source = revision()
    arms = only.split(",") if only else ["agree", "select"]
    runs = [recipe(m, int(s), smoke) for s in seeds.split(",") for m in arms]
    if len({(r["method"], r["train_seed"]) for r in runs}) != len(runs):
        raise ValueError("Duplicate run")
    stage = "pilot" if smoke else "train"
    root = Path("runs") / f"source-{stage}-{source[:8]}-{time.time_ns()}"
    print(root, flush=True)
    for cfg in runs:
        key = f"{cfg['method']}{cfg['train_seed']}"
        name = f"source-{key}-{source[:8]}-{time.time_ns()}"
        logs, stats = train_source.remote({**cfg, "commit": source}, name)
        save(root / key, stats, {"steps": logs})
        print(name, stats["training_s"], max(stats["loss_differences"].values()), flush=True)
