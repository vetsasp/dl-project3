"""Guard the evaluation freeze and run one seed at a time with resumable outputs."""

import json
import subprocess
import time
from pathlib import Path

from intervention_app import commit, resources, save
from modal_app import adapters, app, cache, eval_image, prepare
from source_eval_app import evaluate_source

ROOT = Path("results/milestone-11")
TAG = "milestone-11-freeze"
image = eval_image.add_local_python_source("intervention_app", "modal_app", "source_eval_app")


@app.function(**{**resources, "image": image}, timeout=750)
def measure_public(cfg: dict, path: str):
    import gc

    import torch

    from seeing.source.photo_eval import public_study

    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    cache.reload()
    adapters.reload()
    return public_study(cfg, path)


def freeze():
    reference = subprocess.check_output(["git", "rev-parse", f"{TAG}^{{commit}}"], text=True)
    source = commit()
    if source != reference.strip():
        raise RuntimeError(f"Run from a checkout of {TAG}")
    subprocess.run(["git", "diff", "--exit-code", "HEAD"], check=True)
    return source


@app.local_entrypoint()
def confirm(split: str, seeds: str = "41,42,43", manifest: str = ""):
    from seeing.interventions.recipes import config
    from seeing.source.schedule import settings

    if split not in ("test", "style", "count", "public", "smoke"):
        raise ValueError(split)
    pilot = split == "smoke"
    if pilot:
        subprocess.run(
            ["git", "diff", "--exit-code", "HEAD", "--", "confirmation_app.py"], check=True
        )
    source = commit() if pilot else freeze()
    path = Path(manifest) if manifest else ROOT / "adapters.json"
    runs = json.loads(path.read_text())
    selected = [41] if pilot else [int(seed) for seed in seeds.split(",")]
    if set(selected) - set(config("source")["seeds"]) or len(selected) != len(set(selected)):
        raise ValueError("Choose distinct planned seeds")
    label = "photo-smoke" if pilot else split
    root = Path("runs") / f"confirmation-{label}-{source[:8]}-{time.time_ns()}"
    print(root, flush=True)
    for seed in selected:
        cfg = settings(split, seed, source, runs)
        if pilot or split == "public":
            parquet = prepare.remote(cfg)
            records, stats = measure_public.remote(cfg, parquet)
        else:
            records, stats = evaluate_source.remote(cfg)
        save(root / str(seed), stats, records)
        print(root, seed, sum(stats["seconds"].values()), stats["peak_allocated_gib"], flush=True)
