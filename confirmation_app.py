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
def confirm(split: str, seeds: str = "41,42,43", manifest: str = "", recover: str = ""):
    from modal import FunctionCall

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
    if recover and len(selected) != 1:
        raise ValueError("Recover one seed at a time")
    label = "photo-smoke" if pilot else split
    root = Path("runs") / f"confirmation-{label}-{source[:8]}-{time.time_ns()}"
    print(root, flush=True)
    # Test has 8 prompts on 720 views rather than 6 on 360 for development.
    synthetic = evaluate_source.with_options(timeout=2100) if split == "test" else evaluate_source
    for seed in selected:
        cfg = settings(split, seed, source, runs)
        if recover:
            call = FunctionCall.from_id(recover)
        elif pilot or split == "public":
            call = measure_public.spawn(cfg, prepare.remote(cfg))
        else:
            call = synthetic.spawn(cfg)
        print("Recovery ID", seed, call.object_id, flush=True)
        records, stats = call.get()
        if stats["config"] != cfg:
            raise ValueError("Returned evaluation does not match the specified run")
        save(root / str(seed), stats, records)
        print(root, seed, sum(stats["seconds"].values()), stats["peak_allocated_gib"], flush=True)
